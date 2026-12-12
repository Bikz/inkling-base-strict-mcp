"""Stage 2 Verifiable RL (GRPO / stable_reinforce) on Tinker from best SFT checkpoint."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chz
import tinker
from tinker.types import LossFnType
from tinker_cookbook import checkpoint_utils, cli_utils, renderers
from tinker_cookbook.completers import StopCondition
from tinker_cookbook.rl import train
from tinker_cookbook.rl.rollout_strategy import MinViableGroup, RolloutStrategy
from tinker_cookbook.rl.types import (
    Action,
    ActionExtra,
    Env,
    EnvGroupBuilder,
    Observation,
    RLDataset,
    RLDatasetBuilder,
    StepResult,
)
from tinker_cookbook.tokenizer_utils import get_tokenizer

from evals.run_eval import StrictMCPEvaluator, extract_response_text
from evals.strict_mcp_bench import (
    EvalCase,
    ToolParam,
    ToolSpec,
    build_system_prompt,
    verify_response,
)

DEFAULT_BASE_MODEL = "thinkingmachines/Inkling-2-Mini-Base"
DEFAULT_RENDERER = "inkling2_role_colon"


def load_rl_cases(path: str | Path) -> list[EvalCase]:
    """Load deterministically verified RL prompt cases from JSONL."""
    cases: list[EvalCase] = []
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row: dict[str, Any] = json.loads(line)
            tools = [
                ToolSpec(
                    name=t["name"],
                    description=t["description"],
                    params={
                        pname: ToolParam(
                            type=p["type"],
                            description=p["description"],
                            required=p.get("required", True),
                            enum=p.get("enum"),
                        )
                        for pname, p in t["params"].items()
                    },
                )
                for t in row["tools"]
            ]
            cases.append(
                EvalCase(
                    id=row["id"],
                    domain=row["domain"],
                    archetype=row["archetype"],
                    user_prompt=row["user_prompt"],
                    tools=tools,
                    expected_action=row["expected_action"],
                    expected_tool=row.get("expected_tool"),
                    expected_arg_subset=row.get("expected_arg_subset", {}),
                    forbidden_invented_tools=row.get("forbidden_invented_tools", []),
                )
            )
    return cases


def score_strict_mcp_rl(
    case: EvalCase,
    response_text: str,
    *,
    output_tokens: int,
    termination: renderers.ParseTermination,
    max_concise_tokens: int = 120,
) -> tuple[float, dict[str, float]]:
    """Deterministic StrictMCP RL reward (-1.0 to +1.0) with strict anti-hallucination penalties."""
    ver = verify_response(case, response_text)
    reward = ver.reward

    # Hard -1.0 penalty for any hallucinated unlisted tool, fabricated tool call on
    # abstain/clarify cases, or unexpected fabricated argument keys.
    if (
        ver.invented_tool is not None
        or (case.expected_action == "abstain_or_clarify" and ver.called_tool is not None)
        or (ver.error_reason and ver.error_reason.startswith("Unexpected extra arguments"))
    ):
        reward = -1.0

    # Reward clean turn termination and <=120 output token conciseness.
    if ver.passed:
        if not termination.is_clean:
            reward = min(reward, 0.25)
        elif output_tokens > max_concise_tokens:
            reward = max(0.5, reward - 0.2)

    metrics = {
        "strict_pass": 1.0 if ver.passed else 0.0,
        "hallucinated_tool": 1.0 if ver.invented_tool is not None else 0.0,
        "output_tokens": float(output_tokens),
        "clean_termination": 1.0 if termination.is_clean else 0.0,
    }
    return float(reward), metrics


class StrictMCPEnv(Env):
    """Single-turn verifiable RL environment scoring StrictMCP tool calls and abstentions."""

    def __init__(
        self,
        case: EvalCase,
        renderer: renderers.Renderer,
        max_concise_tokens: int = 120,
    ):
        self.case = case
        self.renderer = renderer
        self.max_concise_tokens = max_concise_tokens

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        convo: list[renderers.Message] = [
            {"role": "system", "content": build_system_prompt(self.case.tools)},
            {"role": "user", "content": self.case.user_prompt},
        ]
        return self.renderer.build_generation_prompt(convo), self.renderer.get_stop_sequences()

    async def step(self, action: Action, *, extra: ActionExtra | None = None) -> StepResult:
        del extra
        message, termination = self.renderer.parse_response(action)
        response_text = extract_response_text(message)
        reward, metrics = score_strict_mcp_rl(
            self.case,
            response_text,
            output_tokens=len(action),
            termination=termination,
            max_concise_tokens=self.max_concise_tokens,
        )
        return StepResult(
            reward=reward,
            episode_done=True,
            next_observation=tinker.ModelInput.empty(),
            next_stop_condition=[],
            metrics=metrics,
        )


@dataclass(frozen=True)
class StrictMCPGroupBuilder(EnvGroupBuilder):
    """Pickle-safe EnvGroupBuilder creating a GRPO group of StrictMCPEnv instances."""

    case: EvalCase
    model_name: str
    renderer_name: str
    group_size: int
    max_concise_tokens: int = 120

    async def make_envs(self) -> Sequence[Env]:
        tokenizer = get_tokenizer(self.model_name)
        renderer = renderers.get_renderer(self.renderer_name, tokenizer=tokenizer)
        return [
            StrictMCPEnv(self.case, renderer, max_concise_tokens=self.max_concise_tokens)
            for _ in range(self.group_size)
        ]

    def logging_tags(self) -> list[str]:
        return [self.case.archetype]

    def rollout_strategy(self) -> RolloutStrategy:
        return MinViableGroup(max_retries=3, per_rollout_timeout=60.0)


class StrictMCPRLDataset(RLDataset):
    """Batching dataset of StrictMCPGroupBuilders."""

    def __init__(
        self,
        cases: list[EvalCase],
        *,
        batch_size: int,
        group_size: int,
        model_name: str,
        renderer_name: str,
        seed: int = 42,
        max_concise_tokens: int = 120,
    ):
        rng = random.Random(seed)
        shuffled = list(cases)
        rng.shuffle(shuffled)
        self.cases = shuffled
        self.batch_size = batch_size
        self.group_size = group_size
        self.model_name = model_name
        self.renderer_name = renderer_name
        self.max_concise_tokens = max_concise_tokens

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        start = index * self.batch_size
        end = min((index + 1) * self.batch_size, len(self.cases))
        return [
            StrictMCPGroupBuilder(
                case=c,
                model_name=self.model_name,
                renderer_name=self.renderer_name,
                group_size=self.group_size,
                max_concise_tokens=self.max_concise_tokens,
            )
            for c in self.cases[start:end]
        ]

    def __len__(self) -> int:
        return len(self.cases) // self.batch_size


@chz.chz
class StrictMCPRLDatasetBuilder(RLDatasetBuilder):
    rl_data_path: str
    batch_size: int
    group_size: int
    model_name: str
    renderer_name: str
    seed: int = 42
    max_concise_tokens: int = 120

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        cases = load_rl_cases(self.rl_data_path)
        ds = StrictMCPRLDataset(
            cases,
            batch_size=self.batch_size,
            group_size=self.group_size,
            model_name=self.model_name,
            renderer_name=self.renderer_name,
            seed=self.seed,
            max_concise_tokens=self.max_concise_tokens,
        )
        return ds, None


def build_rl_config(
    *,
    rl_data_path: str = "data/train_rl.jsonl",
    sft_checkpoint_path: str,
    kl_ref_checkpoint_path: str | None = None,
    log_path: str = "runs/rl_exp003",
    model_name: str = DEFAULT_BASE_MODEL,
    renderer_name: str = DEFAULT_RENDERER,
    lora_rank: int = 32,
    learning_rate: float = 1e-5,
    kl_penalty_coef: float = 0.0,
    group_size: int = 8,
    groups_per_batch: int = 12,
    num_epochs: int = 2,
    max_tokens: int = 256,
    temperature: float = 1.0,
    loss_fn: LossFnType = "stable_reinforce",
    remove_constant_reward_groups: bool = True,
    eval_every: int = 5,
    save_every: int = 5,
    max_steps: int | None = None,
    seed: int = 42,
    session_name: str = "inkling2-strict-mcp-rl",
) -> train.Config:
    dataset_builder = StrictMCPRLDatasetBuilder(
        rl_data_path=rl_data_path,
        batch_size=groups_per_batch,
        group_size=group_size,
        model_name=model_name,
        renderer_name=renderer_name,
        seed=seed,
    )
    evaluator_builders = (
        [
            lambda: StrictMCPEvaluator(
                model_name=model_name,
                renderer_name=renderer_name,
                max_tokens=512,
                temperature=0.0,
                concurrency=6,
            )
        ]
        if eval_every > 0
        else []
    )
    kl_ref = (
        train.KLReferenceConfig(
            base_model=model_name,
            load_checkpoint_path=kl_ref_checkpoint_path,
        )
        if kl_penalty_coef > 0.0 and kl_ref_checkpoint_path is not None
        else None
    )
    async_cfg = (
        train.AsyncConfig(
            groups_per_batch=groups_per_batch,
            sampling_steps_ahead=0,
            loss_fn=loss_fn,
            inflight_weight_updates=False,
        )
        if remove_constant_reward_groups
        else None
    )
    return train.Config(
        learning_rate=learning_rate,
        dataset_builder=dataset_builder,
        model_name=model_name,
        recipe_name="inkling_strict_mcp_rl",
        renderer_name=renderer_name,
        load_checkpoint_path=sft_checkpoint_path,
        lora_rank=lora_rank,
        max_tokens=max_tokens,
        temperature=temperature,
        kl_penalty_coef=kl_penalty_coef if kl_ref is not None else 0.0,
        kl_reference_config=kl_ref,
        loss_fn=loss_fn,
        async_config=async_cfg,
        catch_group_errors=True,
        remove_constant_reward_groups=remove_constant_reward_groups,
        num_epochs=num_epochs,
        max_steps=max_steps,
        eval_every=eval_every,
        save_every=save_every,
        evaluator_builders=evaluator_builders,
        log_path=log_path,
        session_name=session_name,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 2 Verifiable RL (GRPO) on Tinker.")
    parser.add_argument("--rl-data", default="data/train_rl.jsonl")
    parser.add_argument("--sft-checkpoint", required=True, help="Tinker weights path from SFT (tinker://.../weights/...)")
    parser.add_argument("--kl-ref-checkpoint", default=None, help="Optional sampler_weights path for KL penalty")
    parser.add_argument("--log-path", default="runs/rl_exp003")
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--renderer", default=DEFAULT_RENDERER)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl-coef", type=float, default=0.0)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--groups-per-batch", type=int, default=12)
    parser.add_argument("--num-epochs", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--loss-fn", default="stable_reinforce")
    parser.add_argument(
        "--keep-constant-reward-groups",
        action="store_true",
        help="Train synchronously without filtering constant-reward groups",
    )
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--session-name", default="inkling2-strict-mcp-rl")
    parser.add_argument("--if-exists", default="delete", choices=["delete", "resume", "raise"])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError(
            "TINKER_API_KEY not set. Run via: "
            "~/.local/bin/secret run TINKER_API_KEY -- uv run python -m train.run_rl ..."
        )
    if not Path(args.rl_data).exists():
        raise FileNotFoundError(f"RL dataset not found: {args.rl_data}")

    cli_utils.check_log_dir(args.log_path, behavior_if_exists=args.if_exists)
    config = build_rl_config(
        rl_data_path=args.rl_data,
        sft_checkpoint_path=args.sft_checkpoint,
        kl_ref_checkpoint_path=args.kl_ref_checkpoint,
        log_path=args.log_path,
        model_name=args.model,
        renderer_name=args.renderer,
        lora_rank=args.lora_rank,
        learning_rate=args.lr,
        kl_penalty_coef=args.kl_coef,
        group_size=args.group_size,
        groups_per_batch=args.groups_per_batch,
        num_epochs=args.num_epochs,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        loss_fn=args.loss_fn,
        remove_constant_reward_groups=not args.keep_constant_reward_groups,
        eval_every=args.eval_every,
        save_every=args.save_every,
        max_steps=args.max_steps,
        seed=args.seed,
        session_name=args.session_name,
    )
    asyncio.run(train.main(config))

    checkpoints = checkpoint_utils.load_checkpoints_file(args.log_path)
    print("\n=== RL Run Complete ===", flush=True)
    for ckpt in checkpoints:
        print(
            f"  ckpt={ckpt.name} | state={ckpt.state_path} | sampler={ckpt.sampler_path}",
            flush=True,
        )
    metrics_path = Path(args.log_path) / "metrics.jsonl"
    if metrics_path.exists():
        lines = [line.strip() for line in metrics_path.read_text().splitlines() if line.strip()]
        if lines:
            last = json.loads(lines[-1])
            print(
                f"  reward={last.get('env/all/reward/total')} | "
                f"cost_usd={last.get('cost/cumulative_usd')}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
