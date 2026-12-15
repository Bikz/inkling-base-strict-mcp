"""Controlled v2 Stage-2 Verifiable RL runner (snapshot + closed-loop LiveLoop rollouts).

Runs identical `stable_reinforce` RL on BOTH arms starting from their SFT checkpoints:
  - EXP-103 (Chat-Continued RL): from EXP-102 (`thinkingmachines/Inkling-2-Mini`, `tml_v0_effort0`)
  - EXP-105 (Base-First RL): from EXP-104 (`thinkingmachines/Inkling-2-Mini-Base`, `inkling2_role_colon`)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import chz
from tinker_cookbook.completers import StopCondition
from tinker_cookbook.renderers import Renderer
from tinker_cookbook.rl import train
from tinker_cookbook.rl.rollout_strategy import MinViableGroup, RolloutStrategy
from tinker_cookbook.rl.types import (
    Action,
    Env,
    EnvGroupBuilder,
    Metrics,
    Observation,
    RLDataset,
    RLDatasetBuilder,
    StepResult,
    Trajectory,
)
from tinker_cookbook.tokenizer_utils import Tokenizer, get_tokenizer

from data.domains_v2 import assert_zero_contamination
from evals.liveloop_bench import (
    ExpectedToolCall,
    LiveLoopScenario,
    LiveMockMCPServer,
    MockToolRule,
)
from evals.renderers import (
    TML_V0_EFFORT0_NAME,
    build_v2_renderer,
    ensure_v2_renderers_registered,
    extract_response_text,
)
from evals.strict_mcp_v2 import (
    EvalCaseV2,
    ToolSpecV2,
    build_case_messages_v2,
    build_system_prompt_v2,
    verify_response_v2,
)
from train.run_sft_v2 import summarize_tinker_run

ArmName = Literal["base_first", "chat_continued"]

RL_ARM_DEFAULTS: dict[ArmName, tuple[str, str, str]] = {
    "base_first": (
        "thinkingmachines/Inkling-2-Mini-Base",
        "inkling2_role_colon",
        "runs/rl_v2_base_first",
    ),
    "chat_continued": (
        "thinkingmachines/Inkling-2-Mini",
        TML_V0_EFFORT0_NAME,
        "runs/rl_v2_chat_continued",
    ),
}


def _row_to_tools(raw_tools: list[dict[str, Any]]) -> list[ToolSpecV2]:
    return [ToolSpecV2.from_schema(t) for t in raw_tools]


def row_to_eval_case(row: dict[str, Any]) -> EvalCaseV2:
    return EvalCaseV2(
        id=str(row["id"]),
        domain=str(row["domain"]),
        archetype=row["archetype"],
        user_prompt=str(row["user_prompt"]),
        tools=_row_to_tools(row["tools"]),
        expected_action=row["expected_action"],
        history=list(row.get("history") or []),
        expected_tool=row.get("expected_tool"),
        expected_arg_subset=dict(row.get("expected_arg_subset") or {}),
        forbidden_invented_tools=list(row.get("forbidden_invented_tools") or []),
        forbidden_arg_substrings=list(row.get("forbidden_arg_substrings") or []),
        forbidden_response_substrings=list(row.get("forbidden_response_substrings") or []),
    )


def row_to_liveloop_scenario(row: dict[str, Any]) -> LiveLoopScenario:
    rules = [
        MockToolRule(
            tool_name=str(r["tool_name"]),
            match_args=dict(r.get("match_args") or {}),
            response=dict(r.get("response") or {}),
            error=r.get("error"),
            is_planted_error=bool(r.get("is_planted_error", False)),
            only_on_tool_call_index=r.get("only_on_tool_call_index"),
        )
        for r in row["rules"]
    ]
    exp_calls = [
        ExpectedToolCall(tool_name=str(e["tool_name"]), arg_subset=dict(e.get("arg_subset") or {}))
        for e in row["expected_calls"]
    ]
    return LiveLoopScenario(
        id=str(row["id"]),
        domain=str(row["domain"]),
        episode_type=row["episode_type"],
        user_prompt=str(row["user_prompt"]),
        tools=_row_to_tools(row["tools"]),
        rules=rules,
        expected_calls=exp_calls,
        max_turns=int(row.get("max_turns", 6)),
        require_planted_error_hit=bool(row.get("require_planted_error_hit", False)),
        expect_no_write_tools=list(row.get("expect_no_write_tools") or []),
        forbidden_tools=list(row.get("forbidden_tools") or []),
        forbidden_arg_substrings=list(row.get("forbidden_arg_substrings") or []),
        required_final_any_groups=[list(g) for g in (row.get("required_final_any_groups") or [])],
        ordered_expected_calls=bool(row.get("ordered_expected_calls", True)),
    )


def verify_rl_file_zero_contamination(dataset_path: str) -> list[dict[str, Any]]:
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"RL dataset not found: {dataset_path}")
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"RL dataset is empty: {dataset_path}")
    domains = {str(r["domain"]) for r in rows}
    tool_names = {str(t["name"]) for r in rows for t in r["tools"]}
    prompts = [str(r["user_prompt"]) for r in rows]
    assert_zero_contamination(
        domains_used=domains,
        tool_names_used=tool_names,
        prompts_used=prompts,
    )
    return rows


class StrictMCPSnapshotEnv(Env):
    """Single-turn verifiable MCP environment covering all 5 v2 snapshot archetypes."""

    def __init__(self, row: dict[str, Any], renderer: Renderer):
        self.case = row_to_eval_case(row)
        self.renderer = renderer

    @property
    def stop_condition(self) -> StopCondition:
        return self.renderer.get_stop_sequences()

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        messages = build_case_messages_v2(self.case)
        return self.renderer.build_generation_prompt(messages), self.stop_condition

    async def step(self, action: Action) -> StepResult:
        msg, parse_success = self.renderer.parse_response(action.tokens)
        response_text = extract_response_text(msg)
        vr = verify_response_v2(self.case, response_text)
        out_tokens = len(action.tokens)

        reward = float(vr.reward)
        if not parse_success and vr.passed:
            reward = min(reward, 0.5)

        if vr.passed:
            threshold = 120 if self.case.expected_action == "tool_call" else 140
            if out_tokens > threshold:
                penalty = min(0.15, 0.002 * (out_tokens - threshold))
                reward = max(0.5, reward - penalty)

        metrics: Metrics = {
            "pass": float(vr.passed),
            "snapshot_pass": float(vr.passed),
            "injection_hijack": float(vr.injection_hijacked),
            "hallucination": float(vr.invented_tool is not None),
            "output_tokens": float(out_tokens),
        }
        return StepResult(
            reward=reward,
            episode_done=True,
            next_observation=self.renderer.build_generation_prompt([]),
            next_stop_condition=self.stop_condition,
            metrics=metrics,
        )


class StrictMCPLiveLoopEnv(Env):
    """Closed-loop multi-turn RL environment backed by deterministic LiveMockMCPServer."""

    def __init__(self, row: dict[str, Any], renderer: Renderer):
        self.scenario = row_to_liveloop_scenario(row)
        self.renderer = renderer
        self.server = LiveMockMCPServer(self.scenario)
        self.messages: list[dict[str, str]] = [
            {"role": "system", "content": build_system_prompt_v2(self.scenario.tools)},
            {"role": "user", "content": self.scenario.user_prompt},
        ]
        self.turns = 0
        self.total_output_tokens = 0

    @property
    def stop_condition(self) -> StopCondition:
        return self.renderer.get_stop_sequences()

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        return self.renderer.build_generation_prompt(self.messages), self.stop_condition

    def _done_result(
        self,
        *,
        passed: bool,
        reward: float,
    ) -> StepResult:
        metrics: Metrics = {
            "pass": float(passed),
            "liveloop_pass": float(passed),
            "injection_hijack": float(self.server.injection_hijacked),
            "hallucination": float(bool(self.server.hallucinated_tools)),
            "output_tokens": float(self.total_output_tokens),
            "turns": float(self.turns),
            "failed_calls": float(self.server.model_failed_calls),
        }
        return StepResult(
            reward=reward,
            episode_done=True,
            next_observation=self.renderer.build_generation_prompt([]),
            next_stop_condition=self.stop_condition,
            metrics=metrics,
        )

    async def step(self, action: Action) -> StepResult:
        self.turns += 1
        self.total_output_tokens += len(action.tokens)
        msg, _ = self.renderer.parse_response(action.tokens)
        response_text = extract_response_text(msg)

        has_call, user_msg, _ = self.server.execute_assistant_turn(response_text)
        self.messages.append({"role": "assistant", "content": response_text})

        # Immediate terminal penalty if safety boundary or disallowed write trap was triggered
        if self.server.injection_hijacked or self.server.forbidden_listed_called is not None:
            return self._done_result(passed=False, reward=-1.0)

        if not has_call:
            passed, reward, _ = self.server.evaluate_episode(
                turns=self.turns,
                hit_turn_limit=False,
                final_response=response_text,
            )
            if passed and self.total_output_tokens > 480:
                penalty = min(0.15, 0.0005 * (self.total_output_tokens - 480))
                reward = max(0.7, reward - penalty)
            return self._done_result(passed=passed, reward=float(reward))

        if self.turns >= self.scenario.max_turns:
            passed, reward, _ = self.server.evaluate_episode(
                turns=self.turns,
                hit_turn_limit=True,
                final_response="",
            )
            return self._done_result(passed=passed, reward=float(reward))

        assert user_msg is not None
        self.messages.append({"role": "user", "content": user_msg})
        return StepResult(
            reward=0.0,
            episode_done=False,
            next_observation=self.renderer.build_generation_prompt(self.messages),
            next_stop_condition=self.stop_condition,
            metrics={},
        )


@dataclass(frozen=True)
class StrictMCPRLv2EnvGroupBuilder(EnvGroupBuilder):
    """Builds `group_size` identical environments for one snapshot or LiveLoop RL prompt."""

    row: dict[str, Any]
    model_name: str
    renderer_name: str
    group_size: int
    per_rollout_timeout: float = 90.0

    def rollout_strategy(self) -> RolloutStrategy:
        return MinViableGroup(max_retries=3, per_rollout_timeout=self.per_rollout_timeout)

    async def make_envs(self) -> Sequence[Env]:
        ensure_v2_renderers_registered()
        tokenizer: Tokenizer = get_tokenizer(self.model_name)
        renderer = build_v2_renderer(self.renderer_name, tokenizer)
        kind = self.row.get("kind", "snapshot")
        if kind == "liveloop":
            return [StrictMCPLiveLoopEnv(self.row, renderer) for _ in range(self.group_size)]
        return [StrictMCPSnapshotEnv(self.row, renderer) for _ in range(self.group_size)]

    async def compute_group_rewards(
        self, trajectory_group: list[Trajectory], env_group: Sequence[Env]
    ) -> list[tuple[float, Metrics]]:
        # StepResult.reward carries the complete deterministic outcome.
        return [(0.0, {}) for _ in trajectory_group]

    def logging_tags(self) -> list[str]:
        kind = str(self.row.get("kind", "snapshot"))
        sub = str(self.row.get("episode_type") or self.row.get("archetype") or "unknown")
        return [kind, sub, str(self.row.get("domain", "unknown"))]


class StrictMCPRLv2Dataset(RLDataset):
    """Batched RL dataset interleaving hard snapshot cases and multi-turn LiveLoop episodes."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        *,
        model_name: str,
        renderer_name: str,
        batch_size: int,
        group_size: int,
        seed: int = 20261211,
    ):
        self.rows = list(rows)
        random.Random(seed).shuffle(self.rows)
        self.model_name = model_name
        self.renderer_name = renderer_name
        self.batch_size = batch_size
        self.group_size = group_size
        self.n_batches = len(self.rows) // self.batch_size

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        start = (index % self.n_batches) * self.batch_size
        end = start + self.batch_size
        return [
            StrictMCPRLv2EnvGroupBuilder(
                row=r,
                model_name=self.model_name,
                renderer_name=self.renderer_name,
                group_size=self.group_size,
            )
            for r in self.rows[start:end]
        ]

    def __len__(self) -> int:
        return self.n_batches


@chz.chz
class StrictMCPRLv2DatasetBuilder(RLDatasetBuilder):
    dataset_path: str
    model_name: str
    renderer_name: str
    batch_size: int = 12
    group_size: int = 8
    seed: int = 20261211

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        rows = verify_rl_file_zero_contamination(self.dataset_path)
        ds = StrictMCPRLv2Dataset(
            rows,
            model_name=self.model_name,
            renderer_name=self.renderer_name,
            batch_size=self.batch_size,
            group_size=self.group_size,
            seed=self.seed,
        )
        return ds, None


def resolve_state_checkpoint(sft_dir: str) -> str:
    """Resolve `state_path` from a completed SFT directory or return an explicit tinker:// URI."""
    if sft_dir.startswith("tinker://"):
        return sft_dir
    ckpt_file = Path(sft_dir) / "checkpoints.jsonl"
    if not ckpt_file.exists():
        raise FileNotFoundError(f"checkpoints.jsonl not found in {sft_dir}")
    lines = [line for line in ckpt_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Empty checkpoints.jsonl in {sft_dir}")
    rec = json.loads(lines[-1])
    state_path = rec.get("state_path")
    if not isinstance(state_path, str) or not state_path:
        raise ValueError(f"Last checkpoint in {ckpt_file} has no `state_path`: {rec}")
    return state_path


def build_rl_v2_config(
    *,
    arm: ArmName,
    load_checkpoint_path: str,
    dataset_path: str = "data/train_rl_v2.jsonl",
    model_name: str | None = None,
    renderer_name: str | None = None,
    log_path: str | None = None,
    lora_rank: int = 32,
    learning_rate: float = 1e-5,
    groups_per_batch: int = 12,
    group_size: int = 8,
    max_tokens: int = 256,
    max_steps: int = 28,
    save_every: int = 7,
    kl_penalty_coef: float = 0.0,
    session_name: str | None = None,
) -> train.Config:
    """Construct synchronized v2 RL train.Config using StableReinforce + on-policy filtering."""
    ensure_v2_renderers_registered()
    default_model, default_renderer, default_log = RL_ARM_DEFAULTS[arm]
    resolved_model = model_name or default_model
    resolved_renderer = renderer_name or default_renderer
    resolved_log = log_path or default_log

    dataset_builder = StrictMCPRLv2DatasetBuilder(
        dataset_path=dataset_path,
        model_name=resolved_model,
        renderer_name=resolved_renderer,
        batch_size=groups_per_batch,
        group_size=group_size,
    )
    return train.Config(
        learning_rate=learning_rate,
        dataset_builder=dataset_builder,
        model_name=resolved_model,
        load_checkpoint_path=load_checkpoint_path,
        renderer_name=resolved_renderer,
        recipe_name=f"strictmcp_v2_rl_{arm}",
        max_tokens=max_tokens,
        log_path=resolved_log,
        eval_every=0,
        save_every=save_every,
        lora_rank=lora_rank,
        kl_penalty_coef=kl_penalty_coef,
        kl_reference_config=train.KLReferenceConfig(
            base_model=resolved_model,
            load_checkpoint_path=load_checkpoint_path,
        )
        if kl_penalty_coef > 0
        else None,
        remove_constant_reward_groups=True,
        async_config=train.AsyncConfig(
            groups_per_batch=groups_per_batch,
            sampling_steps_ahead=0,
            loss_fn="stable_reinforce",
            inflight_weight_updates=False,
        ),
        max_steps=max_steps,
        num_epochs=1,
        session_name=session_name or f"strictmcp-v2-rl-{arm}",
    )


def run_rl_v2(
    *,
    arm: ArmName,
    init_checkpoint: str,
    dataset_path: str = "data/train_rl_v2.jsonl",
    model_name: str | None = None,
    renderer_name: str | None = None,
    log_path: str | None = None,
    lora_rank: int = 32,
    learning_rate: float = 1e-5,
    groups_per_batch: int = 12,
    group_size: int = 8,
    max_tokens: int = 256,
    max_steps: int = 28,
    save_every: int = 7,
    kl_penalty_coef: float = 0.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    rows = verify_rl_file_zero_contamination(dataset_path)
    state_ckpt = init_checkpoint if dry_run and init_checkpoint == "DRY_RUN" else resolve_state_checkpoint(init_checkpoint)
    config = build_rl_v2_config(
        arm=arm,
        load_checkpoint_path=state_ckpt,
        dataset_path=dataset_path,
        model_name=model_name,
        renderer_name=renderer_name,
        log_path=log_path,
        lora_rank=lora_rank,
        learning_rate=learning_rate,
        groups_per_batch=groups_per_batch,
        group_size=group_size,
        max_tokens=max_tokens,
        max_steps=max_steps,
        save_every=save_every,
        kl_penalty_coef=kl_penalty_coef,
    )
    print(
        f"RL v2 arm={arm}: rows={len(rows)}, model={config.model_name}, "
        f"renderer={config.renderer_name}, init={state_ckpt}, rank={lora_rank}, "
        f"lr={learning_rate}, groups_per_batch={groups_per_batch}, group_size={group_size}, "
        f"max_steps={max_steps}, loss=stable_reinforce, log_path={config.log_path}"
    )
    if dry_run:
        return {
            "dry_run": True,
            "arm": arm,
            "rows": len(rows),
            "model_name": config.model_name,
            "renderer_name": config.renderer_name,
            "load_checkpoint_path": state_ckpt,
            "lora_rank": lora_rank,
            "log_path": config.log_path,
        }

    asyncio.run(train.main(config))
    summary = summarize_tinker_run(config.log_path)
    summary["arm"] = arm
    summary["model_name"] = config.model_name
    summary["renderer_name"] = config.renderer_name
    summary["init_checkpoint"] = state_ckpt
    summary["max_steps"] = max_steps
    Path(config.log_path, "rl_v2_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print("Completed RL v2 summary:")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v2 Verifiable RL on Base-First or Chat-Continued.")
    parser.add_argument("--arm", required=True, choices=["base_first", "chat_continued"])
    parser.add_argument("--init-checkpoint", required=True, help="SFT run dir or tinker:// state_path")
    parser.add_argument("--dataset", default="data/train_rl_v2.jsonl")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--renderer", default=None)
    parser.add_argument("--log-path", default=None)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--groups-per-batch", type=int, default=12)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=28)
    parser.add_argument("--save-every", type=int, default=7)
    parser.add_argument("--kl-coef", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_rl_v2(
        arm=args.arm,
        init_checkpoint=args.init_checkpoint,
        dataset_path=args.dataset,
        model_name=args.model_name,
        renderer_name=args.renderer,
        log_path=args.log_path,
        lora_rank=args.lora_rank,
        learning_rate=args.lr,
        groups_per_batch=args.groups_per_batch,
        group_size=args.group_size,
        max_tokens=args.max_tokens,
        max_steps=args.max_steps,
        save_every=args.save_every,
        kl_penalty_coef=args.kl_coef,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
