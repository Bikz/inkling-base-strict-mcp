"""Stage 1 LoRA SFT training on Tinker for Inkling-2-Mini-Base -> StrictMCP."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from tinker_cookbook import checkpoint_utils, cli_utils, model_info
from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.supervised import train
from tinker_cookbook.supervised.data import FromConversationFileBuilder
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig
from tinker_cookbook.utils.lr_scheduling import LRSchedule

from evals.run_eval import StrictMCPEvaluator

DEFAULT_BASE_MODEL = "thinkingmachines/Inkling-2-Mini-Base"
DEFAULT_RENDERER = "inkling2_role_colon"


def build_sft_config(
    *,
    dataset_path: str = "data/train_sft.jsonl",
    log_path: str = "runs/sft_exp002",
    model_name: str = DEFAULT_BASE_MODEL,
    renderer_name: str | None = None,
    lora_rank: int = 32,
    learning_rate: float = 2e-4,
    lr_schedule: LRSchedule = "cosine",
    batch_size: int = 64,
    num_epochs: int = 2,
    max_length: int = 4096,
    test_size: int = 140,
    save_every: int = 41,
    eval_every: int = 41,
    max_steps: int | None = None,
    seed: int = 42,
    session_name: str = "inkling2-strict-mcp-sft",
) -> train.Config:
    resolved_renderer = renderer_name or model_info.get_recommended_renderer_name(model_name)
    common_config = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=model_name,
        renderer_name=resolved_renderer,
        max_length=max_length,
        batch_size=batch_size,
        train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
    )
    dataset_builder = FromConversationFileBuilder(
        common_config=common_config,
        file_path=dataset_path,
        test_size=test_size,
        shuffle_seed=seed,
    )
    evaluator_builders = (
        [
            lambda: StrictMCPEvaluator(
                model_name=model_name,
                renderer_name=resolved_renderer,
                max_tokens=512,
                temperature=0.0,
                concurrency=6,
            )
        ]
        if eval_every > 0
        else []
    )
    return train.Config(
        log_path=log_path,
        model_name=model_name,
        recipe_name="inkling_strict_mcp_sft",
        renderer_name=resolved_renderer,
        dataset_builder=dataset_builder,
        learning_rate=learning_rate,
        lr_schedule=lr_schedule,
        num_epochs=num_epochs,
        lora_rank=lora_rank,
        save_every=save_every,
        eval_every=eval_every,
        evaluator_builders=evaluator_builders,
        max_steps=max_steps,
        session_name=session_name,
    )


def summarize_sft_run(log_path: str | Path) -> dict[str, object]:
    """Read checkpoints and cumulative cost metrics produced by an SFT run."""
    run_dir = Path(log_path)
    checkpoints = checkpoint_utils.load_checkpoints_file(str(run_dir))
    metrics_path = run_dir / "metrics.jsonl"
    last_metrics: dict[str, object] = {}
    if metrics_path.exists():
        lines = [line.strip() for line in metrics_path.read_text().splitlines() if line.strip()]
        if lines:
            last_metrics = json.loads(lines[-1])
    return {
        "checkpoints": checkpoints,
        "last_metrics": last_metrics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 1 Tinker LoRA SFT.")
    parser.add_argument("--dataset", default="data/train_sft.jsonl")
    parser.add_argument("--log-path", default="runs/sft_exp002")
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--renderer", default=DEFAULT_RENDERER)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lr-schedule", default="cosine", choices=["linear", "cosine", "constant"])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-epochs", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--test-size", type=int, default=140)
    parser.add_argument("--save-every", type=int, default=41)
    parser.add_argument("--eval-every", type=int, default=41)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--session-name", default="inkling2-strict-mcp-sft")
    parser.add_argument("--if-exists", default="delete", choices=["delete", "resume", "raise"])
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError(
            "TINKER_API_KEY not set. Run via: "
            "~/.local/bin/secret run TINKER_API_KEY -- uv run python -m train.run_sft ..."
        )
    if not Path(args.dataset).exists():
        raise FileNotFoundError(f"SFT dataset not found: {args.dataset}")

    cli_utils.check_log_dir(args.log_path, behavior_if_exists=args.if_exists)
    config = build_sft_config(
        dataset_path=args.dataset,
        log_path=args.log_path,
        model_name=args.model,
        renderer_name=args.renderer,
        lora_rank=args.lora_rank,
        learning_rate=args.lr,
        lr_schedule=args.lr_schedule,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        max_length=args.max_length,
        test_size=args.test_size,
        save_every=args.save_every,
        eval_every=args.eval_every,
        max_steps=args.max_steps,
        seed=args.seed,
        session_name=args.session_name,
    )
    asyncio.run(train.main(config))

    summary = summarize_sft_run(args.log_path)
    print("\n=== SFT Run Complete ===", flush=True)
    for ckpt in summary["checkpoints"]:
        print(
            f"  ckpt={ckpt.name} | state={ckpt.state_path} | sampler={ckpt.sampler_path}",
            flush=True,
        )
    last_metrics = summary["last_metrics"]
    if last_metrics:
        print(
            f"  final_nll={last_metrics.get('train_mean_nll')} | "
            f"cost_usd={last_metrics.get('cost/cumulative_usd')} | "
            f"trained_tokens={last_metrics.get('tokens/cumulative/trained')}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
