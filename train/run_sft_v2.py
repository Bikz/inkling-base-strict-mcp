"""Controlled v2 Stage-1 SFT runner for Base-First (EXP-104) and Chat-Continued (EXP-102) arms."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any, Literal

from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.supervised import train
from tinker_cookbook.supervised.data import FromConversationFileBuilder
from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig

from data.domains_v2 import assert_zero_contamination
from evals.renderers import TML_V0_EFFORT0_NAME, ensure_v2_renderers_registered

ArmName = Literal["base_first", "chat_continued"]

ARM_DEFAULTS: dict[ArmName, tuple[str, str, str]] = {
    "base_first": (
        "thinkingmachines/Inkling-2-Mini-Base",
        "inkling2_role_colon",
        "runs/sft_v2_base_first",
    ),
    "chat_continued": (
        "thinkingmachines/Inkling-2-Mini",
        TML_V0_EFFORT0_NAME,
        "runs/sft_v2_chat_continued",
    ),
}


def verify_sft_file_zero_contamination(dataset_path: str) -> int:
    """Validate that an SFT JSONL file has zero overlap with held-out v1/v2 eval domains."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"SFT dataset not found: {dataset_path}")

    domains: set[str] = set()
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if "domain" in row:
                domains.add(str(row["domain"]))
            count += 1
    if domains:
        assert_zero_contamination(domains_used=domains, tool_names_used=set())
    if count == 0:
        raise ValueError(f"SFT dataset is empty: {dataset_path}")
    return count


def build_sft_v2_config(
    *,
    arm: ArmName,
    dataset_path: str = "data/train_sft_v2.jsonl",
    model_name: str | None = None,
    renderer_name: str | None = None,
    log_path: str | None = None,
    lora_rank: int = 32,
    learning_rate: float = 2e-4,
    batch_size: int = 64,
    max_length: int = 4096,
    num_epochs: int = 1,
    test_size: int = 128,
    save_every: int = 25,
    eval_every: int = 25,
    max_steps: int | None = None,
    session_name: str | None = None,
) -> train.Config:
    """Construct a synchronized v2 SFT train.Config with shared hyperparams across arms."""
    ensure_v2_renderers_registered()
    default_model, default_renderer, default_log = ARM_DEFAULTS[arm]
    resolved_model = model_name or default_model
    resolved_renderer = renderer_name or default_renderer
    resolved_log = log_path or default_log

    common_config = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=resolved_model,
        renderer_name=resolved_renderer,
        max_length=max_length,
        batch_size=batch_size,
        train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES,
    )
    dataset_builder = FromConversationFileBuilder(
        common_config=common_config,
        file_path=dataset_path,
        test_size=test_size,
        shuffle_seed=20261211,
    )
    return train.Config(
        log_path=resolved_log,
        model_name=resolved_model,
        recipe_name=f"strictmcp_v2_sft_{arm}",
        renderer_name=resolved_renderer,
        dataset_builder=dataset_builder,
        learning_rate=learning_rate,
        lr_schedule="cosine",
        num_epochs=num_epochs,
        lora_rank=lora_rank,
        save_every=save_every,
        eval_every=eval_every,
        max_steps=max_steps,
        session_name=session_name or f"strictmcp-v2-sft-{arm}",
    )


def summarize_tinker_run(log_path: str) -> dict[str, Any]:
    """Read final checkpoint paths and cumulative cost from a completed Tinker run dir."""
    log_dir = Path(log_path)
    ckpt_file = log_dir / "checkpoints.jsonl"
    metrics_file = log_dir / "metrics.jsonl"

    last_ckpt: dict[str, Any] = {}
    if ckpt_file.exists():
        lines = [line for line in ckpt_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        if lines:
            last_ckpt = json.loads(lines[-1])

    last_metrics: dict[str, Any] = {}
    total_cost_usd: float | None = None
    if metrics_file.exists():
        m_lines = [
            json.loads(line)
            for line in metrics_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if m_lines:
            last_metrics = m_lines[-1]
            for row in reversed(m_lines):
                if isinstance(row.get("cost/cumulative_usd"), int | float):
                    total_cost_usd = float(row["cost/cumulative_usd"])
                    break
                for key, val in row.items():
                    if "cumulative" in key.lower() and "cost" in key.lower() and isinstance(val, int | float):
                        total_cost_usd = float(val)
                        break
                if total_cost_usd is not None:
                    break
            if total_cost_usd is None:
                for row in reversed(m_lines):
                    for key, val in row.items():
                        if "cost" in key.lower() and isinstance(val, int | float):
                            total_cost_usd = float(val)
                            break
                    if total_cost_usd is not None:
                        break

    return {
        "log_path": str(log_dir),
        "final_checkpoint_name": last_ckpt.get("name"),
        "sampler_path": last_ckpt.get("sampler_path"),
        "state_path": last_ckpt.get("state_path"),
        "total_cost_usd": total_cost_usd,
        "last_metrics": last_metrics,
    }


def run_sft_v2(
    *,
    arm: ArmName,
    dataset_path: str = "data/train_sft_v2.jsonl",
    model_name: str | None = None,
    renderer_name: str | None = None,
    log_path: str | None = None,
    lora_rank: int = 32,
    learning_rate: float = 2e-4,
    batch_size: int = 64,
    max_length: int = 4096,
    num_epochs: int = 1,
    test_size: int = 128,
    save_every: int = 25,
    eval_every: int = 25,
    max_steps: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    row_count = verify_sft_file_zero_contamination(dataset_path)
    config = build_sft_v2_config(
        arm=arm,
        dataset_path=dataset_path,
        model_name=model_name,
        renderer_name=renderer_name,
        log_path=log_path,
        lora_rank=lora_rank,
        learning_rate=learning_rate,
        batch_size=batch_size,
        max_length=max_length,
        num_epochs=num_epochs,
        test_size=test_size,
        save_every=save_every,
        eval_every=eval_every,
        max_steps=max_steps,
    )
    print(
        f"SFT v2 arm={arm}: rows={row_count}, model={config.model_name}, "
        f"renderer={config.renderer_name}, rank={config.lora_rank}, lr={config.learning_rate}, "
        f"batch={batch_size}, epochs={num_epochs}, max_steps={max_steps}, log_path={config.log_path}"
    )
    if dry_run:
        return {
            "dry_run": True,
            "arm": arm,
            "rows": row_count,
            "model_name": config.model_name,
            "renderer_name": config.renderer_name,
            "lora_rank": config.lora_rank,
            "log_path": config.log_path,
        }

    asyncio.run(train.main(config))
    summary = summarize_tinker_run(config.log_path)
    summary["arm"] = arm
    summary["model_name"] = config.model_name
    summary["renderer_name"] = config.renderer_name
    summary["rows"] = row_count
    Path(config.log_path, "sft_v2_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print("Completed SFT v2 summary:")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v2 SFT on Base-First or Chat-Continued arm.")
    parser.add_argument("--arm", required=True, choices=["base_first", "chat_continued"])
    parser.add_argument("--dataset", default="data/train_sft_v2.jsonl")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--renderer", default=None)
    parser.add_argument("--log-path", default=None)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--test-size", type=int, default=128)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_sft_v2(
        arm=args.arm,
        dataset_path=args.dataset,
        model_name=args.model_name,
        renderer_name=args.renderer,
        log_path=args.log_path,
        lora_rank=args.lora_rank,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        max_length=args.max_length,
        num_epochs=args.num_epochs,
        test_size=args.test_size,
        save_every=args.save_every,
        eval_every=args.eval_every,
        max_steps=args.max_steps,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
