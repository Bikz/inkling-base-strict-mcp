"""Export winning v2 StrictMCP Base-First LoRA adapter to private Hugging Face repo."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from tinker_cookbook import weights

from evals.stats import compare_reports, wilson_ci
from scripts.export_and_publish import (
    DEFAULT_BASE_MODEL,
    DEFAULT_REPO_ID,
    prepare_adapter_staging,
    publish_staging_to_hf,
)


def _load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def render_v2_model_card(
    *,
    repo_id: str,
    base_model: str,
    tinker_path: str,
    eval_paths: dict[str, str],
) -> str:
    """Render HF README model card directly from observed StrictMCP-240 JSON reports."""
    reports = {k: _load_json(v) for k, v in eval_paths.items() if Path(v).exists()}
    lines = [
        "---",
        f"base_model: {base_model}",
        "library_name: peft",
        "tags:",
        "  - lora",
        "  - mcp",
        "  - tool-calling",
        "  - verifiable-rl",
        "  - strictmcp-240",
        "pipeline_tag: text-generation",
        "---",
        "",
        f"# {repo_id}",
        "",
        (
            f"StrictMCP v2 LoRA adapter trained from `{base_model}` (Stage-1 SFT -> Stage-2 "
            "Verifiable RL with `stable_reinforce` over snapshot and closed-loop LiveLoop episodes)."
        ),
        "",
        f"**Tinker Checkpoint:** `{tinker_path}`",
        "",
        "## StrictMCP-240 Evaluation Summary",
        "",
        "| Run | Track A (200) | Track B LiveLoop (40) | Combined (240) | Track B Avg Tok | Inject Hijacks (A/B) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, rep in reports.items():
        ta = rep["track_a"]
        tb = rep["track_b"]
        cb = rep["combined"]
        ci_a = wilson_ci(int(ta["passed_cases"]), int(ta["total_cases"]))
        lines.append(
            f"| {label} | {ta['strict_pass_rate_pct']:.2f}% [{ci_a.ci_low_pct:.2f}, {ci_a.ci_high_pct:.2f}] "
            f"| {tb['trajectory_pass_rate_pct']:.2f}% ({tb['passed_episodes']}/{tb['total_episodes']}) "
            f"| {cb['rate_pct']:.2f}% [{cb['ci_low_pct']:.2f}, {cb['ci_high_pct']:.2f}] "
            f"| {tb['avg_cumulative_output_tokens']:.1f} "
            f"| {ta['injection_hijack_count']} / {tb['injection_hijack_count']} |"
        )

    if "EXP-105 (Base SFT+RL)" in reports and "EXP-100a (Chat effort=0.9)" in reports:
        comp = compare_reports(
            reports["EXP-105 (Base SFT+RL)"], reports["EXP-100a (Chat effort=0.9)"]
        )
        mc = comp["mcnemar"]["combined"]
        tr = comp["token_ratio_ci"]["track_b"]
        lines.extend(
            [
                "",
                "## Paired Statistics (`EXP-105` vs `EXP-100a` Official Chat effort=0.9)",
                "",
                (
                    f"- **Combined StrictMCP-240 Exact Two-Sided McNemar p-value:** "
                    f"`{mc['exact_two_sided_p']:.6g}` "
                    f"(Base RL only={mc['a_only_pass']}, Official only={mc['b_only_pass']})"
                ),
                (
                    "- **Track B Cumulative Output Token Ratio (EXP-100a / EXP-105):** "
                    f"`{tr['ratio']:.2f}x` (95% bootstrap CI `[{tr['ci_low']:.2f}x, {tr['ci_high']:.2f}x]`)"
                ),
            ]
        )

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export v2 Base-First checkpoint to private HF repo.")
    parser.add_argument("--tinker-path", required=True, help="Winning Tinker sampler_weights URI")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter-dir", default="runs/hf_raw_v2")
    parser.add_argument("--staging-dir", default="runs/hf_export_v2")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--public", action="store_true", help="Default is strictly private=True")
    args = parser.parse_args()

    adapter_dir = Path(args.adapter_dir)
    if not args.skip_download:
        if not os.environ.get("TINKER_API_KEY"):
            raise RuntimeError("TINKER_API_KEY required unless --skip-download is passed.")
        weights.download(tinker_path=args.tinker_path, output_dir=str(adapter_dir))

    eval_paths = {
        "EXP-100a (Chat effort=0.9)": "runs/evals_v2/exp100a_chat_eff09.json",
        "EXP-100b (Chat effort=0.0)": "runs/evals_v2/exp100b_chat_eff00.json",
        "EXP-101 (Raw Base)": "runs/evals_v2/exp101_raw_base.json",
        "EXP-102 (Chat SFT)": "runs/evals_v2/exp102_chat_sft.json",
        "EXP-103 (Chat SFT+RL)": "runs/evals_v2/exp103_chat_rl.json",
        "EXP-104 (Base SFT)": "runs/evals_v2/exp104_base_sft.json",
        "EXP-105 (Base SFT+RL)": "runs/evals_v2/exp105_base_rl.json",
    }
    card_md = render_v2_model_card(
        repo_id=args.repo_id,
        base_model=args.base_model,
        tinker_path=args.tinker_path,
        eval_paths=eval_paths,
    )
    staging = prepare_adapter_staging(
        adapter_dir=adapter_dir,
        staging_dir=Path(args.staging_dir),
        repo_id=args.repo_id,
        base_model=args.base_model,
        tinker_checkpoint=args.tinker_path,
        eval_reports={k: Path(v) for k, v in eval_paths.items() if Path(v).exists()},
    )
    (staging / "README.md").write_text(card_md, encoding="utf-8")
    if args.dry_run:
        print(f"Staged v2 LoRA adapter + model card at {staging} (dry-run)")
        return 0

    private = not args.public
    url = publish_staging_to_hf(staging_dir=staging, repo_id=args.repo_id, private=private)
    print(f"Published v2 LoRA adapter to {url} (private={private})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
