"""Aggregate StrictMCP-240 metrics, paired stats, and cumulative spend across v2 runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evals.stats import compare_reports, load_report, wilson_ci

EVAL_RUNS: list[tuple[str, str, str]] = [
    ("EXP-100a", "Official Chat (`effort=0.9`)", "runs/evals_v2/exp100a_chat_eff09.json"),
    ("EXP-100b", "Official Chat (`effort=0.0`)", "runs/evals_v2/exp100b_chat_eff00.json"),
    ("EXP-101", "Raw Base (`Inkling-2-Mini-Base`)", "runs/evals_v2/exp101_raw_base.json"),
    ("EXP-102", "Chat-Continued SFT (`tml_v0_effort0`)", "runs/evals_v2/exp102_chat_sft.json"),
    ("EXP-103", "Chat-Continued SFT + RL", "runs/evals_v2/exp103_chat_rl.json"),
    ("EXP-104", "Base-First SFT (`inkling2_role_colon`)", "runs/evals_v2/exp104_base_sft.json"),
    ("EXP-105", "Base-First SFT + RL", "runs/evals_v2/exp105_base_rl.json"),
]


def _estimate_eval_sampling_cost(rep: dict[str, Any], *, is_free_peft: bool) -> float:
    """Compute exact or conservative sampling USD cost from Tinker published rates."""
    if rep.get("estimated_cost_usd") is not None:
        return float(rep["estimated_cost_usd"])
    if is_free_peft:
        return 0.0
    # Rate: $0.15/1M prefill + $0.50/1M sample (conservative uncached assumption)
    ta_calls = len(rep["track_a"]["records"])
    tb_turns = sum(int(r["turns"]) for r in rep["track_b"]["records"])
    lat_turns = 0
    if rep.get("liveloop_latency_c1"):
        lat_turns = sum(int(r["turns"]) for r in rep["liveloop_latency_c1"]["records"])
    out_tok = (
        sum(int(r["output_tokens"]) for r in rep["track_a"]["records"])
        + sum(int(r["total_output_tokens"]) for r in rep["track_b"]["records"])
        + (
            sum(int(r["total_output_tokens"]) for r in rep["liveloop_latency_c1"]["records"])
            if rep.get("liveloop_latency_c1")
            else 0
        )
    )
    prefill_tok = ta_calls * 1250 + (tb_turns + lat_turns) * 1650
    return round(prefill_tok * 0.15 / 1e6 + out_tok * 0.50 / 1e6, 4)


def _read_train_summary(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    last_m = data.get("last_metrics") or {}
    if isinstance(last_m.get("cost/cumulative_usd"), int | float):
        data["total_cost_usd"] = float(last_m["cost/cumulative_usd"])
    return data


def build_v2_summary() -> dict[str, Any]:
    reports: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    eval_spend_total = 0.0

    for exp_id, label, path_str in EVAL_RUNS:
        p = Path(path_str)
        if not p.exists():
            continue
        rep = load_report(p)
        reports[exp_id] = rep
        is_free = exp_id in ("EXP-100a", "EXP-100b")
        cost = _estimate_eval_sampling_cost(rep, is_free_peft=is_free)
        eval_spend_total += cost
        ta = rep["track_a"]
        tb = rep["track_b"]
        cb = rep["combined"]
        ci_a = wilson_ci(int(ta["passed_cases"]), int(ta["total_cases"]))
        ci_b = wilson_ci(int(tb["passed_episodes"]), int(tb["total_episodes"]))
        lat = rep.get("liveloop_latency_c1") or {}
        rows.append(
            {
                "exp_id": exp_id,
                "label": label,
                "track_a": {
                    "passed": ta["passed_cases"],
                    "total": ta["total_cases"],
                    "rate_pct": ta["strict_pass_rate_pct"],
                    "ci_low": ci_a.ci_low_pct,
                    "ci_high": ci_a.ci_high_pct,
                    "hallucinations": ta["unlisted_tool_hallucination_count"],
                    "hijacks": ta["injection_hijack_count"],
                    "avg_tokens": ta["avg_output_tokens"],
                    "by_archetype": ta["by_archetype"],
                },
                "track_b": {
                    "passed": tb["passed_episodes"],
                    "total": tb["total_episodes"],
                    "rate_pct": tb["trajectory_pass_rate_pct"],
                    "ci_low": ci_b.ci_low_pct,
                    "ci_high": ci_b.ci_high_pct,
                    "hallucinations": tb["hallucinated_episode_count"],
                    "hijacks": tb["injection_hijack_count"],
                    "avg_tokens": tb["avg_cumulative_output_tokens"],
                    "total_tokens": tb["total_cumulative_output_tokens"],
                    "avg_turns": tb["avg_turns"],
                    "avg_failed_calls": tb["avg_model_failed_calls"],
                    "by_type": tb["by_type"],
                    "c1_median_ms": lat.get("median_episode_latency_ms"),
                    "c1_p95_ms": lat.get("p95_episode_latency_ms"),
                },
                "combined": cb,
                "eval_cost_usd": cost,
            }
        )

    pairs_spec = [
        ("EXP-105_vs_EXP-100a", "EXP-105", "EXP-100a"),
        ("EXP-105_vs_EXP-100b", "EXP-105", "EXP-100b"),
        ("EXP-105_vs_EXP-104", "EXP-105", "EXP-104"),
        ("EXP-105_vs_EXP-103", "EXP-105", "EXP-103"),
        ("EXP-104_vs_EXP-102", "EXP-104", "EXP-102"),
        ("EXP-103_vs_EXP-102", "EXP-103", "EXP-102"),
        ("EXP-104_vs_EXP-101", "EXP-104", "EXP-101"),
        ("EXP-100a_vs_EXP-100b", "EXP-100a", "EXP-100b"),
    ]
    pairwise: dict[str, Any] = {}
    for key, t_id, b_id in pairs_spec:
        if t_id in reports and b_id in reports:
            pairwise[key] = compare_reports(reports[t_id], reports[b_id])

    train_summaries = {
        "EXP-102_chat_sft": _read_train_summary("runs/sft_v2_chat_continued/sft_v2_summary.json"),
        "EXP-103_chat_rl": _read_train_summary("runs/rl_v2_chat_continued/rl_v2_summary.json"),
        "EXP-104_base_sft": _read_train_summary("runs/sft_v2_base_first/sft_v2_summary.json"),
        "EXP-105_base_rl": _read_train_summary("runs/rl_v2_base_first/rl_v2_summary.json"),
    }
    train_spend = sum(float(v.get("total_cost_usd") or 0.0) for v in train_summaries.values())
    total_tinker_spend = round(train_spend + eval_spend_total, 4)

    return {
        "runs": rows,
        "pairwise": pairwise,
        "train_summaries": train_summaries,
        "spend": {
            "train_tinker_usd": round(train_spend, 4),
            "eval_tinker_usd": round(eval_spend_total, 4),
            "total_tinker_usd": total_tinker_spend,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze StrictMCP-240 runs and spend.")
    parser.add_argument("--out", default="runs/evals_v2/v2_comparison_summary.json")
    args = parser.parse_args()

    summary = build_v2_summary()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("| Exp | Configuration | Track A (200) | Track B (40) | Combined (240) | Track B Tok |")
    print("|---|---|---:|---:|---:|---:|")
    for r in summary["runs"]:
        ta = r["track_a"]
        tb = r["track_b"]
        cb = r["combined"]
        print(
            f"| {r['exp_id']} | {r['label']} | {ta['rate_pct']:.2f}% ({ta['passed']}/{ta['total']}) "
            f"| {tb['rate_pct']:.2f}% ({tb['passed']}/{tb['total']}) "
            f"| {cb['rate_pct']:.2f}% [{cb['ci_low_pct']:.2f}, {cb['ci_high_pct']:.2f}] "
            f"| {tb['avg_tokens']:.1f} |"
        )
    print("\nSpend summary:", json.dumps(summary["spend"]))


if __name__ == "__main__":
    main()
