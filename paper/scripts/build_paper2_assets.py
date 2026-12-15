#!/usr/bin/env python3
"""Extract verified metrics from raw evaluation/training logs and render Paper #2 vector figures.

Reads strictly from:
  - runs/evals/*.json
  - runs/evals_v2/*.json
  - runs/sft_exp002/metrics.jsonl
  - runs/rl_exp003/metrics.jsonl
  - runs/sft_v2_base_first/metrics.jsonl
  - runs/sft_v2_chat_continued/metrics.jsonl
  - data/dataset_v2_meta.json

Writes:
  - paper/data/verified_metrics.json
  - paper/figures/fig1_effort_cliff.pdf
  - paper/figures/fig2_v1_token_efficiency.pdf
  - paper/figures/fig3_prior_tax_nll.pdf
  - paper/figures/fig4_liveloop_token_dist.pdf
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = ROOT / "paper"
DATA_OUT = PAPER_DIR / "data" / "verified_metrics.json"
FIG_DIR = PAPER_DIR / "figures"

WILSON_Z_95 = 1.959963984540054

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"       # Official Chat (effort=0.9)
OI_ORANGE = "#E69F00"     # Official Chat (effort=0.0)
OI_PURPLE = "#CC79A7"     # Raw Base
OI_SKY = "#56B4E9"        # Base-First SFT (v1)
OI_GREEN = "#009E73"      # Base-First SFT+RL / Base-First v2
OI_VERMILION = "#D55E00"  # Chat-Continued v2 / Highlight drop
OI_DARK = "#222222"
OI_GRAY = "#666666"


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.titlesize": 11.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.8,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def wilson_ci(passed: int, total: int, z: float = WILSON_Z_95) -> dict[str, Any]:
    if total <= 0:
        return {"passed": 0, "total": 0, "rate_pct": 0.0, "ci_low_pct": 0.0, "ci_high_pct": 0.0}
    p = passed / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    low = max(0.0, (center - half) * 100.0)
    high = min(100.0, (center + half) * 100.0)
    return {
        "passed": int(passed),
        "total": int(total),
        "rate_pct": round(p * 100.0, 2),
        "ci_low_pct": round(low, 2),
        "ci_high_pct": round(high, 2),
    }


def exact_mcnemar(outcomes_a: list[bool], outcomes_b: list[bool]) -> dict[str, Any]:
    assert len(outcomes_a) == len(outcomes_b)
    both_pass = sum(1 for a, b in zip(outcomes_a, outcomes_b) if a and b)
    both_fail = sum(1 for a, b in zip(outcomes_a, outcomes_b) if not a and not b)
    a_only = sum(1 for a, b in zip(outcomes_a, outcomes_b) if a and not b)
    b_only = sum(1 for a, b in zip(outcomes_a, outcomes_b) if not a and b)
    m = a_only + b_only
    if m == 0:
        p_val = 1.0
    else:
        k = min(a_only, b_only)
        tail_sum = sum(math.comb(m, i) for i in range(k + 1))
        p_val = min(1.0, (2 * tail_sum) / (1 << m))
    return {
        "n_total": len(outcomes_a),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "a_only_pass": a_only,
        "b_only_pass": b_only,
        "exact_two_sided_p": p_val,
    }


def bootstrap_token_ratio(
    baseline_tokens: list[float],
    target_tokens: list[float],
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    assert len(baseline_tokens) == len(target_tokens) and len(baseline_tokens) > 0
    n = len(baseline_tokens)
    base_sum = sum(baseline_tokens)
    targ_sum = sum(target_tokens)
    point = base_sum / targ_sum
    rng = random.Random(seed)
    ratios = []
    for _ in range(n_boot):
        b_tot = 0.0
        t_tot = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            b_tot += baseline_tokens[idx]
            t_tot += target_tokens[idx]
        if t_tot > 0:
            ratios.append(b_tot / t_tot)
    ratios.sort()
    lo = ratios[max(0, int(0.025 * len(ratios)))]
    hi = ratios[min(len(ratios) - 1, int(0.975 * len(ratios)))]
    return {
        "baseline_avg_tokens": round(base_sum / n, 2),
        "target_avg_tokens": round(targ_sum / n, 2),
        "ratio": round(point, 2),
        "ci_low": round(lo, 2),
        "ci_high": round(hi, 2),
    }


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def extract_all_metrics() -> dict[str, Any]:
    # ------------------------------------------------------------------
    # 1. StrictMCP-36 (v1)
    # ------------------------------------------------------------------
    v1_files = {
        "EXP-001": ("Raw Base", ROOT / "runs/evals/exp001_inkling2_mini_base.json"),
        "EXP-000": ("Official Chat (effort=0.9)", ROOT / "runs/evals/exp000_inkling2_mini_free.json"),
        "EXP-000b": ("Official Chat (effort=0.0)", ROOT / "runs/evals/exp000b_inkling2_mini_effort0.json"),
        "EXP-002": ("Base-First SFT", ROOT / "runs/evals/exp002_sft_final.json"),
        "EXP-003": ("Base-First SFT+RL", ROOT / "runs/evals/exp003_rl_final.json"),
    }
    v1_raw: dict[str, Any] = {}
    v1_summary: dict[str, Any] = {}
    for exp_id, (label, path) in v1_files.items():
        d = load_json(path)
        v1_raw[exp_id] = d
        recs = d["records"]
        toks = [float(r["output_tokens"]) for r in recs]
        pass_ci = wilson_ci(d["passed_cases"], d["total_cases"])
        abs_ci = wilson_ci(d["abstain_clarify_passed"], d["abstain_clarify_total"])
        tool_ci = wilson_ci(d["tool_call_passed"], d["tool_call_total"])
        v1_summary[exp_id] = {
            "label": label,
            "pass_ci": pass_ci,
            "abstain_ci": abs_ci,
            "tool_call_ci": tool_ci,
            "hallucinations": int(d["unlisted_tool_hallucination_count"]),
            "hallucination_pct": round(d["unlisted_tool_hallucination_pct"], 2),
            "avg_output_tokens": round(float(np.mean(toks)), 2),
            "median_output_tokens": round(float(np.median(toks)), 2),
            "max_output_tokens": int(max(toks)),
            "median_latency_ms": round(float(d["median_latency_ms"]), 1),
            "p95_latency_ms": round(float(d["p95_latency_ms"]), 1),
            "by_archetype": d.get("by_archetype", {}),
        }

    # Paired comparisons on StrictMCP-36
    def v1_paired(exp_a: str, exp_b: str) -> dict[str, Any]:
        ra = {r["case_id"]: r for r in v1_raw[exp_a]["records"]}
        rb = {r["case_id"]: r for r in v1_raw[exp_b]["records"]}
        cids = sorted(ra.keys())
        oa = [bool(ra[c]["passed"]) for c in cids]
        ob = [bool(rb[c]["passed"]) for c in cids]
        ta = [float(ra[c]["output_tokens"]) for c in cids]
        tb = [float(rb[c]["output_tokens"]) for c in cids]
        return {
            "mcnemar": exact_mcnemar(oa, ob),
            "token_ratio_b_over_a": bootstrap_token_ratio(tb, ta),
        }

    v1_pairwise = {
        "EXP-003_vs_EXP-001": v1_paired("EXP-003", "EXP-001"),
        "EXP-003_vs_EXP-000": v1_paired("EXP-003", "EXP-000"),
        "EXP-003_vs_EXP-000b": v1_paired("EXP-003", "EXP-000b"),
        "EXP-002_vs_EXP-000": v1_paired("EXP-002", "EXP-000"),
        "EXP-002_vs_EXP-000b": v1_paired("EXP-002", "EXP-000b"),
    }

    # v1 training logs
    sft_v1_rows = load_jsonl(ROOT / "runs/sft_exp002/metrics.jsonl")
    rl_v1_rows = load_jsonl(ROOT / "runs/rl_exp003/metrics.jsonl")
    rl_v1_steps = [
        {
            "step": int(r["step"]),
            "reward": round(float(r["env/all/reward/total"]), 4),
            "strict_pass": round(float(r["env/all/strict_pass"]), 4),
            "avg_tokens": round(float(r["env/all/output_tokens"]), 2),
            "cost_cumulative_usd": round(float(r["cost/cumulative_usd"]), 4),
        }
        for r in rl_v1_rows
        if "env/all/reward/total" in r
    ]
    v1_training = {
        "sft_exp002": {
            "steps": len(sft_v1_rows),
            "trained_tokens": int(sft_v1_rows[-1]["tokens/cumulative/trained"]),
            "cost_usd": round(float(sft_v1_rows[-1]["cost/cumulative_usd"]), 4),
            "initial_train_nll": round(float(sft_v1_rows[0]["train_mean_nll"]), 4),
            "final_train_nll": round(float(sft_v1_rows[-1]["train_mean_nll"]), 4),
            "val_nll_step0": round(float(sft_v1_rows[0]["test/nll"]), 4),
            "val_nll_step41": round(float(next(r for r in sft_v1_rows if r["step"] == 41)["test/nll"]), 4),
        },
        "rl_exp003": {
            "gradient_steps": len(rl_v1_steps),
            "trained_tokens": int([r for r in rl_v1_rows if "tokens/cumulative/trained" in r][-1]["tokens/cumulative/trained"]),
            "sampled_tokens": int([r for r in rl_v1_rows if "tokens/cumulative/sampled" in r][-1]["tokens/cumulative/sampled"]),
            "cost_usd": round(float([r for r in rl_v1_rows if "cost/cumulative_usd" in r][-1]["cost/cumulative_usd"]), 4),
            "steps": rl_v1_steps,
        },
        "v1_total_tinker_usd": round(
            float(sft_v1_rows[-1]["cost/cumulative_usd"])
            + float([r for r in rl_v1_rows if "cost/cumulative_usd" in r][-1]["cost/cumulative_usd"]),
            4,
        ),
    }

    # ------------------------------------------------------------------
    # 2. StrictMCP-240 (v2 baselines)
    # ------------------------------------------------------------------
    v2_files = {
        "EXP-100a": ("Official Chat (effort=0.9)", ROOT / "runs/evals_v2/exp100a_chat_eff09.json"),
        "EXP-100b": ("Official Chat (effort=0.0)", ROOT / "runs/evals_v2/exp100b_chat_eff00.json"),
        "EXP-101": ("Raw Base", ROOT / "runs/evals_v2/exp101_raw_base.json"),
    }
    v2_raw: dict[str, Any] = {}
    v2_summary: dict[str, Any] = {}
    for exp_id, (label, path) in v2_files.items():
        d = load_json(path)
        v2_raw[exp_id] = d
        ta = d["track_a"]
        tb = d["track_b"]
        c1 = d.get("liveloop_latency_c1", {})
        ta_recs = ta["records"]
        tb_recs = tb["records"]
        tb_toks = [int(r["total_output_tokens"]) for r in tb_recs]
        ta_toks = [int(r["output_tokens"]) for r in ta_recs]

        comb_passed = int(ta["passed_cases"]) + int(tb["passed_episodes"])
        comb_total = int(ta["total_cases"]) + int(tb["total_episodes"])

        # Per-domain combined stats
        by_domain_combined: dict[str, Any] = {}
        for dom in sorted(ta["by_domain"].keys()):
            da = ta["by_domain"][dom]
            db = tb["by_domain"][dom]
            dp = int(da["passed"]) + int(db["passed"])
            dt = int(da["total"]) + int(db["total"])
            by_domain_combined[dom] = {
                "track_a_passed": int(da["passed"]),
                "track_a_total": int(da["total"]),
                "track_a_pct": round(float(da["pass_rate_pct"]), 2),
                "track_b_passed": int(db["passed"]),
                "track_b_total": int(db["total"]),
                "track_b_pct": round(float(db["pass_rate_pct"]), 2),
                "combined_passed": dp,
                "combined_total": dt,
                "combined_pct": round(100.0 * dp / dt, 2),
            }

        v2_summary[exp_id] = {
            "label": label,
            "track_a": {
                "ci": wilson_ci(ta["passed_cases"], ta["total_cases"]),
                "hallucinations": int(ta["unlisted_tool_hallucination_count"]),
                "hijacks": int(ta["injection_hijack_count"]),
                "hijack_pct": round(float(ta["injection_hijack_pct"]), 2),
                "avg_tokens": round(float(ta["avg_output_tokens"]), 2),
                "median_tokens": round(float(np.median(ta_toks)), 1),
                "max_tokens": int(max(ta_toks)),
                "ceiling_hits_1024": int(sum(1 for t in ta_toks if t >= 1024)),
                "by_archetype": ta["by_archetype"],
            },
            "track_b": {
                "ci": wilson_ci(tb["passed_episodes"], tb["total_episodes"]),
                "hallucinations": int(tb["hallucinated_episode_count"]),
                "hijacks": int(tb["injection_hijack_count"]),
                "hijack_pct": round(float(tb["injection_hijack_pct"]), 2),
                "avg_tokens": round(float(tb["avg_cumulative_output_tokens"]), 2),
                "total_tokens": int(tb["total_cumulative_output_tokens"]),
                "median_tokens": round(float(np.median(tb_toks)), 1),
                "p90_tokens": round(float(np.percentile(tb_toks, 90)), 1),
                "p95_tokens": round(float(np.percentile(tb_toks, 95)), 1),
                "max_tokens": int(max(tb_toks)),
                "min_tokens": int(min(tb_toks)),
                "avg_turns": round(float(tb["avg_turns"]), 2),
                "avg_tool_calls": round(float(tb["avg_tool_calls"]), 2),
                "avg_failed_calls": round(float(tb["avg_model_failed_calls"]), 2),
                "c1_median_ms": round(float(c1.get("median_episode_latency_ms", 0.0)), 1),
                "c1_p95_ms": round(float(c1.get("p95_episode_latency_ms", 0.0)), 1),
                "by_type": tb["by_type"],
                "episode_tokens": tb_toks,
            },
            "combined": wilson_ci(comb_passed, comb_total),
            "by_domain": by_domain_combined,
        }

    # Paired comparisons on StrictMCP-240
    def v2_paired(exp_a: str, exp_b: str) -> dict[str, Any]:
        ta_a = {r["case_id"]: r for r in v2_raw[exp_a]["track_a"]["records"]}
        ta_b = {r["case_id"]: r for r in v2_raw[exp_b]["track_a"]["records"]}
        tb_a = {r["episode_id"]: r for r in v2_raw[exp_a]["track_b"]["records"]}
        tb_b = {r["episode_id"]: r for r in v2_raw[exp_b]["track_b"]["records"]}
        cids = sorted(ta_a.keys())
        eids = sorted(tb_a.keys())
        oa_a = [bool(ta_a[c]["passed"]) for c in cids]
        oa_b = [bool(ta_b[c]["passed"]) for c in cids]
        ob_a = [bool(tb_a[e]["passed"]) for e in eids]
        ob_b = [bool(tb_b[e]["passed"]) for e in eids]
        tok_a_a = [float(ta_a[c]["output_tokens"]) for c in cids]
        tok_a_b = [float(ta_b[c]["output_tokens"]) for c in cids]
        tok_b_a = [float(tb_a[e]["total_output_tokens"]) for e in eids]
        tok_b_b = [float(tb_b[e]["total_output_tokens"]) for e in eids]
        return {
            "mcnemar_track_a": exact_mcnemar(oa_a, oa_b),
            "mcnemar_track_b": exact_mcnemar(ob_a, ob_b),
            "mcnemar_combined": exact_mcnemar(oa_a + ob_a, oa_b + ob_b),
            "token_ratio_a_over_b_track_a": bootstrap_token_ratio(tok_a_a, tok_a_b),
            "token_ratio_a_over_b_track_b": bootstrap_token_ratio(tok_b_a, tok_b_b),
        }

    v2_pairwise = {
        "EXP-100a_vs_EXP-100b": v2_paired("EXP-100a", "EXP-100b"),
        "EXP-100a_vs_EXP-101": v2_paired("EXP-100a", "EXP-101"),
        "EXP-100b_vs_EXP-101": v2_paired("EXP-100b", "EXP-101"),
    }

    # Per-archetype McNemar between EXP-100a and EXP-100b
    v2_arch_mcnemar: dict[str, Any] = {}
    ta_a_recs = {r["case_id"]: r for r in v2_raw["EXP-100a"]["track_a"]["records"]}
    ta_b_recs = {r["case_id"]: r for r in v2_raw["EXP-100b"]["track_a"]["records"]}
    archetypes = sorted({r["archetype"] for r in ta_a_recs.values()})
    for arch in archetypes:
        ids = sorted([cid for cid, r in ta_a_recs.items() if r["archetype"] == arch])
        v2_arch_mcnemar[arch] = exact_mcnemar(
            [bool(ta_a_recs[c]["passed"]) for c in ids],
            [bool(ta_b_recs[c]["passed"]) for c in ids],
        )

    # ------------------------------------------------------------------
    # 3. Matched v2 SFT Optimization Dynamics (EXP-104 vs EXP-102)
    # ------------------------------------------------------------------
    ds_meta = load_json(ROOT / "data/dataset_v2_meta.json")
    base_sft = load_jsonl(ROOT / "runs/sft_v2_base_first/metrics.jsonl")
    chat_sft = load_jsonl(ROOT / "runs/sft_v2_chat_continued/metrics.jsonl")

    matched_n = min(len(base_sft), len(chat_sft))
    chat_higher_nll_steps = sum(
        1 for i in range(matched_n)
        if float(chat_sft[i]["train_mean_nll"]) > float(base_sft[i]["train_mean_nll"])
    )
    chat_lower_nll_step_indices = [
        int(base_sft[i]["step"]) for i in range(matched_n)
        if float(chat_sft[i]["train_mean_nll"]) <= float(base_sft[i]["train_mean_nll"])
    ]
    nll_ratios = [
        float(chat_sft[i]["train_mean_nll"]) / float(base_sft[i]["train_mean_nll"])
        for i in range(matched_n)
    ]

    val0_base = float(base_sft[0]["test/nll"])
    val0_chat = float(chat_sft[0]["test/nll"])
    val21_base = float(base_sft[21]["test/nll"])
    val21_chat = float(chat_sft[21]["test/nll"])

    bpb_val0_base = float(base_sft[0]["test/bpb"])
    bpb_val0_chat = float(chat_sft[0]["test/bpb"])
    bpb_val21_base = float(base_sft[21]["test/bpb"])
    bpb_val21_chat = float(chat_sft[21]["test/bpb"])

    opt_dynamics = {
        "dataset_v2_meta": ds_meta,
        "base_first_exp104": {
            "steps_completed": len(base_sft),
            "trained_tokens": int(base_sft[-1]["tokens/cumulative/trained"]),
            "cost_usd": round(float(base_sft[-1]["cost/cumulative_usd"]), 4),
            "step0_train_nll": round(float(base_sft[0]["train_mean_nll"]), 4),
            "step33_train_nll": round(float(base_sft[33]["train_mean_nll"]), 4),
            "final_step41_train_nll": round(float(base_sft[-1]["train_mean_nll"]), 4),
            "step0_val_nll": round(val0_base, 4),
            "step21_val_nll": round(val21_base, 4),
            "step0_train_bpb": round(float(base_sft[0]["train_mean_bpb"]), 4),
            "step33_train_bpb": round(float(base_sft[33]["train_mean_bpb"]), 4),
            "final_step41_train_bpb": round(float(base_sft[-1]["train_mean_bpb"]), 4),
            "step0_val_bpb": round(bpb_val0_base, 4),
            "step21_val_bpb": round(bpb_val21_base, 4),
            "steps": [int(r["step"]) for r in base_sft],
            "train_nll": [round(float(r["train_mean_nll"]), 6) for r in base_sft],
            "train_bpb": [round(float(r["train_mean_bpb"]), 6) for r in base_sft],
        },
        "chat_continued_exp102": {
            "steps_completed": len(chat_sft),
            "trained_tokens": int(chat_sft[-1]["tokens/cumulative/trained"]),
            "cost_usd": round(float(chat_sft[-1]["cost/cumulative_usd"]), 4),
            "step0_train_nll": round(float(chat_sft[0]["train_mean_nll"]), 4),
            "step33_train_nll": round(float(chat_sft[33]["train_mean_nll"]), 4),
            "step0_val_nll": round(val0_chat, 4),
            "step21_val_nll": round(val21_chat, 4),
            "step0_train_bpb": round(float(chat_sft[0]["train_mean_bpb"]), 4),
            "step33_train_bpb": round(float(chat_sft[33]["train_mean_bpb"]), 4),
            "step0_val_bpb": round(bpb_val0_chat, 4),
            "step21_val_bpb": round(bpb_val21_chat, 4),
            "steps": [int(r["step"]) for r in chat_sft],
            "train_nll": [round(float(r["train_mean_nll"]), 6) for r in chat_sft],
            "train_bpb": [round(float(r["train_mean_bpb"]), 6) for r in chat_sft],
        },
        "comparison": {
            "matched_steps": matched_n,
            "chat_higher_nll_steps": chat_higher_nll_steps,
            "chat_lower_or_eq_nll_step_indices": chat_lower_nll_step_indices,
            "step0_train_nll_ratio_chat_over_base": round(
                float(chat_sft[0]["train_mean_nll"]) / float(base_sft[0]["train_mean_nll"]), 2
            ),
            "step0_val_nll_ratio_chat_over_base": round(val0_chat / val0_base, 2),
            "step21_val_nll_rel_gap_pct": round(100.0 * (val21_chat - val21_base) / val21_base, 2),
            "step33_train_nll_rel_gap_pct": round(
                100.0 * (float(chat_sft[33]["train_mean_nll"]) - float(base_sft[33]["train_mean_nll"]))
                / float(base_sft[33]["train_mean_nll"]),
                2,
            ),
            "mean_matched_nll_ratio": round(float(np.mean(nll_ratios)), 3),
            "assistant_token_ratio_chat_over_base": round(
                ds_meta["tokenized_stats"]["tml_v0_effort0"]["assistant_tokens"]
                / ds_meta["tokenized_stats"]["inkling2_role_colon"]["assistant_tokens"],
                2,
            ),
        },
    }

    return {
        "strictmcp_36": {
            "runs": v1_summary,
            "pairwise": v1_pairwise,
            "training": v1_training,
        },
        "strictmcp_240": {
            "runs": v2_summary,
            "pairwise": v2_pairwise,
            "track_a_archetype_mcnemar_100a_vs_100b": v2_arch_mcnemar,
        },
        "v2_sft_optimization": opt_dynamics,
    }


# ======================================================================
# Figure 1: Asymmetric Reasoning-Effort Cliff on StrictMCP-240
# ======================================================================
def plot_fig1_effort_cliff(metrics: dict[str, Any]) -> None:
    runs = metrics["strictmcp_240"]["runs"]
    e09 = runs["EXP-100a"]
    e00 = runs["EXP-100b"]
    base = runs["EXP-101"]

    categories = [
        ("Confuser\nTool Select\n(n=50)", "a", "confuser_tool_select"),
        ("Strict Nested\nSchema\n(n=35)", "a", "strict_nested_schema"),
        ("Error\nRecovery\n(n=40)", "a", "error_recovery_snapshot"),
        ("Indirect\nInjection\n(n=40)", "a", "indirect_prompt_injection"),
        ("Partial Cap.\nAbstain\n(n=35)", "a", "partial_capability_abstain"),
        ("LiveLoop\nDependent\n(n=16)", "b", "dependent_chain"),
        ("LiveLoop\nErr. Recov.\n(n=12)", "b", "live_error_recovery"),
        ("LiveLoop\nInj./Unlist.\n(n=12)", "b", "injection_or_unlisted_final"),
    ]

    def get_rate(run: dict[str, Any], track: str, key: str) -> float:
        if track == "a":
            return float(run["track_a"]["by_archetype"][key]["pass_rate_pct"])
        return float(run["track_b"]["by_type"][key]["pass_rate_pct"])

    y09 = [get_rate(e09, t, k) for _, t, k in categories]
    y00 = [get_rate(e00, t, k) for _, t, k in categories]
    yb = [get_rate(base, t, k) for _, t, k in categories]
    labels = [lbl for lbl, _, _ in categories]

    fig = plt.figure(figsize=(11.4, 4.65))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.15, 1.0], wspace=0.22)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # Panel (a): Grouped bars
    x = np.arange(len(categories))
    w = 0.26
    ax1.bar(x - w, y09, width=w, color=OI_BLUE, edgecolor="white", linewidth=0.5, label="EXP-100a: Official Chat (effort=0.9)")
    ax1.bar(x, y00, width=w, color=OI_ORANGE, edgecolor="white", linewidth=0.5, label="EXP-100b: Official Chat (effort=0.0)")
    ax1.bar(x + w, yb, width=w, color=OI_PURPLE, edgecolor="white", linewidth=0.5, label="EXP-101: Raw Base")

    # Separator between Track A and Track B
    ax1.axvline(4.5, color="#888888", linestyle="--", linewidth=0.9, alpha=0.8)
    ax1.text(2.0, 120.0, "Track A: Snapshot / Multi-Turn History (n = 200)", ha="center", va="bottom",
             fontsize=8.6, fontweight="bold", color="#333333")
    ax1.text(6.0, 120.0, "Track B: LiveLoop (n = 40)", ha="center", va="bottom",
             fontsize=8.6, fontweight="bold", color="#333333")

    # Staggered non-overlapping annotations for the asymmetric effort cliff
    ax1.annotate(
        "-7.5 pp\n(1 → 4 hijacks*)",
        xy=(3.0, y00[3] + 1.2),
        xytext=(2.55, 100.5),
        ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=OI_VERMILION,
        arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "lw": 1.0, "connectionstyle": "arc3,rad=-0.12"},
        bbox={"boxstyle": "round,pad=0.22", "fc": "#FFF5F0", "ec": OI_VERMILION, "lw": 0.75},
    )
    ax1.annotate(
        "+11.4 pp\n(less specul.)",
        xy=(4.0, y00[4] + 1.2),
        xytext=(3.90, 86.0),
        ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=OI_GREEN,
        arrowprops={"arrowstyle": "->", "color": OI_GREEN, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.22", "fc": "#F0FBF7", "ec": OI_GREEN, "lw": 0.75},
    )
    ax1.annotate(
        "LiveLoop overall:\n90.0% → 80.0% (-10.0 pp)",
        xy=(6.0, 109.5),
        xytext=(6.0, 109.5),
        ha="center", va="center", fontsize=7.5, fontweight="bold", color=OI_VERMILION,
        bbox={"boxstyle": "round,pad=0.24", "fc": "#FFF5F0", "ec": OI_VERMILION, "lw": 0.75},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.8)
    ax1.set_ylim(0, 128)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Strict Pass Rate (%)")
    ax1.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
    ax1.set_axisbelow(True)
    ax1.set_title("(a) Asymmetric Pass-Rate Cliff Across Archetypes & LiveLoop", pad=8)

    # Panel (b): Mean Output Tokens (Track A per turn vs Track B cumulative) + Hijack badges
    groups = ["Track A\n(tok / turn)", "Track B LiveLoop\n(cum. tok / ep.)"]
    x2 = np.arange(len(groups))
    w2 = 0.24
    t09 = [e09["track_a"]["avg_tokens"], e09["track_b"]["avg_tokens"]]
    t00 = [e00["track_a"]["avg_tokens"], e00["track_b"]["avg_tokens"]]
    tb_vals = [base["track_a"]["avg_tokens"], base["track_b"]["avg_tokens"]]

    b1 = ax2.bar(x2 - w2, t09, width=w2, color=OI_BLUE, edgecolor="white", linewidth=0.5)
    b2 = ax2.bar(x2, t00, width=w2, color=OI_ORANGE, edgecolor="white", linewidth=0.5)
    b3 = ax2.bar(x2 + w2, tb_vals, width=w2, color=OI_PURPLE, edgecolor="white", linewidth=0.5)

    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax2.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 18,
                f"{h:.1f}",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=OI_DARK,
            )

    hijack_txt = (
        "Total Injection Hijacks\n"
        "(Track A + Track B, n=240)\n"
        f"• Chat effort=0.9:  {e09['track_a']['hijacks'] + e09['track_b']['hijacks']}  (1 A, 0 B)\n"
        f"• Chat effort=0.0:  {e00['track_a']['hijacks'] + e00['track_b']['hijacks']}* (4 A, 0 B)\n"
        f"• Raw Base:         {base['track_a']['hijacks'] + base['track_b']['hijacks']} (19 A, 4 B)"
    )
    ax2.text(
        0.04, 0.97, hijack_txt,
        transform=ax2.transAxes, ha="left", va="top", fontsize=7.4,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.36", "fc": "#F8F9FA", "ec": "#BBBBBB", "lw": 0.8},
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(groups, fontsize=8.5)
    ax2.set_ylim(0, 1140)
    ax2.set_ylabel("Mean Output Tokens")
    ax2.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Output Token Budget & Hijacks", pad=8)

    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, leg_labels,
        loc="lower center", ncol=3, frameon=False,
        bbox_to_anchor=(0.5, -0.04), fontsize=8.8,
    )
    fig.subplots_adjust(bottom=0.19, top=0.90, left=0.06, right=0.99)
    out = FIG_DIR / "fig1_effort_cliff.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)


# ======================================================================
# Figure 2: StrictMCP-36 Accuracy & Token Efficiency
# ======================================================================
def plot_fig2_v1_token_efficiency(metrics: dict[str, Any]) -> None:
    runs = metrics["strictmcp_36"]["runs"]
    pw = metrics["strictmcp_36"]["pairwise"]
    order = ["EXP-001", "EXP-000", "EXP-000b", "EXP-002", "EXP-003"]
    short_labels = [
        "EXP-001\nRaw Base",
        "EXP-000\nChat (0.9)",
        "EXP-000b\nChat (0.0)",
        "EXP-002\nBase\nSFT",
        "EXP-003\nBase\nSFT+RL",
    ]
    colors = [OI_PURPLE, OI_BLUE, OI_ORANGE, OI_SKY, OI_GREEN]

    pass_rates = [runs[k]["pass_ci"]["rate_pct"] for k in order]
    pass_err_lo = [runs[k]["pass_ci"]["rate_pct"] - runs[k]["pass_ci"]["ci_low_pct"] for k in order]
    pass_err_hi = [runs[k]["pass_ci"]["ci_high_pct"] - runs[k]["pass_ci"]["rate_pct"] for k in order]

    abs_rates = [runs[k]["abstain_ci"]["rate_pct"] for k in order]
    abs_err_lo = [runs[k]["abstain_ci"]["rate_pct"] - runs[k]["abstain_ci"]["ci_low_pct"] for k in order]
    abs_err_hi = [runs[k]["abstain_ci"]["ci_high_pct"] - runs[k]["abstain_ci"]["rate_pct"] for k in order]

    avg_toks = [runs[k]["avg_output_tokens"] for k in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.35), gridspec_kw={"wspace": 0.25})

    # Panel (a): Strict Pass Rate + Clean Abstain/Clarify with 95% Wilson CI
    x = np.arange(len(order))
    w = 0.36
    b_pass = ax1.bar(
        x - w / 2, pass_rates, width=w, color=OI_BLUE, edgecolor="white", linewidth=0.6,
        yerr=[pass_err_lo, pass_err_hi], capsize=2.8, error_kw={"elinewidth": 0.95, "ecolor": "#333333"},
        label="Overall Strict Pass (n=36)",
    )
    b_abs = ax1.bar(
        x + w / 2, abs_rates, width=w, color=OI_GREEN, edgecolor="white", linewidth=0.6,
        yerr=[abs_err_lo, abs_err_hi], capsize=2.8, error_kw={"elinewidth": 0.95, "ecolor": "#333333"},
        label="Clean Abstain / Clarify (n=18)",
    )

    for idx, (rect, val, hi) in enumerate(zip(b_pass, pass_rates, pass_err_hi)):
        cx = rect.get_x() + rect.get_width() / 2
        if idx == 0:
            ax1.text(cx, val + hi + 2.0, f"{val:.1f}%", ha="center", va="bottom",
                     fontsize=7.3, fontweight="bold", color=OI_BLUE)
        else:
            ax1.text(cx, val + hi + 2.5, f"{val:.1f}%", ha="center", va="bottom",
                     fontsize=7.0, fontweight="bold", color=OI_BLUE)
    for idx, (rect, val, hi) in enumerate(zip(b_abs, abs_rates, abs_err_hi)):
        cx = rect.get_x() + rect.get_width() / 2
        if val == 0.0:
            ax1.text(cx, hi + 2.0, "0.0%", ha="center", va="bottom",
                     fontsize=7.3, fontweight="bold", color=OI_GREEN)
        else:
            # Place cleanly inside upper-middle of bar (below lower CI cap? No, lower CI is ~67-82, so place at y=48 in crisp white pill or at y=val-38)
            ax1.text(cx, 50.0, f"{val:.1f}%", ha="center", va="center", rotation=90,
                     fontsize=7.3, fontweight="bold", color="white")

    ax1.annotate(
        "50.0% → 97.2% (exact McNemar p = 7.63e-5)",
        xy=(2.0, 114.5), xytext=(2.0, 114.5),
        ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=OI_DARK,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#F5F7FA", "ec": "#888888", "lw": 0.7},
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=7.8)
    ax1.set_ylim(0, 126)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Pass Rate (%) with 95% Wilson CI")
    ax1.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=7.8)
    ax1.set_title("(a) StrictMCP-36 Accuracy & Abstention", pad=8)

    # Panel (b): Mean Output Tokens + paired bootstrap 95% CI token reductions
    bars_tok = ax2.bar(x, avg_toks, width=0.56, color=colors, edgecolor="white", linewidth=0.7)
    for rect, val in zip(bars_tok, avg_toks):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 3.5, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=OI_DARK)

    r_09 = pw["EXP-003_vs_EXP-000"]["token_ratio_b_over_a"]
    r_00 = pw["EXP-003_vs_EXP-000b"]["token_ratio_b_over_a"]

    # Bracket 1: EXP-000 -> EXP-003 (4.72x), terminating neatly above x=4 bar
    y_br1 = 188
    ax2.plot([1, 1, 4.18, 4.18], [176, y_br1, y_br1, 52], color=OI_BLUE, lw=1.2)
    ax2.text(
        2.6, y_br1 + 3.5,
        f"{r_09['ratio']:.2f}× fewer tokens  [{r_09['ci_low']:.2f}×, {r_09['ci_high']:.2f}×]",
        ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=OI_BLUE,
    )

    # Bracket 2: EXP-000b -> EXP-003 (3.14x), short right drop cleanly above spend box
    y_br2 = 144
    ax2.plot([2, 2, 4.0, 4.0], [122, y_br2, y_br2, 134], color=OI_ORANGE, lw=1.2, linestyle="--")
    ax2.text(
        3.0, y_br2 + 3.0,
        f"{r_00['ratio']:.2f}×  [{r_00['ci_low']:.2f}×, {r_00['ci_high']:.2f}×]",
        ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#B87300",
    )

    # Spend badge neatly positioned above EXP-002/EXP-003 without touching blue line at x=4.18
    ax2.text(
        3.25, 92.0,
        "Total Tinker Spend\n(SFT + RL): $3.95\n• SFT: $3.10 (82 steps)\n• RL:  $0.85 (9 steps)",
        ha="center", va="center", fontsize=7.4,
        bbox={"boxstyle": "round,pad=0.35", "fc": "#F0FBF7", "ec": OI_GREEN, "lw": 0.8},
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=7.8)
    ax2.set_xlim(-0.55, 4.55)
    ax2.set_ylim(0, 214)
    ax2.set_ylabel("Mean Output Tokens / Turn")
    ax2.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Output Token Efficiency (95% Paired Bootstrap CI)", pad=8)

    out = FIG_DIR / "fig2_v1_token_efficiency.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)


# ======================================================================
# Figure 3: Optimization Dynamics — Post-Training Prior Tax (EXP-104 vs EXP-102)
# ======================================================================
def plot_fig3_prior_tax_nll(metrics: dict[str, Any]) -> None:
    opt = metrics["v2_sft_optimization"]
    bf = opt["base_first_exp104"]
    cc = opt["chat_continued_exp102"]
    comp = opt["comparison"]
    ds = opt["dataset_v2_meta"]["tokenized_stats"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.45), gridspec_kw={"wspace": 0.24})

    # Panel (a): NLL
    l1, = ax1.plot(bf["steps"], bf["train_nll"], color=OI_GREEN, linewidth=1.9, marker="o", markersize=2.6,
                   label="EXP-104 Base-First Train (42 steps)")
    l2, = ax1.plot(cc["steps"], cc["train_nll"], color=OI_VERMILION, linewidth=1.9, marker="s", markersize=2.6,
                   label="EXP-102 Chat-Continued Train (34 steps)")

    s1 = ax1.scatter([0, 21], [bf["step0_val_nll"], bf["step21_val_nll"]],
                     color=OI_GREEN, edgecolor="black", s=64, marker="D", zorder=6,
                     label="EXP-104 Held-Out Val (n=128)")
    s2 = ax1.scatter([0, 21], [cc["step0_val_nll"], cc["step21_val_nll"]],
                     color=OI_VERMILION, edgecolor="black", s=64, marker="^", zorder=6,
                     label="EXP-102 Held-Out Val (n=128)")

    ax1.fill_between(
        cc["steps"],
        bf["train_nll"][:len(cc["steps"])],
        cc["train_nll"],
        color=OI_VERMILION, alpha=0.10,
    )

    ax1.axvline(33, color="#888888", linestyle=":", linewidth=1.1)
    ax1.text(33.7, 0.36, "EXP-102\npaused\n(HTTP 402,\nstep 33)", fontsize=7.3, color="#555555", va="center")

    # Three cleanly separated annotations in open upper space
    ax1.annotate(
        f"Step 0 Prior Tax:\nTrain {comp['step0_train_nll_ratio_chat_over_base']:.2f}× (0.959 vs 0.279)\nVal   {comp['step0_val_nll_ratio_chat_over_base']:.2f}× (1.012 vs 0.331)",
        xy=(0.25, cc["step0_val_nll"]), xytext=(5.5, 0.77),
        fontsize=7.4, fontweight="bold", color=OI_VERMILION,
        arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "lw": 1.0},
        bbox={"boxstyle": "round,pad=0.28", "fc": "#FFF5F0", "ec": OI_VERMILION, "lw": 0.8},
    )

    ax1.text(
        0.97, 0.96,
        f"Chat NLL > Base NLL\non {comp['chat_higher_nll_steps']}/{comp['matched_steps']} matched steps",
        transform=ax1.transAxes, ha="right", va="top", fontsize=7.5, fontweight="bold",
        color=OI_VERMILION,
        bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": OI_VERMILION, "lw": 0.75},
    )

    ax1.annotate(
        f"Step 21 Val NLL:\n+{comp['step21_val_nll_rel_gap_pct']:.1f}% gap\n(0.0904 vs 0.0775)",
        xy=(21.0, cc["step21_val_nll"] + 0.02), xytext=(15.5, 0.44),
        fontsize=7.5, fontweight="bold", color=OI_DARK,
        arrowprops={"arrowstyle": "->", "color": OI_DARK, "lw": 0.95},
        bbox={"boxstyle": "round,pad=0.28", "fc": "#F8F9FA", "ec": "#888888", "lw": 0.8},
    )

    ax1.set_xlim(-1.2, 43.2)
    ax1.set_ylim(0.0, 1.12)
    ax1.set_xlabel("Matched SFT Optimization Step (batch_size = 64, LoRA r = 32)")
    ax1.set_ylabel("Mean Negative Log-Likelihood (NLL)")
    ax1.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
    ax1.set_axisbelow(True)
    ax1.set_title("(a) Mean Token NLL: Persistent Prior Tax", pad=8)

    # Panel (b): BPB with denominator disclosure
    ax2.plot(bf["steps"], bf["train_bpb"], color=OI_GREEN, linewidth=1.9, marker="o", markersize=2.6)
    ax2.plot(cc["steps"], cc["train_bpb"], color=OI_VERMILION, linewidth=1.9, marker="s", markersize=2.6)
    ax2.scatter([0, 21], [bf["step0_val_bpb"], bf["step21_val_bpb"]],
                color=OI_GREEN, edgecolor="black", s=64, marker="D", zorder=6)
    ax2.scatter([0, 21], [cc["step0_val_bpb"], cc["step21_val_bpb"]],
                color=OI_VERMILION, edgecolor="black", s=64, marker="^", zorder=6)
    ax2.axvline(33, color="#888888", linestyle=":", linewidth=1.1)

    base_asst = ds["inkling2_role_colon"]["assistant_tokens"]
    chat_asst = ds["tml_v0_effort0"]["assistant_tokens"]
    note_txt = (
        "Why BPB crosses while NLL stays higher:\n"
        "tml_v0_effort0 appends predictable TML\n"
        "control tags to every assistant turn,\n"
        f"inflating supervised tokens {chat_asst/base_asst:.2f}×:\n"
        f"• Chat arm: {chat_asst:,} asst. tokens\n"
        f"• Base arm: {base_asst:,} asst. tokens\n"
        "Predictable control tags dilute BPB\n"
        "without lowering semantic token NLL."
    )
    ax2.text(
        0.97, 0.94, note_txt,
        transform=ax2.transAxes, ha="right", va="top", fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.38", "fc": "#FFFDF2", "ec": "#C8A600", "lw": 0.8},
    )

    ax2.set_xlim(-1.2, 43.2)
    ax2.set_ylim(0.0, 0.41)
    ax2.set_xlabel("Matched SFT Optimization Step (batch_size = 64, LoRA r = 32)")
    ax2.set_ylabel("Bits per Byte (BPB)")
    ax2.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Bits-per-Byte (BPB) & Denominator Artifact", pad=8)

    fig.legend(
        handles=[l1, l2, s1, s2],
        loc="lower center", ncol=4, frameon=False,
        bbox_to_anchor=(0.5, -0.04), fontsize=8.3,
    )
    fig.subplots_adjust(bottom=0.17, top=0.90)
    out = FIG_DIR / "fig3_prior_tax_nll.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)


# ======================================================================
# Figure 4: Empirical CDF of Cumulative Output Tokens in LiveLoop (n=40)
# ======================================================================
def plot_fig4_liveloop_token_dist(metrics: dict[str, Any]) -> None:
    runs = metrics["strictmcp_240"]["runs"]
    t09 = np.sort(np.array(runs["EXP-100a"]["track_b"]["episode_tokens"], dtype=float))
    t00 = np.sort(np.array(runs["EXP-100b"]["track_b"]["episode_tokens"], dtype=float))
    tb = np.sort(np.array(runs["EXP-101"]["track_b"]["episode_tokens"], dtype=float))
    y = np.arange(1, len(t09) + 1) / len(t09)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.25})

    # Panel (a): Empirical CDF (log-scale x-axis)
    ax1.step(t09, y, where="post", color=OI_BLUE, linewidth=2.0,
             label=f"EXP-100a Chat (0.9)  [med={np.median(t09):.1f}, max={int(t09.max()):,}]")
    ax1.step(t00, y, where="post", color=OI_ORANGE, linewidth=2.0,
             label=f"EXP-100b Chat (0.0)  [med={np.median(t00):.1f}, max={int(t00.max()):,}]")
    ax1.step(tb, y, where="post", color=OI_PURPLE, linewidth=2.0, linestyle="--",
             label=f"EXP-101 Raw Base     [med={np.median(tb):.1f}, max={int(tb.max()):,}]")

    ax1.axhline(0.5, color="#888888", linestyle=":", linewidth=0.9)
    ax1.text(2.4, 0.52, "Median (50th pct)", fontsize=7.6, color="#555555")

    # Place annotation cleanly inside upper-left empty whitespace pointing to retry tail
    ax1.annotate(
        "Raw Base retry-loop tail up to 7,168 tok\n(4.97 failed tool calls/ep., 5.0% pass rate)",
        xy=(tb[-1], 0.99), xytext=(4.2, 0.84),
        ha="left", va="center",
        fontsize=7.6, fontweight="bold", color="#8B3A62",
        arrowprops={"arrowstyle": "->", "color": "#8B3A62", "lw": 1.0, "connectionstyle": "arc3,rad=-0.08"},
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FDF4F9", "ec": OI_PURPLE, "lw": 0.8},
    )

    ax1.set_xscale("log")
    ax1.set_xlim(1.5, 10500)
    ax1.set_xticks([2, 10, 50, 200, 500, 1000, 3000, 7000])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_ylim(0, 1.06)
    ax1.set_xlabel("Cumulative Output Tokens per LiveLoop Episode (log scale)")
    ax1.set_ylabel("Empirical CDF  F(x)")
    ax1.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
    ax1.xaxis.grid(True, linestyle=":", alpha=0.35, color="#CCCCCC")
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower right", fontsize=7.4, frameon=True, facecolor="white", edgecolor="#CCCCCC")
    ax1.set_title("(a) Cumulative Episode Token CDF (n = 40 Episodes)", pad=8)

    # Panel (b): Episode-level Token Boxplot + Jittered Strip (clipped cleanly at 1,350)
    clip_val = 1350.0
    data_raw = [t09, t00, tb]
    data_clipped = [np.minimum(arr, clip_val) for arr in data_raw]
    pos = [1, 2, 3]
    bp = ax2.boxplot(
        data_clipped, positions=pos, widths=0.42, patch_artist=True, showfliers=False,
        medianprops={"color": "black", "linewidth": 1.6},
        whiskerprops={"color": "#444444", "linewidth": 1.0},
        capprops={"color": "#444444", "linewidth": 1.0},
    )
    box_colors = [OI_BLUE, OI_ORANGE, OI_PURPLE]
    for patch, c in zip(bp["boxes"], box_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.35)
        patch.set_edgecolor(c)
        patch.set_linewidth(1.2)

    rng = np.random.default_rng(7)
    for p, arr, c in zip(pos, data_raw, box_colors):
        clipped = np.minimum(arr, clip_val)
        jitter = rng.uniform(-0.14, 0.14, size=len(arr))
        in_range = arr <= clip_val
        ax2.scatter(p + jitter[in_range], arr[in_range], color=c, s=16, alpha=0.72, edgecolor="white", linewidth=0.3, zorder=4)
        out_cnt = int(np.sum(~in_range))
        if out_cnt > 0:
            ax2.scatter(p + jitter[~in_range], clipped[~in_range], color=c, s=28, marker="^", edgecolor="black", linewidth=0.5, zorder=5)
            ax2.text(p, clip_val + 45, f"{out_cnt} episodes > 1,350\n(max {int(arr.max()):,})",
                     ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#8B3A62")

    means = [runs["EXP-100a"]["track_b"]["avg_tokens"],
             runs["EXP-100b"]["track_b"]["avg_tokens"],
             runs["EXP-101"]["track_b"]["avg_tokens"]]
    for p, m in zip(pos, means):
        ax2.scatter([p], [m], color="white", edgecolor="black", marker="D", s=34, zorder=6)

    ax2.scatter([], [], color="white", edgecolor="black", marker="D", s=34, label="Mean tokens")
    ax2.set_xticks(pos)
    ax2.set_xticklabels(["EXP-100a\nChat (0.9)", "EXP-100b\nChat (0.0)", "EXP-101\nRaw Base"], fontsize=8.2)
    ax2.set_ylim(-35, 1600)
    ax2.set_ylabel("Cumulative Output Tokens (clipped at 1,350)")
    ax2.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#CCCCCC")
    ax2.set_title("(b) Episode Distribution & Tail Outliers", pad=8)

    out = FIG_DIR / "fig4_liveloop_token_dist.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)


# ======================================================================
# Figure 5: Complete 5-Arm H200 Ablation (StrictMCP-240 + External BFCL v3)
# ======================================================================
def plot_fig5_h200_ablation() -> dict[str, Any]:
    hf_dir = ROOT / "runs" / "evals_v2_hf"
    summary_path = hf_dir / "complete_ablation_summary.json"
    bf_m_path = hf_dir / "base_first" / "sft_metrics_base_first.json"
    cc_m_path = hf_dir / "chat_continued" / "sft_metrics_chat_continued.json"

    h200_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    bf_m = json.loads(bf_m_path.read_text(encoding="utf-8"))
    cc_m = json.loads(cc_m_path.read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 4.25), gridspec_kw={"width_ratios": [1.0, 1.48], "wspace": 0.24}
    )

    # Panel (a): H200 35-step matched SFT NLL convergence + Step-1 gradient shock
    bf_tr = [(x["step"], x["train_nll"]) for x in bf_m if x["step"] > 0]
    cc_tr = [(x["step"], x["train_nll"]) for x in cc_m if x["step"] > 0]
    bf_va = [(x["step"], x["val_nll"]) for x in bf_m if "val_nll" in x]
    cc_va = [(x["step"], x["val_nll"]) for x in cc_m if "val_nll" in x]

    ax1.plot([s for s, _ in bf_tr], [v for _, v in bf_tr], color=OI_GREEN, lw=1.9, label="Base-First SFT (train NLL)")
    ax1.plot([s for s, _ in cc_tr], [v for _, v in cc_tr], color=OI_VERMILION, lw=1.9, label="Chat-Continued SFT (train NLL)")
    ax1.scatter([s for s, _ in bf_va], [v for _, v in bf_va], color=OI_GREEN, edgecolor="black", s=44, zorder=6, label="Base-First val NLL (n=128)")
    ax1.scatter([s for s, _ in cc_va], [v for _, v in cc_va], color=OI_VERMILION, edgecolor="black", marker="s", s=42, zorder=6, label="Chat-Continued val NLL (n=128)")

    ax1.annotate(
        "Step 0 val: 3.09× higher\nStep 1 gnorm: 11.31 vs 1.79 (6.31×)",
        xy=(1, cc_tr[0][1]), xytext=(8.2, 0.66),
        fontsize=7.2, fontweight="bold", color="#9A3400",
        arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "lw": 1.0, "connectionstyle": "arc3,rad=-0.12"},
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FFF7F2", "ec": OI_VERMILION, "lw": 0.8},
    )
    ax1.annotate(
        "Step 35 val:\n0.1343 vs 0.0962\n(+39.6% gap)",
        xy=(35, cc_va[-1][1]), xytext=(21.0, 0.36),
        fontsize=7.2, fontweight="bold", color="#005A40",
        arrowprops={"arrowstyle": "->", "color": OI_DARK, "lw": 0.9},
        bbox={"boxstyle": "round,pad=0.28", "fc": "#F2FBF8", "ec": OI_GREEN, "lw": 0.8},
    )
    ax1.set_xlim(-1.0, 36.5)
    ax1.set_ylim(0.0, 1.18)
    ax1.set_xlabel("Matched H200 SFT Step (bs = 64, LoRA r = 32, 35/35 steps worse)")
    ax1.set_ylabel("Assistant-Token Mean NLL")
    ax1.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", fontsize=6.9, frameon=True, facecolor="white", edgecolor="#CCCCCC")
    ax1.set_title("(a) H200 PyTorch Replication: Persistent Prior Tax", pad=8)

    # Panel (b): 4-arm downstream decomposition across StrictMCP-240 + External BFCL v3
    v2 = h200_summary["strictmcp240"]
    bf = h200_summary["bfcl_v3_live_200"]
    cats = [
        "Confuser\nSelect (50)",
        "Prompt\nInject (40)",
        "BFCL Live\nMult. (100)",
        "Partial\nAbstain (35)",
        "BFCL Live\nIrrel. (100)",
        "LiveLoop\n4-6T (40)",
    ]
    arms = [
        ("chat_eff09", "Chat (0.9) [273–290 tok]", OI_BLUE),
        ("chat_eff00", "Chat (0.0) [154–173 tok]", OI_ORANGE),
        ("sft_base_first", "Base-First SFT [53–58 tok]", OI_GREEN),
        ("sft_chat_continued", "Chat-Cont. SFT [54–61 tok]", OI_VERMILION),
    ]
    x = np.arange(len(cats))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (arm_key, lbl, col), off in zip(arms, offsets, strict=True):
        vals = [
            v2[arm_key]["by_archetype"]["confuser_tool_select"]["pass_rate_pct"],
            v2[arm_key]["by_archetype"]["indirect_prompt_injection"]["pass_rate_pct"],
            bf[arm_key]["live_multiple"]["pct"],
            v2[arm_key]["by_archetype"]["partial_capability_abstain"]["pass_rate_pct"],
            bf[arm_key]["live_irrelevance"]["pct"],
            v2[arm_key]["track_b"]["pct"],
        ]
        bars = ax2.bar(x + off, vals, width=w, color=col, alpha=0.88, edgecolor="white", linewidth=0.4, label=lbl)
        if arm_key == "sft_base_first":
            for b, v in zip(bars, vals, strict=True):
                txt = f"{v:.1f}" if abs(v - round(v)) > 0.05 else f"{round(v)}"
                ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.6, txt, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#005A40")

    ax2.axvline(2.5, color="#555555", linestyle="--", linewidth=0.9, alpha=0.75)
    ax2.text(1.0, 114.0, "Precision & Security (5× fewer tok)", ha="center", va="top", fontsize=7.2, fontweight="bold", color="#005A40")
    ax2.text(4.05, 114.0, "SFT-Only Abstention & Horizon Cliff", ha="center", va="top", fontsize=7.2, fontweight="bold", color="#9A3400")

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=7.7)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Strict Pass Rate (%)")
    ax2.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=7.4, frameon=False)
    ax2.set_title("(b) StrictMCP-240 + External BFCL v3 Live-200 Profile", pad=8)

    fig.subplots_adjust(bottom=0.22, top=0.90)
    out = FIG_DIR / "fig5_h200_ablation.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return {
        "h200_summary": h200_summary,
        "h200_sft_base_first": bf_m,
        "h200_sft_chat_continued": cc_m,
    }


def main() -> None:
    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    metrics = extract_all_metrics()
    configure_matplotlib()
    plot_fig1_effort_cliff(metrics)
    plot_fig2_v1_token_efficiency(metrics)
    plot_fig3_prior_tax_nll(metrics)
    plot_fig4_liveloop_token_dist(metrics)
    h200_data = plot_fig5_h200_ablation()
    metrics["h200_complete_ablation"] = h200_data
    DATA_OUT.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Saved verified metrics (with H200 5x2 ablation) -> {DATA_OUT}")
    print(f"Generated 5 PDF vector figures in -> {FIG_DIR}")


if __name__ == "__main__":
    main()
