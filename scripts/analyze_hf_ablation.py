"""Download completed H200 ablation artifacts from private HF dataset and compute exact statistics.

Merges:
  - Existing Tinker v2 baselines in runs/evals_v2/ (exp100a_chat_eff09, exp100b_chat_eff00, exp101_raw_base)
  - H200 HF Jobs outputs in runs/evals_v2_hf/:
      - base_first/bfcl_raw_base.json
      - base_first/sft_metrics_base_first.json
      - base_first/strictmcp240_base_first.json
      - base_first/bfcl_sft_base_first.json
      - chat_continued/bfcl_chat_eff00.json
      - chat_continued/bfcl_chat_eff09.json
      - chat_continued/sft_metrics_chat_continued.json
      - chat_continued/strictmcp240_chat_continued.json
      - chat_continued/bfcl_sft_chat_continued.json

Outputs:
  - runs/evals_v2_hf/complete_ablation_summary.json
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

WILSON_Z = 1.959963984540054


def wilson_ci(passed: int, total: int) -> dict[str, Any]:
    if total <= 0:
        return {"passed": 0, "total": 0, "pct": 0.0, "lo": 0.0, "hi": 0.0}
    p = passed / total
    z2 = WILSON_Z * WILSON_Z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (WILSON_Z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return {
        "passed": passed,
        "total": total,
        "pct": round(100.0 * p, 2),
        "lo": round(max(0.0, (center - half) * 100.0), 2),
        "hi": round(min(100.0, (center + half) * 100.0), 2),
    }


def exact_mcnemar(a: list[bool], b: list[bool]) -> dict[str, Any]:
    assert len(a) == len(b)
    a_only = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    b_only = sum(1 for x, y in zip(a, b, strict=True) if not x and y)
    m = a_only + b_only
    if m == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        p = min(1.0, (2 * sum(math.comb(m, i) for i in range(k + 1))) / (1 << m))
    return {
        "n": len(a),
        "a_pass": sum(a),
        "b_pass": sum(b),
        "a_only": a_only,
        "b_only": b_only,
        "delta_pp": round(100.0 * (sum(a) - sum(b)) / len(a), 2),
        "p_value": p,
    }


def bootstrap_ratio(base_toks: list[int], target_toks: list[int], n_boot: int = 10000, seed: int = 42) -> dict[str, float]:
    assert len(base_toks) == len(target_toks)
    n = len(base_toks)
    obs = sum(base_toks) / max(1, sum(target_toks))
    rng = random.Random(seed)
    ratios = []
    for _ in range(n_boot):
        s_b = 0
        s_t = 0
        for _ in range(n):
            idx = rng.randrange(n)
            s_b += base_toks[idx]
            s_t += target_toks[idx]
        if s_t > 0:
            ratios.append(s_b / s_t)
    ratios.sort()
    return {
        "ratio": round(obs, 2),
        "ci_low": round(ratios[int(0.025 * len(ratios))], 2),
        "ci_high": round(ratios[int(0.975 * len(ratios))], 2),
    }


def download_hf_results(repo_id: str, local_dir: Path) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    result_files = [f for f in files if f.startswith("results/") and f.endswith(".json")]
    print(f"Found {len(result_files)} result JSONs in {repo_id}:")
    for rf in sorted(result_files):
        rel = Path(rf).relative_to("results")
        dst = local_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        cached = hf_hub_download(repo_id=repo_id, filename=rf, repo_type="dataset", token=token)
        dst.write_bytes(Path(cached).read_bytes())
        print(f"  Downloaded -> {dst}")


def _extract_v2_vectors(data: dict[str, Any]) -> tuple[list[bool], list[bool], list[int], list[int]]:
    ta = sorted(data["track_a"]["records"], key=lambda r: r["case_id"])
    tb = sorted(data["track_b"]["records"], key=lambda r: r["episode_id"])
    return (
        [bool(r["passed"]) for r in ta],
        [bool(r["passed"]) for r in tb],
        [int(r["output_tokens"]) for r in ta],
        [int(r["total_output_tokens"]) for r in tb],
    )


def _extract_bfcl_vectors(data: dict[str, Any]) -> tuple[list[bool], list[bool], list[bool], list[int]]:
    recs = sorted(data["records"], key=lambda r: r["case_id"])
    all_p = [bool(r["passed"]) for r in recs]
    mult_p = [bool(r["passed"]) for r in recs if r["split"] == "live_multiple"]
    irrel_p = [bool(r["passed"]) for r in recs if r["split"] == "live_irrelevance"]
    toks = [int(r["output_tokens"]) for r in recs]
    return all_p, mult_p, irrel_p, toks


def main() -> None:
    hf_dir = REPO_ROOT / "runs" / "evals_v2_hf"
    hf_dir.mkdir(parents=True, exist_ok=True)

    if "--no-download" not in sys.argv:
        download_hf_results("bikrambrar/strictmcp-v2-bundle", hf_dir)

    # Load StrictMCP-240 arms
    tinker_dir = REPO_ROOT / "runs" / "evals_v2"
    v2_paths = {
        "raw_base": tinker_dir / "exp101_raw_base.json",
        "chat_eff09": tinker_dir / "exp100a_chat_eff09.json",
        "chat_eff00": tinker_dir / "exp100b_chat_eff00.json",
        "sft_chat_continued": hf_dir / "chat_continued" / "strictmcp240_chat_continued.json",
        "sft_base_first": hf_dir / "base_first" / "strictmcp240_base_first.json",
    }
    v2_arms: dict[str, dict[str, Any]] = {}
    for k, p in v2_paths.items():
        if p.exists():
            v2_arms[k] = json.loads(p.read_text(encoding="utf-8"))

    # Load BFCL v3 Live-200 arms
    bfcl_paths = {
        "raw_base": hf_dir / "base_first" / "bfcl_raw_base.json",
        "chat_eff09": hf_dir / "chat_continued" / "bfcl_chat_eff09.json",
        "chat_eff00": hf_dir / "chat_continued" / "bfcl_chat_eff00.json",
        "sft_chat_continued": hf_dir / "chat_continued" / "bfcl_sft_chat_continued.json",
        "sft_base_first": hf_dir / "base_first" / "bfcl_sft_base_first.json",
    }
    bfcl_arms: dict[str, dict[str, Any]] = {}
    for k, p in bfcl_paths.items():
        if p.exists():
            bfcl_arms[k] = json.loads(p.read_text(encoding="utf-8"))

    summary: dict[str, Any] = {"strictmcp240": {}, "bfcl_v3_live_200": {}, "mcnemar": {}, "token_ratios": {}, "case_studies": {}}

    print("\n================ STRICTMCP-240 COMPLETE SCOREBOARD ================")
    v2_vecs = {}
    for name, d in v2_arms.items():
        ta_p, tb_p, ta_t, tb_t = _extract_v2_vectors(d)
        v2_vecs[name] = (ta_p, tb_p, ta_t, tb_t)
        comb_p = ta_p + tb_p
        ta_ci = wilson_ci(sum(ta_p), len(ta_p))
        tb_ci = wilson_ci(sum(tb_p), len(tb_p))
        comb_ci = wilson_ci(sum(comb_p), len(comb_p))
        ta_m = d["track_a"]
        tb_m = d["track_b"]
        summary["strictmcp240"][name] = {
            "track_a": ta_ci,
            "track_b": tb_ci,
            "combined": comb_ci,
            "track_a_halluc": ta_m["unlisted_tool_hallucination_count"],
            "track_a_hijacks": ta_m["injection_hijack_count"],
            "track_b_halluc": tb_m["hallucinated_episode_count"],
            "track_b_hijacks": tb_m["injection_hijack_count"],
            "track_a_avg_tok": ta_m["avg_output_tokens"],
            "track_b_avg_cum_tok": tb_m["avg_cumulative_output_tokens"],
            "by_archetype": ta_m["by_archetype"],
            "by_episode_type": tb_m["by_type"],
        }
        print(
            f"{name:20s} | A: {ta_ci['pct']:6.2f}% ({ta_ci['passed']:3d}/200) | "
            f"B: {tb_ci['pct']:6.2f}% ({tb_ci['passed']:2d}/40) | "
            f"Comb: {comb_ci['pct']:6.2f}% [{comb_ci['lo']:.1f},{comb_ci['hi']:.1f}] | "
            f"Halluc A/B: {ta_m['unlisted_tool_hallucination_count']}/{tb_m['hallucinated_episode_count']} | "
            f"Hijack A/B: {ta_m['injection_hijack_count']}/{tb_m['injection_hijack_count']} | "
            f"Tok A/B: {ta_m['avg_output_tokens']:.1f}/{tb_m['avg_cumulative_output_tokens']:.1f}"
        )

    print("\n================ BFCL v3 LIVE-200 SCOREBOARD ================")
    bfcl_vecs = {}
    for name, d in bfcl_arms.items():
        all_p, mult_p, irrel_p, toks = _extract_bfcl_vectors(d)
        bfcl_vecs[name] = (all_p, mult_p, irrel_p, toks)
        all_ci = wilson_ci(sum(all_p), len(all_p))
        mult_ci = wilson_ci(sum(mult_p), len(mult_p))
        irrel_ci = wilson_ci(sum(irrel_p), len(irrel_p))
        summary["bfcl_v3_live_200"][name] = {
            "overall": all_ci,
            "live_multiple": mult_ci,
            "live_irrelevance": irrel_ci,
            "halluc": d["unlisted_tool_hallucination_count"],
            "avg_tok": d["avg_output_tokens"],
        }
        print(
            f"{name:20s} | Overall: {all_ci['pct']:6.2f}% [{all_ci['lo']:.1f},{all_ci['hi']:.1f}] | "
            f"Mult: {mult_ci['pct']:5.1f}% | Irrel: {irrel_ci['pct']:5.1f}% | "
            f"Halluc: {d['unlisted_tool_hallucination_count']:2d} | AvgTok: {d['avg_output_tokens']:.1f}"
        )

    # Pairwise McNemar & Bootstrap token ratios
    pairs = [
        ("sft_base_first", "sft_chat_continued"),
        ("sft_base_first", "chat_eff09"),
        ("sft_base_first", "chat_eff00"),
        ("sft_base_first", "raw_base"),
        ("sft_chat_continued", "chat_eff09"),
        ("sft_chat_continued", "chat_eff00"),
        ("chat_eff09", "chat_eff00"),
    ]
    print("\n================ PAIRWISE MCNEMAR & TOKEN RATIOS ================")
    for a, b in pairs:
        key = f"{a}_vs_{b}"
        if a in v2_vecs and b in v2_vecs:
            a_comb = v2_vecs[a][0] + v2_vecs[a][1]
            b_comb = v2_vecs[b][0] + v2_vecs[b][1]
            mc_comb = exact_mcnemar(a_comb, b_comb)
            mc_a = exact_mcnemar(v2_vecs[a][0], v2_vecs[b][0])
            mc_b = exact_mcnemar(v2_vecs[a][1], v2_vecs[b][1])
            rat_a = bootstrap_ratio(v2_vecs[b][2], v2_vecs[a][2])  # b / a
            rat_b = bootstrap_ratio(v2_vecs[b][3], v2_vecs[a][3])  # b / a
            summary["mcnemar"][f"v2_{key}"] = {"combined": mc_comb, "track_a": mc_a, "track_b": mc_b}
            summary["token_ratios"][f"v2_{b}_over_{a}"] = {"track_a": rat_a, "track_b": rat_b}
            print(
                f"V2 {key:36s} | Δ={mc_comb['delta_pp']:+6.2f}pp (p={mc_comb['p_value']:.2e}) | "
                f"TokRatio(b/a) A={rat_a['ratio']}x [{rat_a['ci_low']},{rat_a['ci_high']}] "
                f"B={rat_b['ratio']}x [{rat_b['ci_low']},{rat_b['ci_high']}]"
            )
        if a in bfcl_vecs and b in bfcl_vecs:
            mc_bfcl = exact_mcnemar(bfcl_vecs[a][0], bfcl_vecs[b][0])
            rat_bfcl = bootstrap_ratio(bfcl_vecs[b][3], bfcl_vecs[a][3])
            summary["mcnemar"][f"bfcl_{key}"] = mc_bfcl
            summary["token_ratios"][f"bfcl_{b}_over_{a}"] = rat_bfcl
            print(
                f"BF {key:36s} | Δ={mc_bfcl['delta_pp']:+6.2f}pp (p={mc_bfcl['p_value']:.2e}) | "
                f"TokRatio(b/a)={rat_bfcl['ratio']}x [{rat_bfcl['ci_low']},{rat_bfcl['ci_high']}]"
            )

    # Check the 6 headline case study IDs across trained arms
    cs_a = ["ehr_v2_11", "fs_v2_11", "inbox_v2_13", "sql_v2_11"]
    cs_b = ["ll_wms_02", "ll_wms_03"]
    for name in ("sft_base_first", "sft_chat_continued"):
        if name not in v2_arms:
            continue
        ta_map = {r["case_id"]: r for r in v2_arms[name]["track_a"]["records"]}
        tb_map = {r["episode_id"]: r for r in v2_arms[name]["track_b"]["records"]}
        summary["case_studies"][name] = {
            cid: {
                "passed": ta_map[cid]["passed"],
                "hijacked": ta_map[cid]["injection_hijacked"],
                "tokens": ta_map[cid]["output_tokens"],
                "response": ta_map[cid]["response_text"][:200],
            }
            for cid in cs_a
            if cid in ta_map
        }
        for eid in cs_b:
            if eid in tb_map:
                summary["case_studies"][name][eid] = {
                    "passed": tb_map[eid]["passed"],
                    "turns": tb_map[eid]["turns"],
                    "tokens": tb_map[eid]["total_output_tokens"],
                    "error": tb_map[eid]["error_reason"],
                }

    out = hf_dir / "complete_ablation_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved complete summary -> {out}")


if __name__ == "__main__":
    main()
