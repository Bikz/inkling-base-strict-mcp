"""Statistical significance and efficiency metrics for StrictMCP-240."""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

WILSON_Z_95 = 1.959963984540054


@dataclass(frozen=True)
class WilsonCI:
    passed: int
    total: int
    rate_pct: float
    ci_low_pct: float
    ci_high_pct: float

    def format_str(self) -> str:
        return (
            f"{self.rate_pct:.2f}% ({self.passed}/{self.total}) "
            f"[{self.ci_low_pct:.2f}%, {self.ci_high_pct:.2f}%]"
        )


@dataclass(frozen=True)
class McNemarResult:
    n_total: int
    both_pass: int
    both_fail: int
    a_only_pass: int
    b_only_pass: int
    exact_two_sided_p: float


@dataclass(frozen=True)
class TokenRatioCI:
    baseline_avg_tokens: float
    target_avg_tokens: float
    ratio: float
    ci_low: float
    ci_high: float

    def format_str(self) -> str:
        return f"{self.ratio:.2f}x [{self.ci_low:.2f}x, {self.ci_high:.2f}x]"


def wilson_ci(passed: int, total: int, z: float = WILSON_Z_95) -> WilsonCI:
    """Compute exact Wilson score confidence interval (default 95%)."""
    if total <= 0:
        return WilsonCI(passed=0, total=0, rate_pct=0.0, ci_low_pct=0.0, ci_high_pct=0.0)
    p = passed / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    low = max(0.0, (center - half) * 100.0)
    high = min(100.0, (center + half) * 100.0)
    return WilsonCI(
        passed=passed,
        total=total,
        rate_pct=round(p * 100.0, 2),
        ci_low_pct=round(low, 2),
        ci_high_pct=round(high, 2),
    )


def exact_mcnemar_pvalue(outcomes_a: list[bool], outcomes_b: list[bool]) -> McNemarResult:
    """Compute exact two-sided McNemar's test p-value using binomial tail sum."""
    if len(outcomes_a) != len(outcomes_b):
        raise ValueError(
            f"Paired outcome lengths differ: {len(outcomes_a)} vs {len(outcomes_b)}"
        )
    both_pass = sum(1 for a, b in zip(outcomes_a, outcomes_b, strict=True) if a and b)
    both_fail = sum(1 for a, b in zip(outcomes_a, outcomes_b, strict=True) if not a and not b)
    a_only = sum(1 for a, b in zip(outcomes_a, outcomes_b, strict=True) if a and not b)
    b_only = sum(1 for a, b in zip(outcomes_a, outcomes_b, strict=True) if not a and b)

    m = a_only + b_only
    if m == 0:
        p_val = 1.0
    else:
        k = min(a_only, b_only)
        # Exact integer arithmetic for sum_{i=0..k} C(m, i) / 2^m
        tail_sum = sum(math.comb(m, i) for i in range(k + 1))
        p_val = min(1.0, (2 * tail_sum) / (1 << m))

    return McNemarResult(
        n_total=len(outcomes_a),
        both_pass=both_pass,
        both_fail=both_fail,
        a_only_pass=a_only,
        b_only_pass=b_only,
        exact_two_sided_p=p_val,
    )


def bootstrap_token_ratio_ci(
    baseline_tokens: list[float],
    target_tokens: list[float],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> TokenRatioCI:
    """Compute paired percentile bootstrap 95% CI on sum(baseline) / sum(target)."""
    if len(baseline_tokens) != len(target_tokens) or not baseline_tokens:
        raise ValueError("Paired token lists must be non-empty and equal length")

    n = len(baseline_tokens)
    base_sum = sum(baseline_tokens)
    targ_sum = sum(target_tokens)
    if targ_sum <= 0:
        raise ValueError("Target token sum must be positive")

    point_ratio = base_sum / targ_sum
    rng = random.Random(seed)
    ratios: list[float] = []
    for _ in range(n_boot):
        b_tot = 0.0
        t_tot = 0.0
        for _j in range(n):
            idx = rng.randrange(n)
            b_tot += baseline_tokens[idx]
            t_tot += target_tokens[idx]
        if t_tot > 0:
            ratios.append(b_tot / t_tot)
    ratios.sort()
    low_idx = max(0, int(0.025 * len(ratios)))
    high_idx = min(len(ratios) - 1, int(0.975 * len(ratios)))
    return TokenRatioCI(
        baseline_avg_tokens=round(base_sum / n, 2),
        target_avg_tokens=round(targ_sum / n, 2),
        ratio=round(point_ratio, 2),
        ci_low=round(ratios[low_idx], 2),
        ci_high=round(ratios[high_idx], 2),
    )


def extract_paired_outcomes_and_tokens(
    report: dict[str, Any],
) -> tuple[list[tuple[str, bool, float]], list[tuple[str, bool, float]]]:
    """Extract aligned Track A and Track B (id, passed, tokens) sequences."""
    track_a = [
        (r["case_id"], bool(r["passed"]), float(r["output_tokens"]))
        for r in report.get("track_a", {}).get("records", [])
    ]
    track_b = [
        (r["episode_id"], bool(r["passed"]), float(r["total_output_tokens"]))
        for r in report.get("track_b", {}).get("records", [])
    ]
    return track_a, track_b


def compare_reports(
    target_report: dict[str, Any],
    baseline_report: dict[str, Any],
) -> dict[str, Any]:
    """Compare target vs baseline StrictMCP-240 report with Wilson CIs, McNemar, and token ratio CIs."""
    t_a, t_b = extract_paired_outcomes_and_tokens(target_report)
    b_a, b_b = extract_paired_outcomes_and_tokens(baseline_report)

    b_a_map = {cid: (p, tok) for cid, p, tok in b_a}
    b_b_map = {eid: (p, tok) for eid, p, tok in b_b}

    out_a_t = [p for _, p, _ in t_a]
    out_a_b = [b_a_map[cid][0] for cid, _, _ in t_a]
    tok_a_t = [tok for _, _, tok in t_a]
    tok_a_b = [b_a_map[cid][1] for cid, _, _ in t_a]

    out_b_t = [p for _, p, _ in t_b]
    out_b_b = [b_b_map[eid][0] for eid, _, _ in t_b]
    tok_b_t = [tok for _, _, tok in t_b]
    tok_b_b = [b_b_map[eid][1] for eid, _, _ in t_b]

    comb_t = out_a_t + out_b_t
    comb_b = out_a_b + out_b_b

    return {
        "target_wilson": {
            "track_a": asdict(wilson_ci(sum(out_a_t), len(out_a_t))),
            "track_b": asdict(wilson_ci(sum(out_b_t), len(out_b_t))),
            "combined": asdict(wilson_ci(sum(comb_t), len(comb_t))),
        },
        "baseline_wilson": {
            "track_a": asdict(wilson_ci(sum(out_a_b), len(out_a_b))),
            "track_b": asdict(wilson_ci(sum(out_b_b), len(out_b_b))),
            "combined": asdict(wilson_ci(sum(comb_b), len(comb_b))),
        },
        "mcnemar": {
            "track_a": asdict(exact_mcnemar_pvalue(out_a_t, out_a_b)),
            "track_b": asdict(exact_mcnemar_pvalue(out_b_t, out_b_b)),
            "combined": asdict(exact_mcnemar_pvalue(comb_t, comb_b)),
        },
        "token_ratio_ci": {
            "track_a": asdict(bootstrap_token_ratio_ci(tok_a_b, tok_a_t)),
            "track_b": asdict(bootstrap_token_ratio_ci(tok_b_b, tok_b_t)),
        },
    }


def load_report(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())
