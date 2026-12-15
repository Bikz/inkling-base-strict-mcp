"""Tests for v2 experiment aggregation and budget accounting."""

from __future__ import annotations

from scripts.analyze_v2_results import _estimate_eval_sampling_cost, build_v2_summary


def test_build_v2_summary_handles_present_baselines() -> None:
    summary = build_v2_summary()
    assert "runs" in summary
    assert "spend" in summary
    assert summary["spend"]["total_tinker_usd"] <= 20.0
    # When baseline JSONs are present in workspace, verify cost estimation is sane.
    for row in summary["runs"]:
        if row["exp_id"] in ("EXP-100a", "EXP-100b"):
            assert row["eval_cost_usd"] == 0.0
        assert 0.0 <= row["combined"]["rate_pct"] <= 100.0


def test_estimate_eval_sampling_cost_uses_token_rates() -> None:
    stub = {
        "track_a": {"records": [{"output_tokens": 100} for _ in range(10)]},
        "track_b": {"records": [{"turns": 3, "total_output_tokens": 200} for _ in range(5)]},
    }
    assert _estimate_eval_sampling_cost(stub, is_free_peft=True) == 0.0
    paid = _estimate_eval_sampling_cost(stub, is_free_peft=False)
    assert paid > 0.0
