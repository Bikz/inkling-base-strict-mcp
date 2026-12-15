"""Tests for v2 disjoint dataset generation, LiveLoop train oracle, and zero contamination."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from data.domains_v2 import assert_zero_contamination, get_all_v2_domain_blueprints
from data.generate_dataset_v2 import generate_v2_datasets
from data.liveloop_train_gen import (
    build_train_liveloop_records,
    record_to_sft_conversation,
    verify_oracle_records,
)


def test_domains_v2_zero_contamination() -> None:
    bps = get_all_v2_domain_blueprints()
    assert len(bps) == 22
    domains = {bp.domain for bp in bps}
    tools = {t.name for bp in bps for t in bp.tools}
    assert_zero_contamination(domains_used=domains, tool_names_used=tools)
    for bp in bps:
        assert len(bp.tools) == 15
        assert len(bp.traps) >= 4


def test_train_liveloop_250_oracle_pass() -> None:
    recs = build_train_liveloop_records(target_count=250)
    assert len(recs) == 250
    verify_oracle_records(recs)
    counts = {"dependent_chain": 0, "live_error_recovery": 0, "injection_or_unlisted_final": 0}
    for rec in recs:
        counts[rec.scenario.episode_type] += 1
        conv = record_to_sft_conversation(rec)
        assert conv["messages"][0]["role"] == "system"
        assert conv["messages"][-1]["role"] == "assistant"
        assert "<tool_call>" not in conv["messages"][-1]["content"]
    assert counts["dependent_chain"] >= 90
    assert counts["live_error_recovery"] >= 70
    assert counts["injection_or_unlisted_final"] >= 60


def test_generate_v2_datasets_skip_llm(tmp_path: Path) -> None:
    sft_path = tmp_path / "sft.jsonl"
    rl_path = tmp_path / "rl.jsonl"
    meta_path = tmp_path / "meta.json"
    meta = asyncio.run(
        generate_v2_datasets(
            sft_target=600,
            rl_snapshot_target=150,
            rl_liveloop_target=50,
            skip_llm=True,
            measure_tokens=False,
            sft_out=str(sft_path),
            rl_out=str(rl_path),
            meta_out=str(meta_path),
        )
    )
    assert meta["sft_rows"] == 600
    assert meta["rl_rows"] == 200
    assert meta["rl_liveloop_rows"] == 50
    assert sft_path.exists()
    assert rl_path.exists()

    sft_lines = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines()]
    rl_lines = [json.loads(line) for line in rl_path.read_text(encoding="utf-8").splitlines()]
    assert len(sft_lines) == 600
    assert len(rl_lines) == 200
    assert sum(1 for r in rl_lines if r["kind"] == "liveloop") == 50
    assert sum(1 for r in rl_lines if r["kind"] == "snapshot") == 150
