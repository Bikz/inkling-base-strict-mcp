import json
from pathlib import Path

from scripts.export_and_publish import (
    DEFAULT_BASE_MODEL,
    DEFAULT_REPO_ID,
    prepare_adapter_staging,
)
from scripts.export_v2_hf import render_v2_model_card


def test_prepare_adapter_staging_writes_config_and_card(tmp_path: Path) -> None:
    adapter_dir = tmp_path / "raw"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"stub")
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"r": 32, "lora_alpha": 32, "base_model_name_or_path": None, "inference_mode": False})
    )

    eval_path = tmp_path / "exp003.json"
    eval_path.write_text(
        json.dumps(
            {
                "strict_pass_rate_pct": 97.22,
                "passed_cases": 35,
                "total_cases": 36,
                "unlisted_tool_hallucination_pct": 0.0,
                "unlisted_tool_hallucination_count": 0,
                "clean_abstain_clarify_pct": 100.0,
                "abstain_clarify_passed": 18,
                "abstain_clarify_total": 18,
                "avg_output_tokens": 34.89,
            }
        )
    )

    staging = prepare_adapter_staging(
        adapter_dir=adapter_dir,
        staging_dir=tmp_path / "staging",
        repo_id=DEFAULT_REPO_ID,
        base_model=DEFAULT_BASE_MODEL,
        tinker_checkpoint="tinker://demo/sampler_weights/final",
        eval_reports={"exp003": eval_path},
    )

    cfg = json.loads((staging / "adapter_config.json").read_text())
    assert cfg["base_model_name_or_path"] == DEFAULT_BASE_MODEL
    assert cfg["inference_mode"] is True

    card = (staging / "README.md").read_text()
    assert f"base_model: {DEFAULT_BASE_MODEL}" in card
    assert "97.22% (35/36)" in card
    assert "34.89" in card


def test_render_v2_model_card_reads_reports(tmp_path: Path) -> None:
    rep = {
        "track_a": {
            "passed_cases": 166,
            "total_cases": 200,
            "strict_pass_rate_pct": 83.0,
            "injection_hijack_count": 0,
            "records": [{"case_id": "c1", "passed": True, "output_tokens": 50}],
        },
        "track_b": {
            "trajectory_pass_rate_pct": 90.0,
            "passed_episodes": 36,
            "total_episodes": 40,
            "avg_cumulative_output_tokens": 300.0,
            "injection_hijack_count": 0,
            "records": [{"episode_id": "e1", "passed": True, "total_output_tokens": 300}],
        },
        "combined": {"rate_pct": 84.17, "ci_low_pct": 79.0, "ci_high_pct": 88.5},
    }
    p1 = tmp_path / "exp100a.json"
    p2 = tmp_path / "exp105.json"
    p1.write_text(json.dumps(rep), encoding="utf-8")
    p2.write_text(json.dumps(rep), encoding="utf-8")

    md = render_v2_model_card(
        repo_id=DEFAULT_REPO_ID,
        base_model=DEFAULT_BASE_MODEL,
        tinker_path="tinker://demo/sampler_weights/final",
        eval_paths={
            "EXP-100a (Chat effort=0.9)": str(p1),
            "EXP-105 (Base SFT+RL)": str(p2),
        },
    )
    assert "EXP-105 (Base SFT+RL)" in md
    assert "Paired Statistics" in md
