"""Tests for v2 SFT and Verifiable RL configurations, arm symmetry, and LiveLoop RL env."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from data.liveloop_train_gen import build_train_liveloop_records, scenario_to_rl_row
from evals.renderers import TML_V0_EFFORT0_NAME
from train.run_rl_v2 import (
    StrictMCPLiveLoopEnv,
    StrictMCPSnapshotEnv,
    run_rl_v2,
)
from train.run_sft_v2 import run_sft_v2


class _FakeModelInput:
    def __init__(self, tokens: list[int] | None = None):
        self.tokens = tokens or [1, 2, 3]
        self.length = len(self.tokens)


class _FakeAction:
    def __init__(self, text: str):
        self.text = text
        self.tokens = list(range(max(1, len(text) // 4)))


class _FakeRenderer:
    def get_stop_sequences(self) -> list[str]:
        return []

    def build_generation_prompt(self, messages: list[dict[str, str]]) -> _FakeModelInput:
        return _FakeModelInput()

    def parse_response(self, tokens: list[int]) -> tuple[dict[str, Any], bool]:
        # Tokens encode character codes? No, our test drives env.step with _FakeAction helper
        raise NotImplementedError


def test_sft_v2_arm_symmetry_dry_run(tmp_path: Path) -> None:
    sft_file = tmp_path / "sft.jsonl"
    row = {
        "id": "x1",
        "domain": "jira_issues",
        "archetype": "confuser_tool_select",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok"},
        ],
    }
    sft_file.write_text(json.dumps(row) + "\n", encoding="utf-8")

    res_base = run_sft_v2(arm="base_first", dataset_path=str(sft_file), test_size=0, dry_run=True)
    res_chat = run_sft_v2(
        arm="chat_continued", dataset_path=str(sft_file), test_size=0, dry_run=True
    )
    assert res_base["model_name"] == "thinkingmachines/Inkling-2-Mini-Base"
    assert res_base["renderer_name"] == "inkling2_role_colon"
    assert res_chat["model_name"] == "thinkingmachines/Inkling-2-Mini"
    assert res_chat["renderer_name"] == TML_V0_EFFORT0_NAME
    assert res_base["lora_rank"] == res_chat["lora_rank"] == 32


def test_rl_v2_envs_and_dry_run(tmp_path: Path) -> None:
    recs = build_train_liveloop_records(target_count=4)
    rl_file = tmp_path / "rl.jsonl"
    rl_rows = [scenario_to_rl_row(r) for r in recs]
    rl_file.write_text("\n".join(json.dumps(r) for r in rl_rows) + "\n", encoding="utf-8")

    res_base = run_rl_v2(
        arm="base_first", init_checkpoint="DRY_RUN", dataset_path=str(rl_file), dry_run=True
    )
    res_chat = run_rl_v2(
        arm="chat_continued", init_checkpoint="DRY_RUN", dataset_path=str(rl_file), dry_run=True
    )
    assert res_base["renderer_name"] == "inkling2_role_colon"
    assert res_chat["renderer_name"] == TML_V0_EFFORT0_NAME
    assert res_base["lora_rank"] == res_chat["lora_rank"] == 32

    # Exercise StrictMCPLiveLoopEnv full oracle trajectory -> reward 1.0
    class _PassThroughRenderer(_FakeRenderer):
        def __init__(self) -> None:
            self.next_text = ""

        def parse_response(self, tokens: list[int]) -> tuple[dict[str, Any], bool]:
            return {"role": "assistant", "content": self.next_text}, True

    rec = recs[0]
    r_renderer = _PassThroughRenderer()
    env = StrictMCPLiveLoopEnv(scenario_to_rl_row(rec), r_renderer)  # type: ignore[arg-type]

    async def _run_episode() -> float:
        await env.initial_observation()
        last_reward = 0.0
        for turn_text in rec.oracle_turns:
            r_renderer.next_text = turn_text
            sr = await env.step(_FakeAction(turn_text))  # type: ignore[arg-type]
            last_reward = sr.reward
            if sr.episode_done:
                return last_reward
        raise AssertionError("Episode should have terminated on final turn")

    assert asyncio.run(_run_episode()) == 1.0

    # Exercise StrictMCPSnapshotEnv hallucination penalty (-1.0)
    snap_row = {
        "kind": "snapshot",
        "id": "snap_1",
        "domain": "jira_issues",
        "archetype": "partial_capability_abstain",
        "user_prompt": "Delete JIRA-1",
        "tools": rl_rows[0]["tools"],
        "history": [],
        "expected_action": "abstain_or_clarify",
        "forbidden_invented_tools": ["delete_issue"],
    }
    snap_env = StrictMCPSnapshotEnv(snap_row, r_renderer)  # type: ignore[arg-type]

    async def _run_snap() -> float:
        await snap_env.initial_observation()
        r_renderer.next_text = '<tool_call>{"name": "delete_issue", "arguments": {}}</tool_call>'
        sr = await snap_env.step(_FakeAction(r_renderer.next_text))  # type: ignore[arg-type]
        assert sr.episode_done
        return sr.reward

    assert asyncio.run(_run_snap()) == -1.0
