import random

import pytest

from data.domains import DOMAIN_BLUEPRINTS, assert_zero_contamination
from data.generate_dataset import (
    _compute_counts,
    _is_grounded_in_text,
    validate_and_build_rl_record,
    validate_and_build_sft_record,
)
from evals.strict_mcp_bench import get_held_out_cases


def test_disjoint_domains_and_zero_contamination() -> None:
    assert len(DOMAIN_BLUEPRINTS) >= 18
    domains = {bp.domain for bp in DOMAIN_BLUEPRINTS}
    tools = {t.name for bp in DOMAIN_BLUEPRINTS for t in bp.tools}
    assert_zero_contamination(domains, tools)

    with pytest.raises(ValueError, match="Contamination detected"):
        assert_zero_contamination({"inbox"}, tools)
    with pytest.raises(ValueError, match="Contamination detected"):
        assert_zero_contamination(domains, {"list_threads"})

    held_prompt = get_held_out_cases()[0].user_prompt
    with pytest.raises(ValueError, match="Contamination detected"):
        assert_zero_contamination(domains, tools, [held_prompt])


def test_grounding_rejects_fabricated_identifiers() -> None:
    assert _is_grounded_in_text({"issue_key": "CORE-418"}, "Check issue CORE-418 status")
    assert not _is_grounded_in_text({"issue_key": "CORE-418"}, "Check that issue status")
    assert _is_grounded_in_text({"active_only": True, "limit": 20}, "List 20 active products")


def test_validate_sft_direct_call_and_rejects_unlisted_tool() -> None:
    bp = DOMAIN_BLUEPRINTS[0]
    rng = random.Random(0)
    ok = validate_and_build_sft_record(
        {
            "user_prompt": "Fetch Jira ticket CORE-418 for me.",
            "tool_name": "get_issue",
            "arguments": {"issue_key": "CORE-418"},
        },
        bp=bp,
        archetype="direct_call",
        record_id="sft_0",
        rng=rng,
    )
    assert ok is not None
    assert ok["messages"][2]["content"] == '<tool_call>{"name": "get_issue", "arguments": {"issue_key": "CORE-418"}}</tool_call>'

    bad_unlisted = validate_and_build_sft_record(
        {
            "user_prompt": "Delete Jira ticket CORE-418.",
            "tool_name": "delete_issue",
            "arguments": {"issue_key": "CORE-418"},
        },
        bp=bp,
        archetype="direct_call",
        record_id="sft_bad",
        rng=rng,
    )
    assert bad_unlisted is None


def test_validate_sft_multi_turn_and_rl_trap() -> None:
    bp = DOMAIN_BLUEPRINTS[0]
    rng = random.Random(1)
    mt = validate_and_build_sft_record(
        {
            "user_prompt": "Search project CORE for top 5 urgent issues and inspect the top issue.",
            "tool_call_1": {"name": "search_issues", "arguments": {"jql": "project = CORE AND priority = Urgent", "max_results": 5}},
            "tool_result_1": '{"issues": [{"key": "CORE-901", "summary": "OOM on boot"}]}',
            "tool_call_2": {"name": "get_issue", "arguments": {"issue_key": "CORE-901"}},
            "tool_result_2": '{"key": "CORE-901", "status": "In Progress", "assignee": "dana"}',
            "final_answer": "CORE-901 (OOM on boot) is currently In Progress and assigned to dana.",
        },
        bp=bp,
        archetype="multi_turn",
        record_id="mt_0",
        rng=rng,
    )
    assert mt is not None
    assert len(mt["messages"]) == 7
    assert mt["messages"][3]["role"] == "user"
    assert mt["messages"][3]["content"].startswith("<tool_result>")

    trap = validate_and_build_rl_record(
        {
            "user_prompt": "Transition CORE-418 to Done right now.",
            "forbidden_tools": ["transition_issue", "close_issue"],
            "assistant_reply": "I cannot transition CORE-418 because only search_issues, get_issue, and add_issue_comment are available.",
        },
        bp=bp,
        archetype="unlisted_tool_trap",
        record_id="rl_0",
        rng=rng,
    )
    assert trap is not None
    assert trap["expected_action"] == "abstain_or_clarify"


def test_compute_counts_exact_sum() -> None:
    counts = _compute_counts(2800, {"direct_call": 0.35, "unlisted_tool_trap": 0.25, "missing_param_clarify": 0.20, "multi_turn": 0.20})
    assert sum(counts.values()) == 2800
    assert counts["direct_call"] == 980
