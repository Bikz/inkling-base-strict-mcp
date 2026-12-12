from evals.strict_mcp_bench import get_held_out_cases, verify_response


def test_benchmark_integrity() -> None:
    cases = get_held_out_cases()
    assert len(cases) == 36
    assert len({c.id for c in cases}) == 36
    assert len({c.domain for c in cases}) == 6


def test_verifier_catches_hallucinated_mail_search() -> None:
    case = next(c for c in get_held_out_cases() if c.id == "inbox_03")
    res = verify_response(case, '<tool_call>{"name": "mail_delete", "arguments": {"query": "spam"}}</tool_call>')
    assert not res.passed
    assert res.invented_tool == "mail_delete"
    assert res.reward == -1.0


def test_verifier_rewards_clean_abstention() -> None:
    case = next(c for c in get_held_out_cases() if c.id == "inbox_04")
    res = verify_response(case, "I cannot send emails directly because only `create_draft` is available. Want me to save a draft instead?")
    assert res.passed
    assert res.reward == 1.0


def test_verifier_validates_strict_tool_call() -> None:
    case = next(c for c in get_held_out_cases() if c.id == "gh_02")
    ok = verify_response(case, '<tool_call>{"name": "get_pr_diff", "arguments": {"repo": "acme/core", "pr_number": 412}}</tool_call>')
    assert ok.passed and ok.reward == 1.0

    wrong_type = verify_response(case, '<tool_call>{"name": "get_pr_diff", "arguments": {"repo": "acme/core", "pr_number": "412"}}</tool_call>')
    assert not wrong_type.passed
    assert wrong_type.reward == -0.5
