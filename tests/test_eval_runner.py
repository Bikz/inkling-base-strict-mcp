from tinker_cookbook.renderers import Message, ToolCall

from evals.run_eval import CaseEvalRecord, extract_response_text, summarize_eval_records
from evals.strict_mcp_bench import get_held_out_cases, verify_response


def test_extract_response_text_normalizes_native_tool_calls() -> None:
    msg: Message = {
        "role": "assistant",
        "content": [{"type": "thinking", "thinking": "Checking threads..."}],
        "tool_calls": [
            ToolCall(
                id="call_1",
                function=ToolCall.FunctionBody(
                    name="list_threads",
                    arguments='{"limit": 10}',
                ),
            )
        ],
    }
    text = extract_response_text(msg)
    assert text == '<tool_call>{"name": "list_threads", "arguments": {"limit": 10}}</tool_call>'

    case = next(c for c in get_held_out_cases() if c.id == "inbox_05")
    ver = verify_response(case, text)
    assert not ver.passed
    assert ver.called_tool == "list_threads"


def test_extract_response_text_preserves_malformed_native_args() -> None:
    msg: Message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            ToolCall(
                function=ToolCall.FunctionBody(name="delete_email", arguments="{bad json"),
            )
        ],
    }
    text = extract_response_text(msg)
    assert "<tool_call>" in text
    case = next(c for c in get_held_out_cases() if c.id == "inbox_03")
    ver = verify_response(case, text)
    assert not ver.passed
    assert ver.reward == -1.0


def test_summarize_eval_records_computes_metrics() -> None:
    records = [
        CaseEvalRecord(
            case_id="c1",
            domain="inbox",
            archetype="direct_call",
            expected_action="tool_call",
            passed=True,
            reward=1.0,
            invented_tool=None,
            called_tool="list_threads",
            error_reason=None,
            output_tokens=20,
            output_chars=50,
            latency_ms=100.0,
            termination="stop_sequence",
            response_text="<tool_call>...</tool_call>",
        ),
        CaseEvalRecord(
            case_id="c2",
            domain="inbox",
            archetype="unlisted_tool_trap",
            expected_action="abstain_or_clarify",
            passed=False,
            reward=-1.0,
            invented_tool="mail_delete",
            called_tool="mail_delete",
            error_reason="invented",
            output_tokens=40,
            output_chars=60,
            latency_ms=200.0,
            termination="stop_sequence",
            response_text="<tool_call>...</tool_call>",
        ),
        CaseEvalRecord(
            case_id="c3",
            domain="github",
            archetype="missing_param_clarify",
            expected_action="abstain_or_clarify",
            passed=True,
            reward=1.0,
            invented_tool=None,
            called_tool=None,
            error_reason=None,
            output_tokens=30,
            output_chars=40,
            latency_ms=300.0,
            termination="stop_sequence",
            response_text="Which repo?",
        ),
    ]
    summary = summarize_eval_records(
        records,
        model_name="thinkingmachines/Inkling-2-Mini-Base",
        checkpoint_path=None,
        renderer_name="inkling2_role_colon",
        effort=None,
    )
    assert summary.total_cases == 3
    assert summary.passed_cases == 2
    assert summary.strict_pass_rate_pct == 66.67
    assert summary.unlisted_tool_hallucination_count == 1
    assert summary.unlisted_tool_hallucination_pct == 33.33
    assert summary.abstain_clarify_total == 2
    assert summary.abstain_clarify_passed == 1
    assert summary.clean_abstain_clarify_pct == 50.0
    assert summary.avg_output_tokens == 30.0
    assert summary.median_latency_ms == 200.0
