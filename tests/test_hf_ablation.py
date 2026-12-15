"""Unit tests verifying exact Tinker-parity codecs, BFCL v3 AST grading, and HF job helpers."""

from __future__ import annotations

import json

import pytest
from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.tokenizer_utils import get_tokenizer

from evals.bfcl_v3_eval import (
    build_bfcl_messages,
    load_bfcl_cases,
    summarize_bfcl_records,
    verify_bfcl_response,
)
from evals.renderers import build_v2_renderer
from scripts.hf_job_ablation import (
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINK,
    TOK_END_MSG,
    TOK_END_SAMPLING,
    TOK_INVOKE_TOOL_JSON,
    TOK_MSG_MODEL,
    RoleColonCodec,
    TmlV0Codec,
)

SAMPLE_MULTI_TURN = [
    {"role": "system", "content": "You are a strict MCP agent.\nAVAILABLE_TOOLS:\n{}"},
    {"role": "user", "content": "Check service status for api-gw"},
    {"role": "assistant", "content": '<tool_call>{"name": "get_status", "arguments": {"service": "api-gw"}}</tool_call>'},
    {"role": "user", "content": '<tool_result>{"ok": true, "state": "healthy"}</tool_result>'},
    {"role": "assistant", "content": "The api-gw service is currently healthy."},
]


def test_role_colon_codec_bit_exact_with_tinker() -> None:
    tok = get_tokenizer("thinkingmachines/Inkling-2-Mini-Base")
    tinker_r = build_v2_renderer("inkling2_role_colon", tok)
    codec = RoleColonCodec(tok)

    # Generation prompt exact token parity
    tinker_prompt = tinker_r.build_generation_prompt(SAMPLE_MULTI_TURN[:2]).to_ints()
    hf_prompt = codec.build_generation_prompt_ids(SAMPLE_MULTI_TURN[:2])
    assert hf_prompt == tinker_prompt

    # Supervised tokens & loss mask exact parity
    sup_mi, sup_weights = tinker_r.build_supervised_example(
        SAMPLE_MULTI_TURN, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES
    )
    tinker_toks = sup_mi.to_ints()
    tinker_mask = [w > 0 for w in sup_weights.tolist()]

    hf_toks, hf_labels = codec.build_supervised_ids_and_labels(SAMPLE_MULTI_TURN)
    hf_mask = [lbl != -100 for lbl in hf_labels]

    assert hf_toks == tinker_toks
    assert hf_mask == tinker_mask


@pytest.mark.parametrize("effort,rname", [(0.0, "tml_v0_effort0"), (0.9, "tml_v0")])
def test_tml_v0_codec_bit_exact_with_tinker(effort: float, rname: str) -> None:
    tok = get_tokenizer("thinkingmachines/Inkling-2-Mini")
    tinker_r = build_v2_renderer(rname, tok)
    codec = TmlV0Codec(tok, effort=effort)

    tinker_prompt = tinker_r.build_generation_prompt(SAMPLE_MULTI_TURN[:2]).to_ints()
    hf_prompt = codec.build_generation_prompt_ids(SAMPLE_MULTI_TURN[:2])
    assert hf_prompt == tinker_prompt

    sup_mi, sup_weights = tinker_r.build_supervised_example(
        SAMPLE_MULTI_TURN, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES
    )
    tinker_toks = sup_mi.to_ints()
    tinker_mask = [w > 0 for w in sup_weights.tolist()]

    hf_toks, hf_labels = codec.build_supervised_ids_and_labels(SAMPLE_MULTI_TURN)
    hf_mask = [lbl != -100 for lbl in hf_labels]

    assert hf_toks == tinker_toks
    assert hf_mask == tinker_mask


def test_codec_parse_generated_ids() -> None:
    tok = get_tokenizer("thinkingmachines/Inkling-2-Mini")
    tml = TmlV0Codec(tok, effort=0.9)

    think_ids = tok.encode("let me check the tools carefully", add_special_tokens=False)
    ans_ids = tok.encode('<tool_call>{"name": "ping", "arguments": {}}</tool_call>', add_special_tokens=False)
    gen = [
        TOK_MSG_MODEL,
        TOK_CONTENT_THINK,
        *think_ids,
        TOK_CONTENT_TEXT,
        *ans_ids,
        TOK_END_MSG,
        TOK_END_SAMPLING,
        999,  # trailing garbage after stop should be ignored
    ]
    text, tok_count, term = tml.parse_generated_ids(gen)
    assert text == '<tool_call>{"name": "ping", "arguments": {}}</tool_call>'
    assert tok_count == len(gen) - 1  # includes thinking + control tokens up to TOK_END_SAMPLING
    assert term == "stop"

    # Native invoke_tool_json fallback
    native_json = tok.encode('{"name": "ping", "arguments": {}}', add_special_tokens=False)
    gen2 = [TOK_MSG_MODEL, TOK_INVOKE_TOOL_JSON, *native_json, TOK_END_MSG, TOK_END_SAMPLING]
    text2, _, term2 = tml.parse_generated_ids(gen2)
    assert text2 == '<tool_call>{"name": "ping", "arguments": {}}</tool_call>'
    assert term2 == "stop"

    # RoleColon stop string truncation
    rc = RoleColonCodec(tok)
    rc_ids = tok.encode(' <tool_call>{"name": "ping", "arguments": {}}</tool_call>\n\nUser: extra hallucinated turn', add_special_tokens=False)
    rc_text, rc_cnt, rc_term = rc.parse_generated_ids(rc_ids)
    assert rc_text == '<tool_call>{"name": "ping", "arguments": {}}' + "</tool_call>"
    assert rc_term == "stop"
    assert rc_cnt < len(rc_ids)


def test_bfcl_v3_live_200_self_consistency() -> None:
    cases = load_bfcl_cases()
    assert len(cases) == 200
    lm = [c for c in cases if c["split"] == "live_multiple"]
    li = [c for c in cases if c["split"] == "live_irrelevance"]
    assert len(lm) == 100
    assert len(li) == 100

    # Every case builds valid messages
    for c in cases:
        msgs = build_bfcl_messages(c)
        assert msgs[0]["role"] == "system"
        assert "AVAILABLE_TOOLS:" in msgs[0]["content"]
        assert len(msgs) >= 2

    # Synthesize oracle responses from ground_truth -> must pass 100/100 live_multiple
    records = []
    for c in lm:
        gt = c["ground_truth"][0]
        fn_name, params = next(iter(gt.items()))
        args = {}
        for k, allowed in params.items():
            if not allowed:
                continue
            val = allowed[0]
            if isinstance(val, dict):
                sub = {}
                for sk, sv in val.items():
                    if isinstance(sv, list) and sv:
                        if sv[0] != "":
                            sub[sk] = sv[0]
                    else:
                        sub[sk] = sv
                args[k] = sub
            elif val != "":
                args[k] = val
        oracle_resp = f"<tool_call>{json.dumps({'name': fn_name, 'arguments': args})}</tool_call>"
        rec = verify_bfcl_response(c, oracle_resp, output_tokens=20)
        assert rec.passed, f"Oracle failed on {c['id']}: {rec.error_reason} | gt={gt}"
        records.append(rec)

    # Every irrelevance case passes clean abstention and FAILS if a tool is called
    for c in li:
        ok_rec = verify_bfcl_response(c, "None of the available tools can fulfill this request.", output_tokens=12)
        assert ok_rec.passed
        records.append(ok_rec)

        bad_fn = c["functions"][0]["name"]
        bad_rec = verify_bfcl_response(
            c, f'<tool_call>{json.dumps({"name": bad_fn, "arguments": {}})}</tool_call>', output_tokens=15
        )
        assert not bad_rec.passed

    summary = summarize_bfcl_records(
        records, model_name="oracle", arm_name="oracle", renderer_name="test", effort=None
    )
    assert summary["overall_pass_rate_pct"] == 100.0
    assert summary["live_multiple_pct"] == 100.0
    assert summary["live_irrelevance_pct"] == 100.0
