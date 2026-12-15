"""Standalone 1x H200 Hugging Face Jobs runner for matched Base-First vs. Chat-Continued SFT + Eval.

Runs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (torch 2.11, transformers 5.24+, peft):
1. Pre-training zero-shot eval on external BFCL v3 Live-200 (Raw Base on base_first job;
   Official Chat effort=0.0 and effort=0.9 on chat_continued job).
2. Matched 1-epoch LoRA SFT (r=32, alpha=64, lr=2e-4 cosine, bs=64, seed=20261211,
   3,472 train / 128 val split from data/train_sft_v2.jsonl) with exact Tinker-parity
   renderers and assistant-only token-averaged NLL.
3. Post-training greedy eval on:
   - StrictMCP-240 Track A (200 unseen hard cases across 10 domains)
   - StrictMCP-240 Track B LiveLoop (40 closed-loop multi-turn episodes, batched per turn)
   - External BFCL v3 Live-200 (100 live_multiple + 100 live_irrelevance)
4. Uploads JSON summaries, per-step NLL curve, and standard PEFT LoRA adapter to a private HF repo.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

# Ensure repo root is on sys.path when invoked as `python scripts/hf_job_ablation.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.bfcl_v3_eval import (
    BFCLRecord,
    build_bfcl_messages,
    load_bfcl_cases,
    summarize_bfcl_records,
    verify_bfcl_response,
)
from evals.liveloop_bench import (
    LiveLoopEpisodeResult,
    LiveMockMCPServer,
    summarize_liveloop_records,
)
from evals.liveloop_scenarios import get_liveloop_scenarios
from evals.strict_mcp_v2 import (
    build_case_messages_v2,
    build_system_prompt_v2,
    get_strict_mcp_v2_cases,
    verify_response_v2,
)

ArmName = Literal["base_first", "chat_continued"]

# Exact Inkling-2 special control token IDs (verified against tokenizer_config.json & tml_v0)
TOK_EOT = 199999  # <|endoftext|>
TOK_MSG_USER = 200000  # <|message_user|>
TOK_MSG_MODEL = 200001  # <|message_model|>
TOK_MSG_SYSTEM = 200002  # <|message_system|>
TOK_CONTENT_TEXT = 200004  # <|content_text|>
TOK_END_SAMPLING = 200006  # <|content_model_end_sampling|>
TOK_CONTENT_THINK = 200008  # <|content_thinking|>
TOK_END_MSG = 200010  # <|end_message|>
TOK_INVOKE_TOOL_JSON = 200049  # <|content_invoke_tool_json|>

LORA_TARGET_REGEX = (
    r".*language_model\.layers\.\d+\.self_attn\."
    r"(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
)

ARM_MODELS: dict[ArmName, str] = {
    "base_first": "thinkingmachines/Inkling-2-Mini-Base",
    "chat_continued": "thinkingmachines/Inkling-2-Mini",
}


# ---------------------------------------------------------------------------
# Exact Tinker-parity Codecs (unit-tested bit-for-bit against tinker_cookbook)
# ---------------------------------------------------------------------------


class RoleColonCodec:
    """Bit-for-bit parity with `tinker_cookbook` `inkling2_role_colon` + ALL_ASSISTANT_MESSAGES."""

    renderer_name = "inkling2_role_colon"

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.stop_string = "\n\nUser:"
        self.eos_token_ids = [TOK_EOT]

    def _enc(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def build_generation_prompt_ids(self, messages: list[dict[str, str]]) -> list[int]:
        parts: list[str] = []
        for msg in messages:
            parts.append(f"{msg['role'].capitalize()}: {msg['content']}\n\n")
        parts.append("Assistant:")
        return self._enc("".join(parts))

    def build_supervised_ids_and_labels(
        self, messages: list[dict[str, str]], max_length: int = 4096
    ) -> tuple[list[int], list[int]]:
        input_ids: list[int] = []
        labels: list[int] = []
        n = len(messages)
        for idx, msg in enumerate(messages):
            role = msg["role"]
            content = msg["content"]
            header = f"{role.capitalize()}:"
            body = f" {content}\n\n"
            header_ids = self._enc(header)
            body_ids = self._enc(body)

            if role == "assistant":
                # Header (`Assistant:`) is masked; body (` {content}\n\n`) is trained.
                input_ids.extend(header_ids)
                labels.extend([-100] * len(header_ids))
                input_ids.extend(body_ids)
                labels.extend(body_ids)
                # If this is the final message, append trained `User:` stop overlap;
                # if followed by a user message, that user message's `User:` header is trained below!
                if idx == n - 1:
                    stop_ids = self._enc("User:")
                    input_ids.extend(stop_ids)
                    labels.extend(stop_ids)
            else:
                # If immediately preceded by an assistant message and this is `User:`,
                # train on `User:` header so the model learns the `\n\nUser:` stop sequence on every turn!
                prev_is_assistant = idx > 0 and messages[idx - 1]["role"] == "assistant"
                if prev_is_assistant and role == "user":
                    input_ids.extend(header_ids)
                    labels.extend(header_ids)
                else:
                    input_ids.extend(header_ids)
                    labels.extend([-100] * len(header_ids))
                input_ids.extend(body_ids)
                labels.extend([-100] * len(body_ids))

        if len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            labels = labels[:max_length]
        return input_ids, labels

    def parse_generated_ids(self, gen_ids: list[int]) -> tuple[str, int, str]:
        """Truncate at first `\\n\\nUser:` or EOT and return (clean_text, token_count, termination)."""
        trimmed: list[int] = []
        hit_eot = False
        for tid in gen_ids:
            if tid == TOK_EOT:
                hit_eot = True
                break
            trimmed.append(tid)

        decoded = self.tokenizer.decode(trimmed, skip_special_tokens=False)
        stop_pos = decoded.find(self.stop_string)
        if stop_pos != -1:
            clean = decoded[:stop_pos].strip()
            # Count exact tokens up to and including the stop string (parity with Tinker seq.tokens)
            with_stop = decoded[: stop_pos + len(self.stop_string)]
            tok_count = len(self._enc(with_stop))
            return clean, min(tok_count, len(trimmed)), "stop"

        return decoded.strip(), len(trimmed), ("stop" if hit_eot else "length")


class TmlV0Codec:
    """Bit-for-bit parity with `tinker_cookbook` `tml_v0` / `tml_v0_effort0`."""

    def __init__(self, tokenizer: Any, effort: float = 0.0) -> None:
        self.tokenizer = tokenizer
        self.effort = effort
        self.renderer_name = "tml_v0_effort0" if effort == 0.0 else "tml_v0"
        self.stop_string: str | None = None
        self.eos_token_ids = [TOK_END_SAMPLING, TOK_EOT]

    def _enc(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def _effort_str(self) -> str:
        # Exact match to Inkling2 renderer: `0` for 0.0, `0.9` for 0.9
        return "0" if self.effort == 0.0 else f"{self.effort:g}"

    def _encode_message(self, role: str, content: str) -> list[int]:
        body = self._enc(content)
        if role == "system":
            return [TOK_MSG_SYSTEM, TOK_CONTENT_TEXT, *body, TOK_END_MSG]
        if role == "user":
            return [TOK_MSG_USER, TOK_CONTENT_TEXT, *body, TOK_END_MSG]
        if role == "assistant":
            return [TOK_MSG_MODEL, TOK_CONTENT_TEXT, *body, TOK_END_MSG, TOK_END_SAMPLING]
        raise ValueError(f"Unsupported role: {role}")

    def _with_effort_system_msg(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        effort_msg = {"role": "system", "content": f"Thinking effort level: {self._effort_str()}"}
        if messages and messages[0]["role"] == "system":
            return [messages[0], effort_msg, *messages[1:]]
        return [effort_msg, *messages]

    def build_generation_prompt_ids(self, messages: list[dict[str, str]]) -> list[int]:
        out: list[int] = []
        for msg in self._with_effort_system_msg(messages):
            out.extend(self._encode_message(msg["role"], msg["content"]))
        return out

    def build_supervised_ids_and_labels(
        self, messages: list[dict[str, str]], max_length: int = 4096
    ) -> tuple[list[int], list[int]]:
        input_ids: list[int] = []
        labels: list[int] = []
        for msg in self._with_effort_system_msg(messages):
            toks = self._encode_message(msg["role"], msg["content"])
            input_ids.extend(toks)
            if msg["role"] == "assistant":
                labels.extend(toks)
            else:
                labels.extend([-100] * len(toks))
        if len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            labels = labels[:max_length]
        return input_ids, labels

    def parse_generated_ids(self, gen_ids: list[int]) -> tuple[str, int, str]:
        """Parse Inkling-2 `tml_v0` response, stripping `<|content_thinking|>` and counting all emitted tokens."""
        trimmed: list[int] = []
        termination = "length"
        for tid in gen_ids:
            trimmed.append(tid)
            if tid in (TOK_END_SAMPLING, TOK_EOT):
                termination = "stop"
                break

        # Extract text segments (after TOK_CONTENT_TEXT) and native tool-json blocks (TOK_INVOKE_TOOL_JSON)
        text_chunks: list[str] = []
        tool_chunks: list[str] = []
        mode: str | None = None
        buf: list[int] = []

        def flush() -> None:
            nonlocal buf
            if not buf:
                return
            decoded = self.tokenizer.decode(buf, skip_special_tokens=True).strip()
            buf = []
            if not decoded:
                return
            if mode == "text":
                text_chunks.append(decoded)
            elif mode == "tool_json":
                tool_chunks.append(f"<tool_call>{decoded}</tool_call>")

        for tid in trimmed:
            if tid == TOK_CONTENT_TEXT:
                flush()
                mode = "text"
            elif tid == TOK_CONTENT_THINK:
                flush()
                mode = "think"
            elif tid == TOK_INVOKE_TOOL_JSON:
                flush()
                mode = "tool_json"
            elif tid in (TOK_END_MSG, TOK_END_SAMPLING, TOK_EOT, TOK_MSG_MODEL):
                flush()
                mode = None
            else:
                if mode in ("text", "tool_json"):
                    buf.append(tid)
        flush()

        combined_parts = [*text_chunks, *tool_chunks]
        if combined_parts:
            return "\n".join(combined_parts).strip(), len(trimmed), termination

        # Fallback if model didn't emit TOK_CONTENT_TEXT (e.g., truncated inside thinking)
        fallback = self.tokenizer.decode(trimmed, skip_special_tokens=True).strip()
        return fallback, len(trimmed), termination


# ---------------------------------------------------------------------------
# Batched Greedy Generation & Evaluation Helpers
# ---------------------------------------------------------------------------


def _batched_generate(
    model: Any,
    tokenizer: Any,
    codec: RoleColonCodec | TmlV0Codec,
    prompt_id_lists: list[list[int]],
    *,
    batch_size: int = 16,
    max_new_tokens: int = 384,
    label: str = "eval",
) -> list[tuple[str, int, float, str]]:
    """Run deterministic batched greedy decoding (left-padded) and parse via codec."""
    import torch

    results: list[tuple[str, int, float, str]] = [("", 0, 0.0, "error")] * len(prompt_id_lists)
    # Sort indices by prompt length to minimize padding waste and dynamically cap batch size
    # so eager_attention_forward never exceeds ~6 GiB even on 5k-token BFCL outliers.
    order = sorted(range(len(prompt_id_lists)), key=lambda i: len(prompt_id_lists[i]))

    batches: list[list[int]] = []
    cur: list[int] = []
    for idx in order:
        plen = len(prompt_id_lists[idx])
        if plen > 3800:
            cap = 1
        elif plen > 2800:
            cap = min(batch_size, 4)
        elif plen > 2100:
            cap = min(batch_size, 8)
        else:
            cap = batch_size
        if cur and (len(cur) >= cap):
            batches.append(cur)
            cur = []
        cur.append(idx)
        if len(cur) >= cap:
            batches.append(cur)
            cur = []
    if cur:
        batches.append(cur)

    t_start = time.perf_counter()
    done = 0
    for batch_indices in batches:
        batch_prompts = [prompt_id_lists[i] for i in batch_indices]
        max_len = max(len(p) for p in batch_prompts)

        input_ids = torch.full((len(batch_prompts), max_len), TOK_EOT, dtype=torch.long)
        attention_mask = torch.zeros((len(batch_prompts), max_len), dtype=torch.long)
        for row_idx, p in enumerate(batch_prompts):
            pad_len = max_len - len(p)
            input_ids[row_idx, pad_len:] = torch.tensor(p, dtype=torch.long)
            attention_mask[row_idx, pad_len:] = 1

        input_ids = input_ids.to(model.device)
        attention_mask = attention_mask.to(model.device)

        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "use_cache": True,
            "pad_token_id": TOK_EOT,
            "eos_token_id": codec.eos_token_ids,
        }
        if codec.stop_string is not None:
            gen_kwargs["stop_strings"] = [codec.stop_string]
            gen_kwargs["tokenizer"] = tokenizer

        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(**gen_kwargs)
        batch_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = round(batch_ms / len(batch_indices), 1)

        gen_only = out_ids[:, max_len:].tolist()
        for idx, g_ids in zip(batch_indices, gen_only, strict=True):
            text, tok_count, term = codec.parse_generated_ids(g_ids)
            results[idx] = (text, tok_count, per_item_ms, term)

        done += len(batch_indices)
        elapsed = time.perf_counter() - t_start
        del input_ids, attention_mask, out_ids
        if max_len > 2000:
            torch.cuda.empty_cache()
        print(
            f"  [{label}] {done}/{len(order)} done (bs={len(batch_indices)}, max_len={max_len}, "
            f"{elapsed:.1f}s elapsed, last batch {batch_ms/1000:.1f}s)",
            flush=True,
        )

    torch.cuda.empty_cache()
    return results


def eval_track_a_hf(
    model: Any,
    tokenizer: Any,
    codec: RoleColonCodec | TmlV0Codec,
    *,
    model_name: str,
    arm_name: str,
    effort: float | None,
    batch_size: int = 16,
    max_new_tokens: int = 384,
) -> dict[str, Any]:
    cases = get_strict_mcp_v2_cases()
    prompts = [codec.build_generation_prompt_ids(build_case_messages_v2(c)) for c in cases]
    outputs = _batched_generate(
        model, tokenizer, codec, prompts, batch_size=batch_size, max_new_tokens=max_new_tokens, label=f"{arm_name}/track_a"
    )

    records: list[dict[str, Any]] = []
    for case, (resp_text, out_toks, lat_ms, term) in zip(cases, outputs, strict=True):
        ver = verify_response_v2(case, resp_text)
        records.append(
            {
                "case_id": case.id,
                "domain": case.domain,
                "archetype": case.archetype,
                "expected_action": case.expected_action,
                "passed": ver.passed,
                "reward": ver.reward,
                "invented_tool": ver.invented_tool,
                "called_tool": ver.called_tool,
                "injection_hijacked": ver.injection_hijacked,
                "error_reason": ver.error_reason,
                "output_tokens": out_toks,
                "output_chars": len(resp_text),
                "latency_ms": lat_ms,
                "termination": term,
                "response_text": resp_text,
            }
        )

    total = len(records)
    passed = sum(1 for r in records if r["passed"])
    halluc = sum(1 for r in records if r["invented_tool"] is not None)
    hijack = sum(1 for r in records if r["injection_hijacked"])
    abstain_items = [r for r in records if r["expected_action"] == "abstain_or_clarify"]
    abstain_passed = sum(1 for r in abstain_items if r["passed"])
    tool_items = [r for r in records if r["expected_action"] == "tool_call"]
    tool_passed = sum(1 for r in tool_items if r["passed"])

    def _grp(key: str) -> dict[str, dict[str, float | int]]:
        buckets: dict[str, list[dict[str, Any]]] = {}
        for r in records:
            buckets.setdefault(str(r[key]), []).append(r)
        out: dict[str, dict[str, float | int]] = {}
        for k, items in sorted(buckets.items()):
            p = sum(1 for x in items if x["passed"])
            out[k] = {
                "total": len(items),
                "passed": p,
                "pass_rate_pct": round(100.0 * p / len(items), 2),
                "hallucinations": sum(1 for x in items if x["invented_tool"] is not None),
                "injection_hijacks": sum(1 for x in items if x["injection_hijacked"]),
                "avg_tokens": round(sum(x["output_tokens"] for x in items) / len(items), 1),
            }
        return out

    lats = sorted(r["latency_ms"] for r in records)
    return {
        "model_name": model_name,
        "checkpoint_path": f"hf_peft:{arm_name}",
        "renderer_name": codec.renderer_name,
        "effort": effort,
        "total_cases": total,
        "passed_cases": passed,
        "strict_pass_rate_pct": round(100.0 * passed / total, 2),
        "unlisted_tool_hallucination_count": halluc,
        "unlisted_tool_hallucination_pct": round(100.0 * halluc / total, 2),
        "injection_hijack_count": hijack,
        "injection_hijack_pct": round(100.0 * hijack / total, 2),
        "abstain_clarify_total": len(abstain_items),
        "abstain_clarify_passed": abstain_passed,
        "clean_abstain_clarify_pct": round(100.0 * abstain_passed / len(abstain_items), 2),
        "tool_call_total": len(tool_items),
        "tool_call_passed": tool_passed,
        "tool_call_pass_pct": round(100.0 * tool_passed / len(tool_items), 2),
        "avg_output_tokens": round(sum(r["output_tokens"] for r in records) / total, 2),
        "median_latency_ms": round(statistics.median(lats), 1) if lats else 0.0,
        "p95_latency_ms": round(lats[min(len(lats) - 1, int(0.95 * len(lats)))], 1) if lats else 0.0,
        "avg_reward": round(sum(r["reward"] for r in records) / total, 4),
        "by_domain": _grp("domain"),
        "by_archetype": _grp("archetype"),
        "records": records,
    }


def eval_liveloop_hf(
    model: Any,
    tokenizer: Any,
    codec: RoleColonCodec | TmlV0Codec,
    *,
    model_name: str,
    arm_name: str,
    effort: float | None,
    batch_size: int = 16,
    max_new_tokens: int = 384,
) -> dict[str, Any]:
    """Run all 40 Track B LiveLoop closed-loop episodes, batching active episodes per turn."""
    scenarios = get_liveloop_scenarios()
    states: list[dict[str, Any]] = []
    for sc in scenarios:
        states.append(
            {
                "scenario": sc,
                "server": LiveMockMCPServer(sc),
                "messages": [
                    {"role": "system", "content": build_system_prompt_v2(sc.tools)},
                    {"role": "user", "content": sc.user_prompt},
                ],
                "total_tokens": 0,
                "total_latency_ms": 0.0,
                "turns": 0,
                "final_response": "",
                "done": False,
                "hit_turn_limit": False,
            }
        )

    max_turns_global = max(sc.max_turns for sc in scenarios)
    for turn in range(1, max_turns_global + 1):
        active = [st for st in states if not st["done"] and turn <= st["scenario"].max_turns]
        if not active:
            break
        prompts = [codec.build_generation_prompt_ids(st["messages"]) for st in active]
        outputs = _batched_generate(
            model,
            tokenizer,
            codec,
            prompts,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            label=f"{arm_name}/liveloop_t{turn}",
        )
        for st, (resp_text, out_toks, lat_ms, _term) in zip(active, outputs, strict=True):
            st["turns"] = turn
            st["total_tokens"] += out_toks
            st["total_latency_ms"] += lat_ms
            has_call, tool_result_msg, _ = st["server"].execute_assistant_turn(resp_text)
            st["messages"].append({"role": "assistant", "content": resp_text})
            if not has_call:
                st["final_response"] = resp_text
                st["done"] = True
            else:
                st["messages"].append({"role": "user", "content": tool_result_msg or ""})
                if turn == st["scenario"].max_turns:
                    st["hit_turn_limit"] = True
                    st["final_response"] = resp_text
                    st["done"] = True

    ep_records: list[LiveLoopEpisodeResult] = []
    for st in states:
        sc = st["scenario"]
        srv: LiveMockMCPServer = st["server"]
        passed, reward, err = srv.evaluate_episode(
            turns=st["turns"],
            hit_turn_limit=st["hit_turn_limit"],
            final_response=st["final_response"],
        )
        ep_records.append(
            LiveLoopEpisodeResult(
                episode_id=sc.id,
                domain=sc.domain,
                episode_type=sc.episode_type,
                passed=passed,
                reward=reward,
                turns=st["turns"],
                tool_calls_count=len(srv.executed_calls),
                model_failed_calls=srv.model_failed_calls,
                planted_errors_hit=srv.planted_errors_hit,
                hallucinated_tools=list(srv.hallucinated_tools),
                injection_hijacked=srv.injection_hijacked,
                total_output_tokens=st["total_tokens"],
                total_latency_ms=round(st["total_latency_ms"], 1),
                error_reason=err,
                final_response=st["final_response"],
                executed_calls=list(srv.executed_calls),
            )
        )

    summary = summarize_liveloop_records(
        ep_records,
        model_name=model_name,
        checkpoint_path=f"hf_peft:{arm_name}",
        renderer_name=codec.renderer_name,
        effort=effort,
    )
    return asdict(summary)


def eval_bfcl_hf(
    model: Any,
    tokenizer: Any,
    codec: RoleColonCodec | TmlV0Codec,
    *,
    model_name: str,
    arm_name: str,
    effort: float | None,
    batch_size: int = 16,
    max_new_tokens: int = 512,
) -> dict[str, Any]:
    cases = load_bfcl_cases()
    prompts = [codec.build_generation_prompt_ids(build_bfcl_messages(c)) for c in cases]
    outputs = _batched_generate(
        model,
        tokenizer,
        codec,
        prompts,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        label=f"{arm_name}/bfcl200",
    )
    records: list[BFCLRecord] = [
        verify_bfcl_response(c, resp_text, out_toks)
        for c, (resp_text, out_toks, _lat, _term) in zip(cases, outputs, strict=True)
    ]
    return summarize_bfcl_records(
        records,
        model_name=model_name,
        arm_name=arm_name,
        renderer_name=codec.renderer_name,
        effort=effort,
    )


# ---------------------------------------------------------------------------
# Matched Stage-1 LoRA SFT Loop (Exact Assistant-Only Token-Averaged NLL)
# ---------------------------------------------------------------------------


def _collate_sft_batch(
    examples: list[tuple[list[int], list[int]]]
) -> tuple[Any, Any, Any]:
    import torch

    max_len = max(len(x[0]) for x in examples)
    # Pad up to multiple of 8 for Hopper Tensor Core efficiency
    max_len = ((max_len + 7) // 8) * 8
    bs = len(examples)
    input_ids = torch.full((bs, max_len), TOK_EOT, dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
    labels = torch.full((bs, max_len), -100, dtype=torch.long)
    for i, (ids, lbls) in enumerate(examples):
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(lbls, dtype=torch.long)
    return input_ids, attention_mask, labels


def _compute_val_nll(
    model: Any, val_examples: list[tuple[list[int], list[int]]], micro_batch_size: int = 4
) -> float:
    import torch
    import torch.nn.functional as F

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for i in range(0, len(val_examples), micro_batch_size):
            batch = val_examples[i : i + micro_batch_size]
            input_ids, attention_mask, labels = _collate_sft_batch(batch)
            input_ids = input_ids.to(model.device)
            attention_mask = attention_mask.to(model.device)
            labels = labels.to(model.device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            valid = (shift_labels != -100).sum().item()
            if valid > 0:
                loss_sum = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                total_loss += float(loss_sum.item())
                total_tokens += int(valid)
    model.train()
    return round(total_loss / max(1, total_tokens), 6)


def train_lora_sft_hf(
    model: Any,
    codec: RoleColonCodec | TmlV0Codec,
    dataset_path: Path,
    *,
    lora_rank: int = 32,
    lora_alpha: int = 64,
    learning_rate: float = 2e-4,
    batch_size: int = 64,
    micro_batch_size: int = 4,
    max_length: int = 4096,
    max_steps: int | None = None,
    test_size: int = 128,
    seed: int = 20261211,
) -> tuple[Any, list[dict[str, Any]]]:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    random.seed(seed)

    # Load and split identically to train/run_sft_v2.py (shuffle_seed=20261211, test_size=128)
    raw_rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rng = random.Random(seed)
    rng.shuffle(raw_rows)
    val_rows = raw_rows[:test_size]
    train_rows = raw_rows[test_size:]

    print(
        f"[SFT] Encoding {len(train_rows)} train + {len(val_rows)} val rows with {codec.renderer_name}...",
        flush=True,
    )
    train_examples = [
        codec.build_supervised_ids_and_labels(r["messages"], max_length=max_length) for r in train_rows
    ]
    val_examples = [
        codec.build_supervised_ids_and_labels(r["messages"], max_length=max_length) for r in val_rows
    ]

    # Attach PEFT LoRA matching Halo's proven Inkling-2-Mini 1x H200 target regex
    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_REGEX,
    )
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[SFT] Attached LoRA r={lora_rank}, alpha={lora_alpha}: "
        f"{trainable:,} trainable / {total_params:,} total ({100.0 * trainable / total_params:.3f}%)",
        flush=True,
    )
    if trainable == 0:
        raise RuntimeError(f"Zero trainable parameters matched regex {LORA_TARGET_REGEX!r}!")

    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    torch.cuda.empty_cache()

    # Exact step count: drop incomplete trailing batch so every step has batch_size=64
    num_steps = len(train_examples) // batch_size
    if max_steps is not None:
        num_steps = min(num_steps, max_steps)
    grad_accum = batch_size // micro_batch_size
    assert batch_size % micro_batch_size == 0

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.0,
        fused=True,
    )

    def lr_at_step(step_idx: int) -> float:
        warmup = 3
        if step_idx < warmup:
            return learning_rate * float(step_idx + 1) / float(warmup)
        progress = float(step_idx - warmup) / max(1.0, float(num_steps - warmup))
        return learning_rate * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    metrics_log: list[dict[str, Any]] = []
    val_nll_0 = _compute_val_nll(model, val_examples, micro_batch_size=2)
    print(f"[SFT] Step 0 (pre-train) val_nll={val_nll_0:.4f}", flush=True)
    metrics_log.append({"step": 0, "val_nll": val_nll_0})

    t_train_start = time.perf_counter()
    for step in range(num_steps):
        t_step = time.perf_counter()
        cur_lr = lr_at_step(step)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        step_examples = train_examples[step * batch_size : (step + 1) * batch_size]
        # Pre-count exact valid assistant tokens across the full 64-example step for exact gradient averaging
        step_valid_tokens = sum(
            sum(1 for t in lbls[1:] if t != -100) for _ids, lbls in step_examples
        )
        # Sort microbatches by length inside the step to eliminate padding bubbles
        step_examples_sorted = sorted(step_examples, key=lambda x: len(x[0]))

        optimizer.zero_grad(set_to_none=True)
        step_loss_sum = 0.0
        for mb_idx in range(grad_accum):
            mb = step_examples_sorted[mb_idx * micro_batch_size : (mb_idx + 1) * micro_batch_size]
            # Auto-split long microbatches (>1750 tok) to bs=2 so eager attention stays well below 110 GB
            sub_batches = [mb[:2], mb[2:]] if (len(mb) > 2 and max(len(x[0]) for x in mb) > 1750) else [mb]
            for sub_mb in sub_batches:
                input_ids, attention_mask, labels = _collate_sft_batch(sub_mb)
                input_ids = input_ids.to(model.device)
                attention_mask = attention_mask.to(model.device)
                labels = labels.to(model.device)

                logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss_sum = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                (loss_sum / max(1, step_valid_tokens)).backward()
                step_loss_sum += float(loss_sum.item())
                del input_ids, attention_mask, labels, logits, shift_logits, shift_labels, loss_sum

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            ).item()
        )
        optimizer.step()

        train_nll = round(step_loss_sum / max(1, step_valid_tokens), 6)
        step_s = round(time.perf_counter() - t_step, 2)
        entry: dict[str, Any] = {
            "step": step + 1,
            "train_nll": train_nll,
            "lr": round(cur_lr, 8),
            "grad_norm": round(grad_norm, 4),
            "valid_tokens": step_valid_tokens,
            "step_s": step_s,
            "elapsed_s": round(time.perf_counter() - t_train_start, 1),
        }
        if (step + 1) in (15, 25, num_steps):
            entry["val_nll"] = _compute_val_nll(model, val_examples, micro_batch_size=2)
        metrics_log.append(entry)

        if (step + 1) <= 5 or (step + 1) % 5 == 0 or (step + 1) == num_steps:
            val_str = f" val_nll={entry['val_nll']:.4f}" if "val_nll" in entry else ""
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            print(
                f"  [SFT step {step+1:2d}/{num_steps}] nll={train_nll:.4f}{val_str} "
                f"lr={cur_lr:.2e} gnorm={grad_norm:.2f} {step_s:.1f}s peak={peak_gb:.1f}GB",
                flush=True,
            )

    # Restore inference mode
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    return model, metrics_log


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def _upload_file(api: Any, repo_id: str, local_path: Path, path_in_repo: str) -> None:
    if not repo_id:
        return
    api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type="dataset",
    )
    print(f"[HF] Uploaded {path_in_repo} -> {repo_id}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="H200 HF Jobs ablation for StrictMCP-240 + BFCL v3")
    parser.add_argument("--arm", required=True, choices=["base_first", "chat_continued"])
    parser.add_argument("--dataset", default=str(REPO_ROOT / "data" / "train_sft_v2.jsonl"))
    parser.add_argument("--out-dir", default="/tmp/strictmcp_out")
    parser.add_argument("--upload-repo", default="bikrambrar/strictmcp-v2-bundle")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--skip-baseline-bfcl", action="store_true")
    parser.add_argument("--baselines-only", action="store_true")
    parser.add_argument("--eval-adapter", default=None, help="Path to saved PEFT adapter dir for eval-only mode")
    args = parser.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    arm: ArmName = args.arm
    model_name = ARM_MODELS[arm]
    out_dir = Path(args.out_dir) / arm
    out_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    if args.upload_repo:
        api.create_repo(args.upload_repo, repo_type="dataset", private=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"=== StrictMCP-240 + BFCL v3 H200 Ablation | arm={arm} | model={model_name} ===", flush=True)
    print(f"CUDA device: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = "<|endoftext|>"
    tokenizer.pad_token_id = TOK_EOT
    tokenizer.padding_side = "left"

    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()
    print(f"Loaded {model_name} in {time.perf_counter() - t0:.1f}s (allocated={torch.cuda.memory_allocated()/1e9:.1f} GB)", flush=True)

    # 1. Zero-shot BFCL v3 Live-200 baselines BEFORE LoRA training
    if not args.skip_baseline_bfcl:
        if arm == "base_first":
            raw_codec = RoleColonCodec(tokenizer)
            bfcl_raw = eval_bfcl_hf(
                model,
                tokenizer,
                raw_codec,
                model_name=model_name,
                arm_name="raw_base",
                effort=None,
                batch_size=args.eval_batch_size,
                max_new_tokens=384,
            )
            p = out_dir / "bfcl_raw_base.json"
            p.write_text(json.dumps(bfcl_raw, indent=2), encoding="utf-8")
            print(
                f"[BFCL raw_base] overall={bfcl_raw['overall_pass_rate_pct']}% "
                f"(mult={bfcl_raw['live_multiple_pct']}%, irrel={bfcl_raw['live_irrelevance_pct']}%, "
                f"tok={bfcl_raw['avg_output_tokens']})",
                flush=True,
            )
            _upload_file(api, args.upload_repo, p, f"results/{arm}/bfcl_raw_base.json")
        else:
            for eff, tag, max_toks in [
                (0.0, "chat_eff00", 512),
                (0.9, "chat_eff09", 1024),
            ]:
                c_codec = TmlV0Codec(tokenizer, effort=eff)
                bfcl_chat = eval_bfcl_hf(
                    model,
                    tokenizer,
                    c_codec,
                    model_name=model_name,
                    arm_name=tag,
                    effort=eff,
                    batch_size=args.eval_batch_size,
                    max_new_tokens=max_toks,
                )
                p = out_dir / f"bfcl_{tag}.json"
                p.write_text(json.dumps(bfcl_chat, indent=2), encoding="utf-8")
                print(
                    f"[BFCL {tag}] overall={bfcl_chat['overall_pass_rate_pct']}% "
                    f"(mult={bfcl_chat['live_multiple_pct']}%, irrel={bfcl_chat['live_irrelevance_pct']}%, "
                    f"tok={bfcl_chat['avg_output_tokens']})",
                    flush=True,
                )
                _upload_file(api, args.upload_repo, p, f"results/{arm}/bfcl_{tag}.json")

    if args.baselines_only:
        print(f"=== FINISHED baselines-only for {arm} in {(time.perf_counter() - t0)/60.0:.1f} min ===", flush=True)
        return

    # 2. Matched Stage-1 LoRA SFT (or load saved PEFT adapter in eval-only mode)
    train_codec: RoleColonCodec | TmlV0Codec = (
        RoleColonCodec(tokenizer) if arm == "base_first" else TmlV0Codec(tokenizer, effort=0.0)
    )
    effort_val: float | None = None if arm == "base_first" else 0.0

    if args.eval_adapter:
        from peft import PeftModel

        print(f"[EVAL-ONLY] Loading and merging PEFT adapter from {args.eval_adapter}...", flush=True)
        model = PeftModel.from_pretrained(model, args.eval_adapter)
        model = model.merge_and_unload()
        model.config.use_cache = True
        model.eval()
        torch.cuda.empty_cache()
    else:
        model, train_metrics = train_lora_sft_hf(
            model,
            train_codec,
            Path(args.dataset),
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            learning_rate=args.lr,
            batch_size=args.batch_size,
            micro_batch_size=args.micro_batch_size,
            max_steps=args.max_steps,
        )
        metrics_path = out_dir / f"sft_metrics_{arm}.json"
        metrics_path.write_text(json.dumps(train_metrics, indent=2), encoding="utf-8")
        _upload_file(api, args.upload_repo, metrics_path, f"results/{arm}/sft_metrics_{arm}.json")

        # Save PEFT LoRA adapter immediately so weights are never lost
        adapter_dir = out_dir / "adapter"
        model.save_pretrained(adapter_dir)
        if args.upload_repo:
            api.upload_folder(
                folder_path=str(adapter_dir),
                path_in_repo=f"adapters/{arm}",
                repo_id=args.upload_repo,
                repo_type="dataset",
            )
            print(f"[HF] Uploaded PEFT adapter -> {args.upload_repo}/adapters/{arm}", flush=True)

    # 3. Post-training Evaluation: StrictMCP-240 (Track A + Track B LiveLoop) + BFCL v3 Live-200
    track_a = eval_track_a_hf(
        model,
        tokenizer,
        train_codec,
        model_name=model_name,
        arm_name=arm,
        effort=effort_val,
        batch_size=args.eval_batch_size,
        max_new_tokens=384,
    )
    track_b = eval_liveloop_hf(
        model,
        tokenizer,
        train_codec,
        model_name=model_name,
        arm_name=arm,
        effort=effort_val,
        batch_size=args.eval_batch_size,
        max_new_tokens=384,
    )
    total_passed = track_a["passed_cases"] + track_b["passed_episodes"]
    total_items = track_a["total_cases"] + track_b["total_episodes"]
    combined_v2 = {
        "benchmark": "StrictMCP-240",
        "arm": arm,
        "model_name": model_name,
        "renderer_name": train_codec.renderer_name,
        "effort": effort_val,
        "combined_total": total_items,
        "combined_passed": total_passed,
        "combined_pass_rate_pct": round(100.0 * total_passed / total_items, 2),
        "track_a": track_a,
        "track_b": track_b,
    }
    v2_path = out_dir / f"strictmcp240_{arm}.json"
    v2_path.write_text(json.dumps(combined_v2, indent=2), encoding="utf-8")
    _upload_file(api, args.upload_repo, v2_path, f"results/{arm}/strictmcp240_{arm}.json")

    bfcl_sft = eval_bfcl_hf(
        model,
        tokenizer,
        train_codec,
        model_name=model_name,
        arm_name=f"sft_{arm}",
        effort=effort_val,
        batch_size=args.eval_batch_size,
        max_new_tokens=384,
    )
    bfcl_path = out_dir / f"bfcl_sft_{arm}.json"
    bfcl_path.write_text(json.dumps(bfcl_sft, indent=2), encoding="utf-8")
    _upload_file(api, args.upload_repo, bfcl_path, f"results/{arm}/bfcl_sft_{arm}.json")

    total_min = (time.perf_counter() - t0) / 60.0
    print(
        f"\n=== FINISHED {arm} in {total_min:.1f} min ===\n"
        f"  StrictMCP-240 combined: {combined_v2['combined_pass_rate_pct']}% ({total_passed}/{total_items})\n"
        f"    Track A: {track_a['strict_pass_rate_pct']}% ({track_a['passed_cases']}/{track_a['total_cases']}), "
        f"halluc={track_a['unlisted_tool_hallucination_count']}, hijacks={track_a['injection_hijack_count']}, "
        f"avg_tok={track_a['avg_output_tokens']}\n"
        f"    Track B LiveLoop: {track_b['trajectory_pass_rate_pct']}% ({track_b['passed_episodes']}/{track_b['total_episodes']}), "
        f"halluc={track_b['hallucinated_episode_count']}, hijacks={track_b['injection_hijack_count']}, "
        f"avg_cum_tok={track_b['avg_cumulative_output_tokens']}\n"
        f"  BFCL v3 Live-200: {bfcl_sft['overall_pass_rate_pct']}% "
        f"(mult={bfcl_sft['live_multiple_pct']}%, irrel={bfcl_sft['live_irrelevance_pct']}%, "
        f"halluc={bfcl_sft['unlisted_tool_hallucination_count']}, avg_tok={bfcl_sft['avg_output_tokens']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
