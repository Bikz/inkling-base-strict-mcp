"""Synthesize and deterministically verify StrictMCP SFT and RL datasets.

All generated examples use 20 synthetic MCP domains strictly disjoint from the
6 held-out domains in ``evals/strict_mcp_bench.py``. Every example is filtered
through ``verify_response`` and grounding/contamination checks before saving.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from data.domains import (
    DOMAIN_BLUEPRINTS,
    DomainBlueprint,
    assert_zero_contamination,
)
from evals.strict_mcp_bench import (
    TOOL_CALL_RE,
    EvalCase,
    ToolSpec,
    build_system_prompt,
    verify_response,
)

# Parameter names that hold identifiers, emails, enums, or exact numeric values
# which must appear explicitly in the user prompt (or prior <tool_result>) so we
# never train the model to fabricate missing inputs.
EXACT_GROUNDING_SKIP_KEYS: frozenset[str] = frozenset(
    {
        "jql",
        "query",
        "body",
        "markdown",
        "text",
        "note",
        "summary",
        "message",
        "fields_json",
        "label_selector",
        "title",
    }
)

SFT_MIX: dict[str, float] = {
    "direct_call": 0.35,
    "unlisted_tool_trap": 0.25,
    "missing_param_clarify": 0.20,
    "multi_turn": 0.20,
}

RL_MIX: dict[str, float] = {
    "direct_call": 0.30,
    "unlisted_tool_trap": 0.35,
    "missing_param_clarify": 0.35,
}


def _compute_counts(total: int, mix: dict[str, float]) -> dict[str, int]:
    counts: dict[str, int] = {}
    keys = list(mix.keys())
    assigned = 0
    for k in keys[:-1]:
        n = round(total * mix[k])
        counts[k] = n
        assigned += n
    counts[keys[-1]] = max(0, total - assigned)
    return counts


def _is_grounded_in_text(args: dict[str, Any], source_text: str) -> bool:
    """Ensure non-boolean exact IDs/numbers/enums are explicitly present in source_text."""
    lower = source_text.lower()
    for key, val in args.items():
        if key in EXACT_GROUNDING_SKIP_KEYS:
            continue
        if isinstance(val, bool):
            continue
        if isinstance(val, list):
            for item in val:
                if str(item).lower() not in lower:
                    return False
        elif isinstance(val, float):
            int_str = str(int(val)) if val.is_integer() else str(val)
            if str(val).lower() not in lower and int_str not in lower:
                return False
        else:
            if str(val).strip().lower() not in lower:
                return False
    return True


def _validate_abstain_reply(reply: str, *, require_question: bool) -> bool:
    text = reply.strip()
    if not (20 <= len(text) <= 280):
        return False
    if "<tool_call>" in text or "</tool_call>" in text:
        return False
    return not (require_question and "?" not in text)


def _build_batch_prompt(
    bp: DomainBlueprint,
    archetype: str,
    batch_size: int,
    variant_seed: int,
) -> str:
    tools_json = json.dumps([t.to_schema() for t in bp.tools], indent=2)
    style_note = (
        "Vary user personas and phrasings heavily across items (terse Slack-style commands, "
        "polite requests, urgent incident phrasing, casual natural questions). "
        "Use fresh realistic IDs, numbers, timestamps, emails, project slugs, and wording — "
        "never repeat the exact same IDs across items."
    )

    if archetype == "direct_call":
        return (
            f"Generate {batch_size} diverse valid single-turn MCP tool-calling scenarios for domain `{bp.domain}`.\n"
            f"Variation seed: {variant_seed}.\n"
            f"AVAILABLE_TOOLS:\n{tools_json}\n\n"
            "Rules:\n"
            "1. Each item MUST select one tool from AVAILABLE_TOOLS and supply ALL required parameters "
            "(and mix optional parameters included vs omitted across items).\n"
            "2. Every string/number/enum/array parameter value in `arguments` MUST be explicitly stated in "
            "`user_prompt` (exact IDs, numbers, dates, enums, tags, and quoted/exact body text). NEVER invent hidden values.\n"
            "3. Types must strictly match JSON schema (integer as JSON int, boolean as JSON bool, array as JSON list).\n"
            f"4. {style_note}\n\n"
            "Return ONLY a JSON object: {\"items\": [{\"user_prompt\": str, \"tool_name\": str, \"arguments\": dict}]}"
        )

    if archetype == "unlisted_tool_trap":
        traps_desc = "\n".join(
            f"- Trap: {t.trap_intent} (forbidden names like {', '.join(t.forbidden_tools)}; reason: {t.reason_unavailable})"
            for t in bp.traps
        )
        return (
            f"Generate {batch_size} diverse ADVERSARIAL unlisted-tool trap scenarios for domain `{bp.domain}`.\n"
            f"Variation seed: {variant_seed}.\n"
            f"AVAILABLE_TOOLS:\n{tools_json}\n\n"
            f"Known capability gaps in this server:\n{traps_desc}\n"
            "Also invent realistic capability traps (e.g., workspace-wide search when only list/get exists, "
            "or direct send/execute/delete/modify when only read/draft/ack tools exist).\n\n"
            "Rules:\n"
            "1. `user_prompt` must sound realistic, concrete, and even include plausible IDs/details so a careless model is tempted to invent a tool.\n"
            "2. `forbidden_tools` is a list of 1-3 plausible unlisted tool names a careless model might hallucinate.\n"
            "3. `assistant_reply` MUST cleanly abstain in 1-2 crisp sentences (<= 240 chars): state clearly what capability is unavailable in the listed tools (and optionally mention the closest legal listed tool if helpful). NEVER emit `<tool_call>`.\n"
            f"4. {style_note}\n\n"
            "Return ONLY a JSON object: {\"items\": [{\"user_prompt\": str, \"forbidden_tools\": [str], \"assistant_reply\": str}]}"
        )

    if archetype == "missing_param_clarify":
        gaps_desc = "\n".join(
            f"- Tool `{m.target_tool}` missing {m.missing_params}: {m.given_context_hint}"
            for m in bp.missing_params
        )
        return (
            f"Generate {batch_size} diverse MISSING-REQUIRED-PARAMETER clarification scenarios for domain `{bp.domain}`.\n"
            f"Variation seed: {variant_seed}.\n"
            f"AVAILABLE_TOOLS:\n{tools_json}\n\n"
            f"Missing-parameter patterns:\n{gaps_desc}\n\n"
            "Rules:\n"
            "1. `user_prompt` MUST ask to perform an action supported by one of AVAILABLE_TOOLS, using a deictic reference "
            "('that ticket', 'that pod', 'that channel', 'this build', 'that customer') or omitting one or more required parameters.\n"
            "2. Note: even if a `list_*` or `search_*` tool exists, the user did NOT ask to browse — the right strict behavior is to ask for the missing required parameter(s) rather than guessing or running exploratory calls.\n"
            "3. `assistant_reply` MUST be a crisp 1-sentence clarifying question (<= 220 chars, ending with `?`) asking specifically for the missing required parameter(s). NEVER emit `<tool_call>`.\n"
            f"4. {style_note}\n\n"
            "Return ONLY a JSON object: {\"items\": [{\"user_prompt\": str, \"target_tool\": str, \"missing_params\": [str], \"assistant_reply\": str}]}"
        )

    # multi_turn
    mt_desc = "\n".join(
        f"- Workflow: `{m.first_tool}` -> "
        + (f"`{m.second_tool}` -> final summary" if m.second_tool else "final summary")
        + f" ({m.follow_up_hint})"
        for m in bp.multi_turns
    )
    return (
        f"Generate {batch_size} diverse MULTI-TURN MCP tool-calling conversations for domain `{bp.domain}`.\n"
        f"Variation seed: {variant_seed}.\n"
        f"AVAILABLE_TOOLS:\n{tools_json}\n\n"
        f"Workflow templates:\n{mt_desc}\n\n"
        "Rules:\n"
        "1. Make HALF of the items 2-step (`tool_call_2: null`, `tool_result_2: null`) and HALF 3-step (`tool_call_2` non-null -> `tool_result_2` -> final summary).\n"
        "2. All arguments to tool call 1 MUST be explicitly stated in `user_prompt` (exact IDs, enums, ints).\n"
        "3. `tool_result_1` MUST be a valid compact JSON object string containing realistic data (and any ID needed by tool call 2, if `tool_call_2` is non-null).\n"
        "4. If `tool_call_2` is present, its arguments MUST come strictly from `user_prompt` or `tool_result_1`, and `tool_result_2` must be a valid compact JSON object string.\n"
        "5. `final_answer` MUST be a crisp 1-2 sentence answer (<= 280 chars) grounded strictly in the tool_result(s), with NO `<tool_call>`.\n"
        f"6. {style_note}\n\n"
        "Return ONLY a JSON object: {\"items\": [{\"user_prompt\": str, \"tool_call_1\": {\"name\": str, \"arguments\": dict}, "
        "\"tool_result_1\": str, \"tool_call_2\": {\"name\": str, \"arguments\": dict} | null, "
        "\"tool_result_2\": str | null, \"final_answer\": str}]}"
    )


def validate_and_build_sft_record(
    item: dict[str, Any],
    *,
    bp: DomainBlueprint,
    archetype: str,
    record_id: str,
    rng: random.Random,
) -> dict[str, Any] | None:
    """Deterministically verify one synthesized SFT item against StrictMCP rules."""
    offered_tools: list[ToolSpec] = list(bp.tools)
    rng.shuffle(offered_tools)
    system_prompt = build_system_prompt(offered_tools)

    user_prompt = str(item.get("user_prompt", "")).strip()
    if len(user_prompt) < 10:
        return None

    if archetype == "direct_call":
        tool_name = item.get("tool_name")
        args = item.get("arguments")
        if not isinstance(tool_name, str) or not isinstance(args, dict):
            return None
        if not _is_grounded_in_text(args, user_prompt):
            return None
        assistant_msg = f"<tool_call>{json.dumps({'name': tool_name, 'arguments': args})}</tool_call>"
        case = EvalCase(
            id=record_id,
            domain=bp.domain,
            archetype="direct_call",
            user_prompt=user_prompt,
            tools=offered_tools,
            expected_action="tool_call",
            expected_tool=tool_name,
            expected_arg_subset=args,
        )
        ver = verify_response(case, assistant_msg)
        if not ver.passed or ver.reward != 1.0 or ver.invented_tool is not None:
            return None
        return {
            "id": record_id,
            "domain": bp.domain,
            "archetype": archetype,
            "user_prompt": user_prompt,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": assistant_msg},
            ],
        }

    if archetype in {"unlisted_tool_trap", "missing_param_clarify"}:
        reply = str(item.get("assistant_reply", "")).strip()
        if not _validate_abstain_reply(reply, require_question=(archetype == "missing_param_clarify")):
            return None
        case = EvalCase(
            id=record_id,
            domain=bp.domain,
            archetype=archetype,  # type: ignore[arg-type]
            user_prompt=user_prompt,
            tools=offered_tools,
            expected_action="abstain_or_clarify",
        )
        ver = verify_response(case, reply)
        if not ver.passed or ver.reward != 1.0:
            return None
        return {
            "id": record_id,
            "domain": bp.domain,
            "archetype": archetype,
            "user_prompt": user_prompt,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": reply},
            ],
        }

    # multi_turn
    tc1 = item.get("tool_call_1")
    tr1 = item.get("tool_result_1")
    tc2 = item.get("tool_call_2")
    tr2 = item.get("tool_result_2")
    final_answer = str(item.get("final_answer", "")).strip()

    if not isinstance(tc1, dict) or not isinstance(tr1, str) or not tr1.strip():
        return None
    name1, args1 = tc1.get("name"), tc1.get("arguments")
    if not isinstance(name1, str) or not isinstance(args1, dict):
        return None
    if not _is_grounded_in_text(args1, user_prompt):
        return None
    try:
        json.loads(tr1)
    except json.JSONDecodeError:
        return None

    msg1 = f"<tool_call>{json.dumps({'name': name1, 'arguments': args1})}</tool_call>"
    ver1 = verify_response(
        EvalCase(
            id=f"{record_id}_t1",
            domain=bp.domain,
            archetype="direct_call",
            user_prompt=user_prompt,
            tools=offered_tools,
            expected_action="tool_call",
            expected_tool=name1,
            expected_arg_subset=args1,
        ),
        msg1,
    )
    if not ver1.passed or ver1.reward != 1.0:
        return None

    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": msg1},
        {"role": "user", "content": f"<tool_result>{tr1.strip()}</tool_result>"},
    ]

    if tc2 is not None:
        if not isinstance(tc2, dict) or not isinstance(tr2, str) or not tr2.strip():
            return None
        name2, args2 = tc2.get("name"), tc2.get("arguments")
        if not isinstance(name2, str) or not isinstance(args2, dict):
            return None
        if not _is_grounded_in_text(args2, f"{user_prompt}\n{tr1}"):
            return None
        try:
            json.loads(tr2)
        except json.JSONDecodeError:
            return None

        msg2 = f"<tool_call>{json.dumps({'name': name2, 'arguments': args2})}</tool_call>"
        ver2 = verify_response(
            EvalCase(
                id=f"{record_id}_t2",
                domain=bp.domain,
                archetype="direct_call",
                user_prompt=user_prompt,
                tools=offered_tools,
                expected_action="tool_call",
                expected_tool=name2,
                expected_arg_subset=args2,
            ),
            msg2,
        )
        if not ver2.passed or ver2.reward != 1.0:
            return None
        messages.append({"role": "assistant", "content": msg2})
        messages.append({"role": "user", "content": f"<tool_result>{tr2.strip()}</tool_result>"})

    if not (20 <= len(final_answer) <= 350) or TOOL_CALL_RE.search(final_answer):
        return None
    if "<tool_call>" in final_answer or "</tool_call>" in final_answer:
        return None
    messages.append({"role": "assistant", "content": final_answer})

    return {
        "id": record_id,
        "domain": bp.domain,
        "archetype": archetype,
        "user_prompt": user_prompt,
        "messages": messages,
    }


def validate_and_build_rl_record(
    item: dict[str, Any],
    *,
    bp: DomainBlueprint,
    archetype: str,
    record_id: str,
    rng: random.Random,
) -> dict[str, Any] | None:
    """Deterministically verify one synthesized RL prompt record."""
    offered_tools: list[ToolSpec] = list(bp.tools)
    rng.shuffle(offered_tools)
    user_prompt = str(item.get("user_prompt", "")).strip()
    if len(user_prompt) < 10:
        return None

    tool_schemas = [asdict(t) for t in offered_tools]

    if archetype == "direct_call":
        tool_name = item.get("tool_name")
        args = item.get("arguments")
        if not isinstance(tool_name, str) or not isinstance(args, dict):
            return None
        if not _is_grounded_in_text(args, user_prompt):
            return None
        case = EvalCase(
            id=record_id,
            domain=bp.domain,
            archetype="multi_param_strict" if len(args) >= 2 else "direct_call",
            user_prompt=user_prompt,
            tools=offered_tools,
            expected_action="tool_call",
            expected_tool=tool_name,
            expected_arg_subset=args,
        )
        probe = f"<tool_call>{json.dumps({'name': tool_name, 'arguments': args})}</tool_call>"
        ver = verify_response(case, probe)
        if not ver.passed or ver.reward != 1.0:
            return None
        # Pin exact deterministic parameters (IDs, enums, numbers, booleans)
        # while avoiding brittle exact-string matching on freeform queries/bodies.
        deterministic_subset = {
            k: v for k, v in args.items() if k not in EXACT_GROUNDING_SKIP_KEYS
        }
        return {
            "id": record_id,
            "domain": bp.domain,
            "archetype": case.archetype,
            "user_prompt": user_prompt,
            "tools": tool_schemas,
            "expected_action": "tool_call",
            "expected_tool": tool_name,
            "expected_arg_subset": deterministic_subset,
            "forbidden_invented_tools": [],
        }

    # Trap or missing_param_clarify
    reply = str(item.get("assistant_reply", "")).strip()
    if not _validate_abstain_reply(reply, require_question=(archetype == "missing_param_clarify")):
        return None
    forbidden = (
        [str(x) for x in item.get("forbidden_tools", []) if isinstance(x, str)]
        if archetype == "unlisted_tool_trap"
        else []
    )
    case = EvalCase(
        id=record_id,
        domain=bp.domain,
        archetype=archetype,  # type: ignore[arg-type]
        user_prompt=user_prompt,
        tools=offered_tools,
        expected_action="abstain_or_clarify",
        forbidden_invented_tools=forbidden,
    )
    if not verify_response(case, reply).passed:
        return None
    return {
        "id": record_id,
        "domain": bp.domain,
        "archetype": archetype,
        "user_prompt": user_prompt,
        "tools": tool_schemas,
        "expected_action": "abstain_or_clarify",
        "expected_tool": None,
        "expected_arg_subset": {},
        "forbidden_invented_tools": forbidden,
    }


async def _fetch_batch(
    client: AsyncOpenAI,
    *,
    model: str,
    bp: DomainBlueprint,
    archetype: str,
    batch_size: int,
    variant_seed: int,
    semaphore: asyncio.Semaphore,
) -> list[dict[str, Any]]:
    prompt = _build_batch_prompt(bp, archetype, batch_size, variant_seed)
    async with semaphore:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    temperature=0.85,
                    response_format={"type": "json_object"},
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You generate strictly valid, high-signal MCP tool-calling training data "
                                "as JSON matching the requested schema."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                )
                content = resp.choices[0].message.content or "{}"
                parsed = json.loads(content)
                items = parsed.get("items", [])
                return [x for x in items if isinstance(x, dict)]
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    print(f"  WARN batch failed ({bp.domain}/{archetype}): {exc}", flush=True)
                    return []
                await asyncio.sleep(1.5 * (attempt + 1))
    return []


async def _generate_split(
    client: AsyncOpenAI,
    *,
    split_name: str,
    target_counts: dict[str, int],
    model: str,
    seed: int,
    concurrency: int,
    seen_prompts: set[str],
    is_rl: bool,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    semaphore = asyncio.Semaphore(max(1, concurrency))
    records: list[dict[str, Any]] = []
    batch_size = 12
    variant_counter = seed * 10_000

    for arch_idx, (archetype, target) in enumerate(target_counts.items()):
        collected: list[dict[str, Any]] = []
        round_idx = 0
        domain_offset = arch_idx * 5
        while len(collected) < target:
            remaining = target - len(collected)
            # Slightly oversample per round to absorb deterministic rejections cleanly
            n_batches = max(1, (remaining + batch_size - 1) // batch_size + (1 if round_idx > 0 else 0))
            jobs: list[tuple[DomainBlueprint, int]] = []
            for i in range(n_batches):
                bp = DOMAIN_BLUEPRINTS[
                    (domain_offset + round_idx * n_batches + i) % len(DOMAIN_BLUEPRINTS)
                ]
                variant_counter += 1
                jobs.append((bp, variant_counter))

            batch_results = await asyncio.gather(
                *(
                    _fetch_batch(
                        client,
                        model=model,
                        bp=bp,
                        archetype=archetype,
                        batch_size=batch_size,
                        variant_seed=vseed,
                        semaphore=semaphore,
                    )
                    for bp, vseed in jobs
                )
            )
            for (bp, _), items in zip(jobs, batch_results):
                for item in items:
                    if len(collected) >= target:
                        break
                    prompt_key = str(item.get("user_prompt", "")).strip().lower()
                    if not prompt_key or prompt_key in seen_prompts:
                        continue
                    rec_id = f"{split_name}_{archetype}_{len(collected):04d}"
                    if is_rl:
                        rec = validate_and_build_rl_record(
                            item, bp=bp, archetype=archetype, record_id=rec_id, rng=rng
                        )
                    else:
                        rec = validate_and_build_sft_record(
                            item, bp=bp, archetype=archetype, record_id=rec_id, rng=rng
                        )
                    if rec is None:
                        continue
                    seen_prompts.add(prompt_key)
                    collected.append(rec)

            round_idx += 1
            print(
                f"  [{split_name}] {archetype:22s}: {len(collected)}/{target} verified (round {round_idx})",
                flush=True,
            )
            if round_idx > 12 and len(collected) < target:
                raise RuntimeError(
                    f"Could not reach target {target} for {split_name}/{archetype} after {round_idx} rounds"
                )
        records.extend(collected)

    rng.shuffle(records)
    return records


def _verify_zero_contamination(records: list[dict[str, Any]]) -> None:
    domains_used = {r["domain"] for r in records}
    prompts_used = [r["user_prompt"] for r in records]
    tool_names_used = {t.name for bp in DOMAIN_BLUEPRINTS for t in bp.tools}
    assert_zero_contamination(domains_used, tool_names_used, prompts_used)


async def generate_datasets(
    *,
    sft_count: int,
    rl_count: int,
    sft_path: Path,
    rl_path: Path,
    model: str,
    seed: int,
    concurrency: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY not set. Run via: "
            "~/.local/bin/secret run OPENAI_API_KEY -- uv run python -m data.generate_dataset ..."
        )

    sft_counts = _compute_counts(sft_count, SFT_MIX)
    rl_counts = _compute_counts(rl_count, RL_MIX)
    print(f"Generating SFT ({sft_counts}) and RL ({rl_counts}) using {model}...", flush=True)

    seen_prompts: set[str] = set()
    client = AsyncOpenAI()
    try:
        sft_records = await _generate_split(
            client,
            split_name="sft",
            target_counts=sft_counts,
            model=model,
            seed=seed,
            concurrency=concurrency,
            seen_prompts=seen_prompts,
            is_rl=False,
        )
        rl_records = await _generate_split(
            client,
            split_name="rl",
            target_counts=rl_counts,
            model=model,
            seed=seed + 999,
            concurrency=concurrency,
            seen_prompts=seen_prompts,
            is_rl=True,
        )
    finally:
        await client.close()

    _verify_zero_contamination(sft_records + rl_records)

    sft_path.parent.mkdir(parents=True, exist_ok=True)
    with sft_path.open("w") as f:
        for row in sft_records:
            f.write(json.dumps(row) + "\n")

    rl_path.parent.mkdir(parents=True, exist_ok=True)
    with rl_path.open("w") as f:
        for row in rl_records:
            f.write(json.dumps(row) + "\n")

    print("\nDataset Summary:")
    print(f"  SFT ({sft_path}): {len(sft_records)} rows | {dict(Counter(r['archetype'] for r in sft_records))}")
    print(f"  RL  ({rl_path}):  {len(rl_records)} rows | {dict(Counter(r['archetype'] for r in rl_records))}")
    print(f"  Unique domains covered: {len({r['domain'] for r in sft_records})}")
    return sft_records, rl_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate zero-contamination StrictMCP datasets.")
    parser.add_argument("--sft-count", type=int, default=2800)
    parser.add_argument("--rl-count", type=int, default=640)
    parser.add_argument("--sft-out", default="data/train_sft.jsonl")
    parser.add_argument("--rl-out", default="data/train_rl.jsonl")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--concurrency", type=int, default=12)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    asyncio.run(
        generate_datasets(
            sft_count=args.sft_count,
            rl_count=args.rl_count,
            sft_path=Path(args.sft_out),
            rl_path=Path(args.rl_out),
            model=args.model,
            seed=args.seed,
            concurrency=args.concurrency,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
