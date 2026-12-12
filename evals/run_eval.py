"""Held-out StrictMCP benchmark runner for Tinker base models and checkpoints."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import tinker
from tinker_cookbook import checkpoint_utils
from tinker_cookbook.eval.evaluators import SamplingClientEvaluator
from tinker_cookbook.renderers import Message, Renderer, get_renderer, get_text_content
from tinker_cookbook.renderers.tml_v0 import TmlV0Renderer
from tinker_cookbook.tokenizer_utils import get_tokenizer

from evals.strict_mcp_bench import (
    EvalCase,
    build_system_prompt,
    get_held_out_cases,
    verify_response,
)

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini-Base"


@dataclass(frozen=True)
class CaseEvalRecord:
    case_id: str
    domain: str
    archetype: str
    expected_action: str
    passed: bool
    reward: float
    invented_tool: str | None
    called_tool: str | None
    error_reason: str | None
    output_tokens: int
    output_chars: int
    latency_ms: float
    termination: str
    response_text: str


@dataclass(frozen=True)
class EvalSummary:
    model_name: str
    checkpoint_path: str | None
    renderer_name: str
    effort: float | None
    total_cases: int
    passed_cases: int
    strict_pass_rate_pct: float
    unlisted_tool_hallucination_count: int
    unlisted_tool_hallucination_pct: float
    abstain_clarify_total: int
    abstain_clarify_passed: int
    clean_abstain_clarify_pct: float
    tool_call_total: int
    tool_call_passed: int
    tool_call_pass_pct: float
    avg_output_tokens: float
    median_latency_ms: float
    p95_latency_ms: float
    avg_reward: float
    by_domain: dict[str, dict[str, float | int]]
    by_archetype: dict[str, dict[str, float | int]]
    records: list[CaseEvalRecord]


def extract_response_text(message: Message) -> str:
    """Convert a parsed renderer Message into StrictMCP text for verification.

    For post-trained chat models that emit structured native ``tool_calls``
    (e.g., ``tml_v0``) instead of raw ``<tool_call>`` tags, normalize those
    tool calls into ``<tool_call>...</tool_call>`` blocks so the deterministic
    verifier catches both valid calls and unlisted-tool hallucinations.
    """
    text = get_text_content(message).strip()
    tool_calls = message.get("tool_calls") or []
    if not tool_calls:
        return text

    rendered_calls: list[str] = []
    for call in tool_calls:
        fn = call.function
        try:
            args_obj = json.loads(fn.arguments)
            payload = json.dumps({"name": fn.name, "arguments": args_obj})
        except (TypeError, json.JSONDecodeError):
            payload = f'{{"name": {json.dumps(fn.name)}, "arguments": {fn.arguments}}}'
        rendered_calls.append(f"<tool_call>{payload}</tool_call>")

    calls_block = "\n".join(rendered_calls)
    return f"{text}\n{calls_block}".strip() if text else calls_block


def _pct(numerator: int, denominator: int) -> float:
    return round((100.0 * numerator / denominator), 2) if denominator > 0 else 0.0


def _group_stats(
    records: list[CaseEvalRecord], key_fn: Any
) -> dict[str, dict[str, float | int]]:
    buckets: dict[str, list[CaseEvalRecord]] = {}
    for rec in records:
        buckets.setdefault(str(key_fn(rec)), []).append(rec)

    out: dict[str, dict[str, float | int]] = {}
    for k, items in sorted(buckets.items()):
        passed = sum(1 for r in items if r.passed)
        hallucinations = sum(1 for r in items if r.invented_tool is not None)
        out[k] = {
            "total": len(items),
            "passed": passed,
            "pass_rate_pct": _pct(passed, len(items)),
            "hallucinations": hallucinations,
            "avg_tokens": round(sum(r.output_tokens for r in items) / len(items), 1),
        }
    return out


def summarize_eval_records(
    records: list[CaseEvalRecord],
    *,
    model_name: str,
    checkpoint_path: str | None,
    renderer_name: str,
    effort: float | None,
) -> EvalSummary:
    total = len(records)
    passed = sum(1 for r in records if r.passed)
    hallucinated = sum(1 for r in records if r.invented_tool is not None)

    abstain_items = [r for r in records if r.expected_action == "abstain_or_clarify"]
    abstain_passed = sum(1 for r in abstain_items if r.passed)

    tool_items = [r for r in records if r.expected_action == "tool_call"]
    tool_passed = sum(1 for r in tool_items if r.passed)

    latencies = sorted(r.latency_ms for r in records)
    median_lat = statistics.median(latencies) if latencies else 0.0
    p95_idx = min(len(latencies) - 1, max(0, int(0.95 * len(latencies)) - 1))
    p95_lat = latencies[p95_idx] if latencies else 0.0

    avg_tokens = (sum(r.output_tokens for r in records) / total) if total > 0 else 0.0
    avg_reward = (sum(r.reward for r in records) / total) if total > 0 else 0.0

    return EvalSummary(
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        renderer_name=renderer_name,
        effort=effort,
        total_cases=total,
        passed_cases=passed,
        strict_pass_rate_pct=_pct(passed, total),
        unlisted_tool_hallucination_count=hallucinated,
        unlisted_tool_hallucination_pct=_pct(hallucinated, total),
        abstain_clarify_total=len(abstain_items),
        abstain_clarify_passed=abstain_passed,
        clean_abstain_clarify_pct=_pct(abstain_passed, len(abstain_items)),
        tool_call_total=len(tool_items),
        tool_call_passed=tool_passed,
        tool_call_pass_pct=_pct(tool_passed, len(tool_items)),
        avg_output_tokens=round(avg_tokens, 2),
        median_latency_ms=round(median_lat, 1),
        p95_latency_ms=round(p95_lat, 1),
        avg_reward=round(avg_reward, 4),
        by_domain=_group_stats(records, lambda r: r.domain),
        by_archetype=_group_stats(records, lambda r: r.archetype),
        records=records,
    )


def _build_prompt(renderer: Renderer, case: EvalCase, effort: float | None) -> tinker.ModelInput:
    messages: list[Message] = [
        {"role": "system", "content": build_system_prompt(case.tools)},
        {"role": "user", "content": case.user_prompt},
    ]
    if effort is not None and isinstance(renderer, TmlV0Renderer):
        return renderer.build_generation_prompt(messages, effort=effort)
    return renderer.build_generation_prompt(messages)


async def _eval_single_case(
    sampling_client: tinker.SamplingClient,
    renderer: Renderer,
    case: EvalCase,
    *,
    max_tokens: int,
    temperature: float,
    effort: float | None,
    semaphore: asyncio.Semaphore,
    timeout_s: float = 180.0,
    max_retries: int = 2,
    verbose: bool = False,
) -> CaseEvalRecord:
    prompt = _build_prompt(renderer, case, effort)
    stop = renderer.get_stop_sequences()
    async with semaphore:
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = await asyncio.wait_for(
                    sampling_client.sample(
                        prompt=prompt,
                        num_samples=1,
                        sampling_params=tinker.SamplingParams(
                            max_tokens=max_tokens,
                            temperature=temperature,
                            stop=stop,
                        ),
                    ),
                    timeout=timeout_s,
                )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < max_retries:
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                raise RuntimeError(
                    f"Eval failed on case {case.id} after {max_retries + 1} attempts: {exc}"
                ) from last_exc

    seq = resp.sequences[0]
    message, termination = renderer.parse_response(seq.tokens)
    response_text = extract_response_text(message)
    ver = verify_response(case, response_text)

    rec = CaseEvalRecord(
        case_id=case.id,
        domain=case.domain,
        archetype=case.archetype,
        expected_action=case.expected_action,
        passed=ver.passed,
        reward=ver.reward,
        invented_tool=ver.invented_tool,
        called_tool=ver.called_tool,
        error_reason=ver.error_reason,
        output_tokens=len(seq.tokens),
        output_chars=len(response_text),
        latency_ms=round(latency_ms, 1),
        termination=termination.value,
        response_text=response_text,
    )
    if verbose:
        status = "PASS" if rec.passed else f"FAIL({rec.error_reason})"
        print(
            f"  [{rec.case_id}] {status} | tok={rec.output_tokens} | {rec.latency_ms:.0f}ms",
            flush=True,
        )
    return rec


async def evaluate_sampling_client(
    sampling_client: tinker.SamplingClient,
    *,
    model_name: str,
    renderer_name: str,
    checkpoint_path: str | None = None,
    cases: list[EvalCase] | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    effort: float | None = None,
    concurrency: int = 1,
    timeout_s: float = 180.0,
    verbose: bool = False,
) -> EvalSummary:
    """Evaluate all StrictMCP held-out cases against a live Tinker SamplingClient."""
    eval_cases = cases if cases is not None else get_held_out_cases()
    tokenizer = get_tokenizer(model_name)
    renderer = get_renderer(renderer_name, tokenizer)
    semaphore = asyncio.Semaphore(max(1, concurrency))

    records = await asyncio.gather(
        *(
            _eval_single_case(
                sampling_client,
                renderer,
                case,
                max_tokens=max_tokens,
                temperature=temperature,
                effort=effort,
                semaphore=semaphore,
                timeout_s=timeout_s,
                verbose=verbose,
            )
            for case in eval_cases
        )
    )
    return summarize_eval_records(
        list(records),
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        renderer_name=renderer_name,
        effort=effort,
    )


class StrictMCPEvaluator(SamplingClientEvaluator):
    """Inline ``tinker_cookbook`` evaluator for held-out StrictMCP benchmark metrics."""

    def __init__(
        self,
        *,
        model_name: str,
        renderer_name: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        concurrency: int = 6,
    ):
        self.model_name = model_name
        self.renderer_name = renderer_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.concurrency = concurrency

    async def __call__(self, sampling_client: tinker.SamplingClient) -> dict[str, float]:
        summary = await evaluate_sampling_client(
            sampling_client,
            model_name=self.model_name,
            renderer_name=self.renderer_name,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            concurrency=self.concurrency,
        )
        return {
            "strict_mcp/pass_rate": summary.strict_pass_rate_pct,
            "strict_mcp/hallucination_rate": summary.unlisted_tool_hallucination_pct,
            "strict_mcp/abstain_clarify_rate": summary.clean_abstain_clarify_pct,
            "strict_mcp/tool_call_rate": summary.tool_call_pass_pct,
            "strict_mcp/avg_output_tokens": summary.avg_output_tokens,
            "strict_mcp/avg_reward": summary.avg_reward,
        }


async def run_cli_eval(
    *,
    model_name: str | None,
    checkpoint_path: str | None,
    renderer_name: str | None,
    effort: float | None,
    max_tokens: int,
    temperature: float,
    concurrency: int,
    timeout_s: float,
    base_url: str | None,
) -> EvalSummary:
    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError(
            "TINKER_API_KEY not set. Run via: "
            "~/.local/bin/secret run TINKER_API_KEY -- uv run python -m evals.run_eval ..."
        )

    with tinker.ServiceClient(base_url=base_url) as service_client:
        resolved_model = model_name
        if checkpoint_path is not None and resolved_model is None:
            rest = service_client.create_rest_client()
            weights_info = await rest.get_weights_info_by_tinker_path(checkpoint_path)
            resolved_model = weights_info.base_model

        if resolved_model is None:
            resolved_model = DEFAULT_MODEL

        resolved_renderer = await checkpoint_utils.resolve_renderer_name_from_checkpoint_or_default_async(
            model_name=resolved_model,
            explicit_renderer_name=renderer_name,
            load_checkpoint_path=checkpoint_path,
            base_url=base_url,
        )

        if checkpoint_path is not None:
            sampling_client = await service_client.create_sampling_client(
                model_path=checkpoint_path
            )
        else:
            sampling_client = await service_client.create_sampling_client(
                base_model=resolved_model
            )

        print(
            f"Evaluating {checkpoint_path or resolved_model} "
            f"(renderer={resolved_renderer}, concurrency={concurrency}, max_tokens={max_tokens})",
            flush=True,
        )
        return await evaluate_sampling_client(
            sampling_client,
            model_name=resolved_model,
            checkpoint_path=checkpoint_path,
            renderer_name=resolved_renderer,
            max_tokens=max_tokens,
            temperature=temperature,
            effort=effort,
            concurrency=concurrency,
            timeout_s=timeout_s,
            verbose=True,
        )


def print_summary(summary: EvalSummary) -> None:
    target = summary.checkpoint_path or summary.model_name
    print(f"\n=== StrictMCP Eval: {target} (renderer={summary.renderer_name}) ===")
    print(
        f"Strict Pass Rate:          {summary.strict_pass_rate_pct:.2f}% "
        f"({summary.passed_cases}/{summary.total_cases})"
    )
    print(
        f"Unlisted Tool Halluc.:     {summary.unlisted_tool_hallucination_pct:.2f}% "
        f"({summary.unlisted_tool_hallucination_count}/{summary.total_cases})"
    )
    print(
        f"Clean Abstain / Clarify:   {summary.clean_abstain_clarify_pct:.2f}% "
        f"({summary.abstain_clarify_passed}/{summary.abstain_clarify_total})"
    )
    print(
        f"Tool-Call Subset Pass:     {summary.tool_call_pass_pct:.2f}% "
        f"({summary.tool_call_passed}/{summary.tool_call_total})"
    )
    print(f"Avg Output Tokens:         {summary.avg_output_tokens:.2f}")
    print(
        f"Latency (median / p95):    {summary.median_latency_ms:.1f} ms / "
        f"{summary.p95_latency_ms:.1f} ms"
    )
    print(f"Avg Verifier Reward:       {summary.avg_reward:.4f}")

    print("\nBy Archetype:")
    for arch, stats in summary.by_archetype.items():
        print(
            f"  {arch:22s} {stats['pass_rate_pct']:6.2f}% "
            f"({stats['passed']}/{stats['total']}) | "
            f"halluc={stats['hallucinations']} | avg_tok={stats['avg_tokens']}"
        )

    failures = [r for r in summary.records if not r.passed]
    if failures:
        print(f"\nFailures ({len(failures)}):")
        for fail in failures:
            snippet = fail.response_text.replace("\n", " ")[:120]
            print(
                f"  - {fail.case_id} ({fail.archetype}): {fail.error_reason} "
                f"[tok={fail.output_tokens}, term={fail.termination}] -> {snippet!r}"
            )


def _default_output_path(model_name: str, checkpoint_path: str | None) -> Path:
    label = (checkpoint_path or model_name).replace("tinker://", "").replace("/", "__").replace(":", "_")
    return Path("runs") / "evals" / f"{label}.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run held-out StrictMCP benchmark on Tinker.")
    parser.add_argument("--model", default=None, help="Tinker model slug (e.g. thinkingmachines/Inkling-2-Mini-Base)")
    parser.add_argument("--checkpoint", default=None, help="Tinker checkpoint path (tinker://...)")
    parser.add_argument("--renderer", default=None, help="Override renderer name")
    parser.add_argument("--effort", type=float, default=None, help="Optional TmlV0 reasoning effort in [0, 1)")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max output tokens per sample")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument("--concurrency", type=int, default=1, help="Max concurrent sample requests")
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-request timeout seconds")
    parser.add_argument("--base-url", default=None, help="Optional Tinker service base URL")
    parser.add_argument("--output", default=None, help="Output JSON report path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = asyncio.run(
        run_cli_eval(
            model_name=args.model,
            checkpoint_path=args.checkpoint,
            renderer_name=args.renderer,
            effort=args.effort,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            concurrency=args.concurrency,
            timeout_s=args.timeout,
            base_url=args.base_url,
        )
    )
    print_summary(summary)

    out_path = Path(args.output) if args.output else _default_output_path(
        summary.model_name, summary.checkpoint_path
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(summary), indent=2) + "\n")
    print(f"\nSaved full eval report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
