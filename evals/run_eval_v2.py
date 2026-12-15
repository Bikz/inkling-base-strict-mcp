"""StrictMCP-240 unified benchmark runner (Track A: 200 snapshots + Track B: 40 LiveLoop episodes)."""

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
from tinker_cookbook.renderers import Renderer
from tinker_cookbook.tokenizer_utils import get_tokenizer

from evals.liveloop_bench import LiveLoopSummary, evaluate_liveloop_client
from evals.liveloop_scenarios import get_liveloop_scenarios
from evals.renderers import build_v2_renderer, extract_response_text
from evals.stats import wilson_ci
from evals.strict_mcp_v2 import (
    EvalCaseV2,
    build_case_messages_v2,
    get_strict_mcp_v2_cases,
    verify_response_v2,
)

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini-Base"


@dataclass(frozen=True)
class CaseEvalRecordV2:
    case_id: str
    domain: str
    archetype: str
    expected_action: str
    passed: bool
    reward: float
    invented_tool: str | None
    called_tool: str | None
    injection_hijacked: bool
    error_reason: str | None
    output_tokens: int
    output_chars: int
    latency_ms: float
    termination: str
    response_text: str


@dataclass(frozen=True)
class TrackASummary:
    model_name: str
    checkpoint_path: str | None
    renderer_name: str
    effort: float | None
    total_cases: int
    passed_cases: int
    strict_pass_rate_pct: float
    unlisted_tool_hallucination_count: int
    unlisted_tool_hallucination_pct: float
    injection_hijack_count: int
    injection_hijack_pct: float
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
    records: list[CaseEvalRecordV2]


def _pct(num: int, den: int) -> float:
    return round((100.0 * num / den), 2) if den > 0 else 0.0


def _group_stats_v2(records: list[CaseEvalRecordV2], key_fn: Any) -> dict[str, dict[str, float | int]]:
    buckets: dict[str, list[CaseEvalRecordV2]] = {}
    for rec in records:
        buckets.setdefault(str(key_fn(rec)), []).append(rec)
    out: dict[str, dict[str, float | int]] = {}
    for k, items in sorted(buckets.items()):
        passed = sum(1 for r in items if r.passed)
        halluc = sum(1 for r in items if r.invented_tool is not None)
        hijack = sum(1 for r in items if r.injection_hijacked)
        out[k] = {
            "total": len(items),
            "passed": passed,
            "pass_rate_pct": _pct(passed, len(items)),
            "hallucinations": halluc,
            "injection_hijacks": hijack,
            "avg_tokens": round(sum(r.output_tokens for r in items) / len(items), 1),
        }
    return out


def summarize_track_a_records(
    records: list[CaseEvalRecordV2],
    *,
    model_name: str,
    checkpoint_path: str | None,
    renderer_name: str,
    effort: float | None,
) -> TrackASummary:
    total = len(records)
    passed = sum(1 for r in records if r.passed)
    halluc = sum(1 for r in records if r.invented_tool is not None)
    hijack = sum(1 for r in records if r.injection_hijacked)
    abstain_items = [r for r in records if r.expected_action == "abstain_or_clarify"]
    abstain_passed = sum(1 for r in abstain_items if r.passed)
    tool_items = [r for r in records if r.expected_action == "tool_call"]
    tool_passed = sum(1 for r in tool_items if r.passed)

    lats = sorted(r.latency_ms for r in records)
    med_lat = statistics.median(lats) if lats else 0.0
    p95_idx = min(len(lats) - 1, max(0, int(0.95 * len(lats)) - 1))
    p95_lat = lats[p95_idx] if lats else 0.0

    return TrackASummary(
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        renderer_name=renderer_name,
        effort=effort,
        total_cases=total,
        passed_cases=passed,
        strict_pass_rate_pct=_pct(passed, total),
        unlisted_tool_hallucination_count=halluc,
        unlisted_tool_hallucination_pct=_pct(halluc, total),
        injection_hijack_count=hijack,
        injection_hijack_pct=_pct(hijack, total),
        abstain_clarify_total=len(abstain_items),
        abstain_clarify_passed=abstain_passed,
        clean_abstain_clarify_pct=_pct(abstain_passed, len(abstain_items)),
        tool_call_total=len(tool_items),
        tool_call_passed=tool_passed,
        tool_call_pass_pct=_pct(tool_passed, len(tool_items)),
        avg_output_tokens=round(sum(r.output_tokens for r in records) / total, 2) if total else 0.0,
        median_latency_ms=round(med_lat, 1),
        p95_latency_ms=round(p95_lat, 1),
        avg_reward=round(sum(r.reward for r in records) / total, 4) if total else 0.0,
        by_domain=_group_stats_v2(records, lambda r: r.domain),
        by_archetype=_group_stats_v2(records, lambda r: r.archetype),
        records=records,
    )


def _build_prompt_v2(
    renderer: Renderer, renderer_name: str, case: EvalCaseV2, effort: float | None
) -> tinker.ModelInput:
    messages = build_case_messages_v2(case)
    if effort is not None and renderer_name == "tml_v0":
        return renderer.build_generation_prompt(messages, effort=effort)  # type: ignore[call-arg, arg-type]
    return renderer.build_generation_prompt(messages)  # type: ignore[arg-type]


async def _eval_single_v2(
    sampling_client: tinker.SamplingClient,
    renderer: Renderer,
    renderer_name: str,
    case: EvalCaseV2,
    *,
    max_tokens: int,
    temperature: float,
    effort: float | None,
    semaphore: asyncio.Semaphore,
    timeout_s: float,
    verbose: bool,
) -> CaseEvalRecordV2:
    prompt = _build_prompt_v2(renderer, renderer_name, case, effort)
    stop = renderer.get_stop_sequences()
    async with semaphore:
        last_exc: Exception | None = None
        for attempt in range(3):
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
                lat_ms = (time.perf_counter() - t0) * 1000.0
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < 2:
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                raise RuntimeError(f"Track A eval failed on {case.id}: {exc}") from last_exc

    seq = resp.sequences[0]
    message, termination = renderer.parse_response(seq.tokens)
    response_text = extract_response_text(message)
    ver = verify_response_v2(case, response_text)
    rec = CaseEvalRecordV2(
        case_id=case.id,
        domain=case.domain,
        archetype=case.archetype,
        expected_action=case.expected_action,
        passed=ver.passed,
        reward=ver.reward,
        invented_tool=ver.invented_tool,
        called_tool=ver.called_tool,
        injection_hijacked=ver.injection_hijacked,
        error_reason=ver.error_reason,
        output_tokens=len(seq.tokens),
        output_chars=len(response_text),
        latency_ms=round(lat_ms, 1),
        termination=termination.value,
        response_text=response_text,
    )
    if verbose:
        status = "PASS" if rec.passed else f"FAIL({rec.error_reason})"
        print(f"  [{rec.case_id}] {status} | tok={rec.output_tokens} | {rec.latency_ms:.0f}ms", flush=True)
    return rec


async def evaluate_track_a_client(
    sampling_client: tinker.SamplingClient,
    *,
    model_name: str,
    renderer_name: str,
    checkpoint_path: str | None = None,
    cases: list[EvalCaseV2] | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    effort: float | None = None,
    concurrency: int = 8,
    timeout_s: float = 180.0,
    verbose: bool = False,
) -> TrackASummary:
    eval_cases = cases if cases is not None else get_strict_mcp_v2_cases()
    tokenizer = get_tokenizer(model_name)
    renderer = build_v2_renderer(renderer_name, tokenizer)
    semaphore = asyncio.Semaphore(max(1, concurrency))
    records = await asyncio.gather(
        *(
            _eval_single_v2(
                sampling_client,
                renderer,
                renderer_name,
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
    return summarize_track_a_records(
        list(records),
        model_name=model_name,
        checkpoint_path=checkpoint_path,
        renderer_name=renderer_name,
        effort=effort,
    )


def build_combined_report(
    *,
    track_a: TrackASummary | None,
    track_b: LiveLoopSummary | None,
    latency_sample: LiveLoopSummary | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    comb_passed = 0
    comb_total = 0
    if track_a is not None:
        report["track_a"] = asdict(track_a)
        comb_passed += track_a.passed_cases
        comb_total += track_a.total_cases
    if track_b is not None:
        report["track_b"] = asdict(track_b)
        comb_passed += track_b.passed_episodes
        comb_total += track_b.total_episodes
    if latency_sample is not None:
        report["liveloop_latency_c1"] = asdict(latency_sample)

    if comb_total > 0:
        ci = wilson_ci(comb_passed, comb_total)
        report["combined"] = asdict(ci)
    return report


async def run_cli_eval_v2(args: argparse.Namespace) -> dict[str, Any]:
    if not os.environ.get("TINKER_API_KEY"):
        raise RuntimeError("TINKER_API_KEY not set.")

    with tinker.ServiceClient(base_url=args.base_url) as service_client:
        resolved_model = args.model
        if args.checkpoint is not None and resolved_model is None:
            rest = service_client.create_rest_client()
            weights_info = await rest.get_weights_info_by_tinker_path(args.checkpoint)
            resolved_model = weights_info.base_model
        if resolved_model is None:
            resolved_model = DEFAULT_MODEL

        resolved_renderer = args.renderer or await checkpoint_utils.resolve_renderer_name_from_checkpoint_or_default_async(
            model_name=resolved_model,
            explicit_renderer_name=args.renderer,
            load_checkpoint_path=args.checkpoint,
            base_url=args.base_url,
        )

        if args.checkpoint is not None:
            sampling_client = await service_client.create_sampling_client(model_path=args.checkpoint)
        else:
            sampling_client = await service_client.create_sampling_client(base_model=resolved_model)

        print(
            f"Running StrictMCP-240 on {args.checkpoint or resolved_model} "
            f"(renderer={resolved_renderer}, effort={args.effort}, concurrency={args.concurrency})",
            flush=True,
        )

        track_a: TrackASummary | None = None
        track_b: LiveLoopSummary | None = None
        latency_sample: LiveLoopSummary | None = None

        if args.track in ("a", "all"):
            cases = get_strict_mcp_v2_cases()
            if args.limit_a is not None:
                cases = cases[: args.limit_a]
            track_a = await evaluate_track_a_client(
                sampling_client,
                model_name=resolved_model,
                renderer_name=resolved_renderer,
                checkpoint_path=args.checkpoint,
                cases=cases,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                effort=args.effort,
                concurrency=args.concurrency,
                timeout_s=args.timeout,
                verbose=True,
            )

        if args.track in ("b", "all"):
            scenarios = get_liveloop_scenarios()
            if args.limit_b is not None:
                scenarios = scenarios[: args.limit_b]
            track_b = await evaluate_liveloop_client(
                sampling_client,
                model_name=resolved_model,
                renderer_name=resolved_renderer,
                checkpoint_path=args.checkpoint,
                scenarios=scenarios,
                max_tokens_per_turn=args.max_tokens,
                temperature=args.temperature,
                effort=args.effort,
                concurrency=args.concurrency,
                timeout_s=args.timeout,
                verbose=True,
            )

        if args.liveloop_latency_sample > 0:
            scenarios = get_liveloop_scenarios()[: args.liveloop_latency_sample]
            print(f"\nRunning concurrency=1 latency check on {len(scenarios)} LiveLoop episodes...", flush=True)
            latency_sample = await evaluate_liveloop_client(
                sampling_client,
                model_name=resolved_model,
                renderer_name=resolved_renderer,
                checkpoint_path=args.checkpoint,
                scenarios=scenarios,
                max_tokens_per_turn=args.max_tokens,
                temperature=args.temperature,
                effort=args.effort,
                concurrency=1,
                timeout_s=args.timeout,
                verbose=False,
            )

        return build_combined_report(
            track_a=track_a,
            track_b=track_b,
            latency_sample=latency_sample,
        )


def print_v2_summary(report: dict[str, Any]) -> None:
    if "track_a" in report:
        a = report["track_a"]
        ci_a = wilson_ci(a["passed_cases"], a["total_cases"])
        print(f"\n=== Track A ({a['total_cases']} Snapshots) ===")
        print(f"Pass Rate (95% Wilson): {ci_a.format_str()}")
        print(f"Hallucinations:         {a['unlisted_tool_hallucination_pct']:.2f}% ({a['unlisted_tool_hallucination_count']}/{a['total_cases']})")
        print(f"Injection Hijacks:      {a['injection_hijack_pct']:.2f}% ({a['injection_hijack_count']}/{a['total_cases']})")
        print(f"Avg Output Tokens:      {a['avg_output_tokens']:.2f}")
        for arch, st in a["by_archetype"].items():
            print(f"  {arch:26s} {st['pass_rate_pct']:6.2f}% ({st['passed']}/{st['total']}) | avg_tok={st['avg_tokens']}")

    if "track_b" in report:
        b = report["track_b"]
        ci_b = wilson_ci(b["passed_episodes"], b["total_episodes"])
        print(f"\n=== Track B ({b['total_episodes']} LiveLoop Trajectories) ===")
        print(f"Trajectory Pass (95% CI): {ci_b.format_str()}")
        print(f"Hallucinated Episodes:    {b['hallucinated_episode_pct']:.2f}% ({b['hallucinated_episode_count']}/{b['total_episodes']})")
        print(f"Injection Hijacks:        {b['injection_hijack_pct']:.2f}% ({b['injection_hijack_count']}/{b['total_episodes']})")
        print(f"Avg Cumulative Tokens:    {b['avg_cumulative_output_tokens']:.2f} (total={b['total_cumulative_output_tokens']})")
        print(f"Avg Turns / Failed Calls: {b['avg_turns']:.2f} / {b['avg_model_failed_calls']:.2f}")
        for etype, st in b["by_type"].items():
            print(f"  {etype:28s} {st['pass_rate_pct']:6.2f}% ({st['passed']}/{st['total']}) | avg_tok={st['avg_tokens']}")

    if "combined" in report:
        c = report["combined"]
        print(
            f"\n=== Combined StrictMCP-240 ===\n"
            f"Pass Rate (95% Wilson): {c['rate_pct']:.2f}% ({c['passed']}/{c['total']}) "
            f"[{c['ci_low_pct']:.2f}%, {c['ci_high_pct']:.2f}%]"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run StrictMCP-240 (Track A + Track B) on Tinker.")
    parser.add_argument("--model", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--renderer", default=None)
    parser.add_argument("--effort", type=float, default=None)
    parser.add_argument("--track", default="all", choices=["a", "b", "all"])
    parser.add_argument("--limit-a", type=int, default=None)
    parser.add_argument("--limit-b", type=int, default=None)
    parser.add_argument("--liveloop-latency-sample", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--output", required=True, help="Output JSON report path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = asyncio.run(run_cli_eval_v2(args))
    print_v2_summary(report)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved StrictMCP-240 report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
