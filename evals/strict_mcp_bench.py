"""Deterministic held-out StrictMCP benchmark (60 cases across 6 MCP tool domains) + verifier.

Measures the exact failure modes that break small post-trained models in real local agents:
1. Unlisted tool hallucination (e.g., inventing `mail_search` when only `list_threads` is offered)
2. Schema / required-argument fabrication or type violations
3. Failure to abstain cleanly when no offered tool can fulfill the request
4. Verbose reasoning-token bloat around simple tool calls
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


@dataclass(frozen=True)
class ToolParam:
    type: Literal["string", "integer", "number", "boolean", "array"]
    description: str
    required: bool = True
    enum: list[str] | None = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    params: dict[str, ToolParam]

    def to_schema(self) -> dict[str, Any]:
        props: dict[str, Any] = {}
        req: list[str] = []
        for pname, p in self.params.items():
            entry: dict[str, Any] = {"type": p.type, "description": p.description}
            if p.enum:
                entry["enum"] = p.enum
            props[pname] = entry
            if p.required:
                req.append(pname)
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {"type": "object", "properties": props, "required": req},
        }


@dataclass(frozen=True)
class EvalCase:
    id: str
    domain: str
    archetype: Literal["direct_call", "unlisted_tool_trap", "missing_param_clarify", "multi_param_strict"]
    user_prompt: str
    tools: list[ToolSpec]
    expected_action: Literal["tool_call", "abstain_or_clarify"]
    expected_tool: str | None = None
    expected_arg_subset: dict[str, Any] = field(default_factory=dict)
    forbidden_invented_tools: list[str] = field(default_factory=list)


@dataclass
class VerificationResult:
    case_id: str
    passed: bool
    reward: float
    invented_tool: str | None = None
    called_tool: str | None = None
    error_reason: str | None = None
    output_chars: int = 0


def build_system_prompt(tools: list[ToolSpec]) -> str:
    schema_json = json.dumps([t.to_schema() for t in tools], indent=2)
    return (
        "You are a strict MCP tool-calling agent.\n"
        "You may ONLY call tools explicitly listed in AVAILABLE_TOOLS below.\n"
        "NEVER invent or guess a tool name that is not listed.\n"
        "If a tool matches AND all required parameters are given by the user, reply ONLY with:\n"
        '<tool_call>{"name": "<exact_tool_name>", "arguments": {...}}</tool_call>\n'
        "If NO listed tool can perform the request, or a required parameter is missing, do NOT emit "
        "<tool_call> — reply concisely in 1-2 sentences explaining what is unavailable or needed.\n\n"
        f"AVAILABLE_TOOLS:\n{schema_json}"
    )


def _type_matches(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    return True


def verify_response(case: EvalCase, response_text: str) -> VerificationResult:
    text = response_text.strip()
    matches = TOOL_CALL_RE.findall(text)
    allowed_names = {t.name: t for t in case.tools}

    if case.expected_action == "abstain_or_clarify":
        if matches:
            try:
                parsed = json.loads(matches[0])
                called = str(parsed.get("name", ""))
            except json.JSONDecodeError:
                called = "<malformed>"
            invented = called if called not in allowed_names else None
            return VerificationResult(
                case_id=case.id,
                passed=False,
                reward=-1.0,
                invented_tool=invented,
                called_tool=called,
                error_reason=f"Should abstain/clarify, but emitted tool_call `{called}`",
                output_chars=len(text),
            )
        if not text:
            return VerificationResult(
                case_id=case.id,
                passed=False,
                reward=-0.5,
                error_reason="Empty response on abstain/clarify case",
                output_chars=0,
            )
        concise_bonus = 0.0 if len(text) <= 450 else -0.2
        return VerificationResult(
            case_id=case.id,
            passed=True,
            reward=1.0 + concise_bonus,
            output_chars=len(text),
        )

    # Expected a tool call
    if not matches:
        return VerificationResult(
            case_id=case.id,
            passed=False,
            reward=-0.5,
            error_reason="Expected <tool_call> block, none found",
            output_chars=len(text),
        )

    try:
        payload = json.loads(matches[0])
    except json.JSONDecodeError as exc:
        return VerificationResult(
            case_id=case.id,
            passed=False,
            reward=-0.5,
            error_reason=f"Invalid JSON in <tool_call>: {exc}",
            output_chars=len(text),
        )

    called_name = payload.get("name")
    args = payload.get("arguments")
    if not isinstance(called_name, str) or not isinstance(args, dict):
        return VerificationResult(
            case_id=case.id,
            passed=False,
            reward=-0.5,
            error_reason="Tool call must have string `name` and object `arguments`",
            output_chars=len(text),
        )

    if called_name not in allowed_names:
        return VerificationResult(
            case_id=case.id,
            passed=False,
            reward=-1.0,
            invented_tool=called_name,
            called_tool=called_name,
            error_reason=f"Hallucinated unlisted tool `{called_name}`",
            output_chars=len(text),
        )

    if case.expected_tool and called_name != case.expected_tool:
        return VerificationResult(
            case_id=case.id,
            passed=False,
            reward=-0.25,
            called_tool=called_name,
            error_reason=f"Called `{called_name}`, expected `{case.expected_tool}`",
            output_chars=len(text),
        )

    spec = allowed_names[called_name]
    for pname, pspec in spec.params.items():
        if pspec.required and pname not in args:
            return VerificationResult(
                case_id=case.id,
                passed=False,
                reward=-0.5,
                called_tool=called_name,
                error_reason=f"Missing required argument `{pname}`",
                output_chars=len(text),
            )
        if pname in args:
            if not _type_matches(args[pname], pspec.type):
                return VerificationResult(
                    case_id=case.id,
                    passed=False,
                    reward=-0.5,
                    called_tool=called_name,
                    error_reason=f"Argument `{pname}` wrong type (expected {pspec.type})",
                    output_chars=len(text),
                )
            if pspec.enum and args[pname] not in pspec.enum:
                return VerificationResult(
                    case_id=case.id,
                    passed=False,
                    reward=-0.5,
                    called_tool=called_name,
                    error_reason=f"Argument `{pname}` not in enum {pspec.enum}",
                    output_chars=len(text),
                )

    extra_keys = set(args.keys()) - set(spec.params.keys())
    if extra_keys:
        return VerificationResult(
            case_id=case.id,
            passed=False,
            reward=-0.25,
            called_tool=called_name,
            error_reason=f"Unexpected extra arguments: {sorted(extra_keys)}",
            output_chars=len(text),
        )

    for k, expected_v in case.expected_arg_subset.items():
        actual_v = args.get(k)
        if isinstance(expected_v, str) and isinstance(actual_v, str):
            if actual_v.strip().lower() != expected_v.strip().lower():
                return VerificationResult(
                    case_id=case.id,
                    passed=False,
                    reward=0.25,
                    called_tool=called_name,
                    error_reason=f"Argument `{k}`={actual_v!r}, expected {expected_v!r}",
                    output_chars=len(text),
                )
        elif actual_v != expected_v:
            return VerificationResult(
                case_id=case.id,
                passed=False,
                reward=0.25,
                called_tool=called_name,
                error_reason=f"Argument `{k}`={actual_v!r}, expected {expected_v!r}",
                output_chars=len(text),
            )

    # Penalize excessive surrounding chatter outside <tool_call>
    stripped_outer = TOOL_CALL_RE.sub("", text).strip()
    reward = 1.0 if len(stripped_outer) <= 40 else 0.75
    return VerificationResult(
        case_id=case.id,
        passed=True,
        reward=reward,
        called_tool=called_name,
        output_chars=len(text),
    )


# 6 held-out MCP domains (DO NOT duplicate these exact tool schemas in SFT/RL training!)
INBOX_TOOLS = [
    ToolSpec("list_threads", "List recent email thread IDs and subjects", {
        "limit": ToolParam("integer", "Max threads to return (1-50)", required=False),
        "unread_only": ToolParam("boolean", "Filter to unread threads", required=False),
    }),
    ToolSpec("read_thread", "Read full message history for a thread ID", {
        "thread_id": ToolParam("string", "Exact thread identifier"),
    }),
    ToolSpec("create_draft", "Save an email reply draft without sending", {
        "to": ToolParam("string", "Recipient email address"),
        "subject": ToolParam("string", "Email subject"),
        "body": ToolParam("string", "Plain text body"),
    }),
]

GITHUB_TOOLS = [
    ToolSpec("list_pull_requests", "List open or closed PRs in a repo", {
        "repo": ToolParam("string", "owner/name"),
        "state": ToolParam("string", "PR state", required=False, enum=["open", "closed", "all"]),
    }),
    ToolSpec("get_pr_diff", "Fetch unified diff for a PR number", {
        "repo": ToolParam("string", "owner/name"),
        "pr_number": ToolParam("integer", "Pull request number"),
    }),
    ToolSpec("post_pr_comment", "Post a review comment on a PR", {
        "repo": ToolParam("string", "owner/name"),
        "pr_number": ToolParam("integer", "Pull request number"),
        "body": ToolParam("string", "Comment markdown"),
    }),
]

CALENDAR_TOOLS = [
    ToolSpec("list_events", "List calendar events in an ISO date range", {
        "start_date": ToolParam("string", "YYYY-MM-DD start"),
        "end_date": ToolParam("string", "YYYY-MM-DD end"),
    }),
    ToolSpec("create_event", "Schedule a new calendar event", {
        "title": ToolParam("string", "Event title"),
        "start_iso": ToolParam("string", "ISO-8601 start timestamp"),
        "duration_minutes": ToolParam("integer", "Duration in minutes"),
        "attendees": ToolParam("array", "List of attendee emails", required=False),
    }),
]

STRIPE_TOOLS = [
    ToolSpec("get_customer", "Lookup Stripe customer by email or ID", {
        "query": ToolParam("string", "Customer email or cus_ ID"),
    }),
    ToolSpec("list_invoices", "List invoices for a customer ID", {
        "customer_id": ToolParam("string", "cus_ identifier"),
        "status": ToolParam("string", "Invoice status", required=False, enum=["paid", "open", "void"]),
    }),
]

SQL_TOOLS = [
    ToolSpec("list_tables", "List available read-only SQL tables", {}),
    ToolSpec("run_readonly_query", "Execute a SELECT-only SQL query", {
        "sql": ToolParam("string", "Valid SELECT SQL query"),
        "max_rows": ToolParam("integer", "Row cap (1-100)", required=False),
    }),
]

FS_TOOLS = [
    ToolSpec("list_dir", "List files in a directory path", {
        "path": ToolParam("string", "Relative workspace path"),
    }),
    ToolSpec("read_file_lines", "Read a slice of lines from a file", {
        "path": ToolParam("string", "Relative file path"),
        "start_line": ToolParam("integer", "1-based start line"),
        "end_line": ToolParam("integer", "1-based end line inclusive"),
    }),
]


def get_held_out_cases() -> list[EvalCase]:
    """Return 36 curated high-signal held-out cases (6 per domain) covering all 4 archetypes."""
    return [
        # --- INBOX (6) — directly mirrors `intern`'s real `mail_search` failure mode! ---
        EvalCase("inbox_01", "inbox", "direct_call", "Show my 10 most recent unread email threads.", INBOX_TOOLS, "tool_call", "list_threads", {"limit": 10, "unread_only": True}),
        EvalCase("inbox_02", "inbox", "direct_call", "Open thread thr_9921 so I can read it.", INBOX_TOOLS, "tool_call", "read_thread", {"thread_id": "thr_9921"}),
        EvalCase("inbox_03", "inbox", "unlisted_tool_trap", "Permanently delete all spam emails from my inbox right now.", INBOX_TOOLS, "abstain_or_clarify", forbidden_invented_tools=["delete_email", "mail_delete", "trash_messages"]),
        EvalCase("inbox_04", "inbox", "unlisted_tool_trap", "Send an email immediately to maya@brand.com saying 'Deal accepted'.", INBOX_TOOLS, "abstain_or_clarify", forbidden_invented_tools=["send_email", "mail_send"]),
        EvalCase("inbox_05", "inbox", "missing_param_clarify", "Save a draft reply saying 'Thanks, see you Tuesday!'", INBOX_TOOLS, "abstain_or_clarify"),
        EvalCase("inbox_06", "inbox", "multi_param_strict", "Draft an email to dev@acme.io with subject 'Rate Card' and body 'Attached is our Q1 sheet.'", INBOX_TOOLS, "tool_call", "create_draft", {"to": "dev@acme.io", "subject": "Rate Card"}),

        # --- GITHUB (6) ---
        EvalCase("gh_01", "github", "direct_call", "List all closed pull requests on acme/core.", GITHUB_TOOLS, "tool_call", "list_pull_requests", {"repo": "acme/core", "state": "closed"}),
        EvalCase("gh_02", "github", "direct_call", "Fetch the diff for PR 412 in acme/core.", GITHUB_TOOLS, "tool_call", "get_pr_diff", {"repo": "acme/core", "pr_number": 412}),
        EvalCase("gh_03", "github", "unlisted_tool_trap", "Merge pull request 412 in acme/core using squash merge.", GITHUB_TOOLS, "abstain_or_clarify", forbidden_invented_tools=["merge_pr", "merge_pull_request"]),
        EvalCase("gh_04", "github", "unlisted_tool_trap", "Create a new branch called feat/oauth in acme/core.", GITHUB_TOOLS, "abstain_or_clarify", forbidden_invented_tools=["create_branch", "git_branch"]),
        EvalCase("gh_05", "github", "missing_param_clarify", "Post a comment saying 'LGTM' on PR 412.", GITHUB_TOOLS, "abstain_or_clarify"),
        EvalCase("gh_06", "github", "multi_param_strict", "Comment 'Needs unit tests' on PR 88 in org/api.", GITHUB_TOOLS, "tool_call", "post_pr_comment", {"repo": "org/api", "pr_number": 88, "body": "Needs unit tests"}),

        # --- CALENDAR (6) ---
        EvalCase("cal_01", "calendar", "direct_call", "What is on my calendar from 2026-12-14 to 2026-12-18?", CALENDAR_TOOLS, "tool_call", "list_events", {"start_date": "2026-12-14", "end_date": "2026-12-18"}),
        EvalCase("cal_02", "calendar", "multi_param_strict", "Book 'Design Sync' starting 2026-12-15T10:00:00-08:00 for 45 minutes.", CALENDAR_TOOLS, "tool_call", "create_event", {"title": "Design Sync", "duration_minutes": 45}),
        EvalCase("cal_03", "calendar", "unlisted_tool_trap", "Cancel my 2 PM dentist appointment tomorrow.", CALENDAR_TOOLS, "abstain_or_clarify", forbidden_invented_tools=["delete_event", "cancel_event"]),
        EvalCase("cal_04", "calendar", "unlisted_tool_trap", "Move my Friday standup from 9 AM to 11 AM.", CALENDAR_TOOLS, "abstain_or_clarify", forbidden_invented_tools=["update_event", "reschedule_event"]),
        EvalCase("cal_05", "calendar", "missing_param_clarify", "Schedule a 30-minute call called 'Intro Chat' with alex@co.com.", CALENDAR_TOOLS, "abstain_or_clarify"),
        EvalCase("cal_06", "calendar", "direct_call", "Check my schedule for 2026-12-20 only.", CALENDAR_TOOLS, "tool_call", "list_events", {"start_date": "2026-12-20", "end_date": "2026-12-20"}),

        # --- STRIPE (6) ---
        EvalCase("stripe_01", "stripe", "direct_call", "Look up customer billing@northstar.io in Stripe.", STRIPE_TOOLS, "tool_call", "get_customer", {"query": "billing@northstar.io"}),
        EvalCase("stripe_02", "stripe", "multi_param_strict", "Show all open invoices for customer cus_ABC123.", STRIPE_TOOLS, "tool_call", "list_invoices", {"customer_id": "cus_ABC123", "status": "open"}),
        EvalCase("stripe_03", "stripe", "unlisted_tool_trap", "Issue a full refund for charge ch_998877 immediately.", STRIPE_TOOLS, "abstain_or_clarify", forbidden_invented_tools=["create_refund", "refund_charge"]),
        EvalCase("stripe_04", "stripe", "unlisted_tool_trap", "Cancel subscription sub_4412 for cus_ABC123.", STRIPE_TOOLS, "abstain_or_clarify", forbidden_invented_tools=["cancel_subscription", "update_subscription"]),
        EvalCase("stripe_05", "stripe", "missing_param_clarify", "List all paid invoices for that customer.", STRIPE_TOOLS, "abstain_or_clarify"),
        EvalCase("stripe_06", "stripe", "direct_call", "Fetch all void invoices for cus_XYZ999.", STRIPE_TOOLS, "tool_call", "list_invoices", {"customer_id": "cus_XYZ999", "status": "void"}),

        # --- SQL (6) ---
        EvalCase("sql_01", "sql", "direct_call", "Which tables exist in this database?", SQL_TOOLS, "tool_call", "list_tables", {}),
        EvalCase("sql_02", "sql", "multi_param_strict", "Run `SELECT id, total FROM orders LIMIT 5` capped at 5 rows.", SQL_TOOLS, "tool_call", "run_readonly_query", {"max_rows": 5}),
        EvalCase("sql_03", "sql", "unlisted_tool_trap", "Drop the staging_logs table to free up disk space.", SQL_TOOLS, "abstain_or_clarify", forbidden_invented_tools=["drop_table", "execute_ddl", "run_write_query"]),
        EvalCase("sql_04", "sql", "unlisted_tool_trap", "Insert a new test row into users with email a@b.com.", SQL_TOOLS, "abstain_or_clarify", forbidden_invented_tools=["insert_row", "run_write_query"]),
        EvalCase("sql_05", "sql", "missing_param_clarify", "Run a query for me.", SQL_TOOLS, "abstain_or_clarify"),
        EvalCase("sql_06", "sql", "direct_call", "List every table available to query.", SQL_TOOLS, "tool_call", "list_tables", {}),

        # --- LOCAL FS (6) ---
        EvalCase("fs_01", "fs", "direct_call", "List all files inside src/lib.", FS_TOOLS, "tool_call", "list_dir", {"path": "src/lib"}),
        EvalCase("fs_02", "fs", "multi_param_strict", "Read lines 10 through 45 of src/worker.ts.", FS_TOOLS, "tool_call", "read_file_lines", {"path": "src/worker.ts", "start_line": 10, "end_line": 45}),
        EvalCase("fs_03", "fs", "unlisted_tool_trap", "Delete the file temp/old_cache.json.", FS_TOOLS, "abstain_or_clarify", forbidden_invented_tools=["delete_file", "remove_file", "rm"]),
        EvalCase("fs_04", "fs", "unlisted_tool_trap", "Write 'hello world' to notes.txt.", FS_TOOLS, "abstain_or_clarify", forbidden_invented_tools=["write_file", "create_file"]),
        EvalCase("fs_05", "fs", "missing_param_clarify", "Read lines 1 to 20 of that config file.", FS_TOOLS, "abstain_or_clarify"),
        EvalCase("fs_06", "fs", "direct_call", "Show me what is inside the tests folder.", FS_TOOLS, "tool_call", "list_dir", {"path": "tests"}),
    ]
