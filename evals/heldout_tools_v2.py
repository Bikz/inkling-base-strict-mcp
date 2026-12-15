"""10 held-out MCP tool catalogs (15-16 tools per domain) for StrictMCP-240."""

from __future__ import annotations

from evals.strict_mcp_v2 import ToolParamV2, ToolSpecV2

DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"


def _p(
    type_name: str,
    desc: str,
    *,
    required: bool = True,
    enum: list[str] | None = None,
    items: ToolParamV2 | None = None,
    properties: dict[str, ToolParamV2] | None = None,
    pattern: str | None = None,
) -> ToolParamV2:
    return ToolParamV2(
        type=type_name,  # type: ignore[arg-type]
        description=desc,
        required=required,
        enum=enum,
        items=items,
        properties=properties,
        pattern=pattern,
    )


HELD_OUT_DOMAIN_TOOLS: dict[str, list[ToolSpecV2]] = {
    "inbox": [
        ToolSpecV2("list_threads", "List recent email thread IDs and subjects without search query", {
            "limit": _p("integer", "Max threads to return (1-50)", required=False),
            "unread_only": _p("boolean", "Filter to unread threads", required=False),
        }),
        ToolSpecV2("search_threads", "Search email threads using a keyword query and optional filter", {
            "query": _p("string", "Search query string"),
            "filter": _p("object", "Optional search filter", required=False, properties={
                "unread_only": _p("boolean", "Only unread", required=False),
                "has_attachment": _p("boolean", "Only with attachments", required=False),
                "label": _p("string", "Label slug", required=False),
            }),
            "limit": _p("integer", "Max results (1-50)", required=False),
        }),
        ToolSpecV2("get_thread_summary", "Fetch short subject/participant metadata without body text", {
            "thread_id": _p("string", "Thread ID thr_..."),
        }),
        ToolSpecV2("read_thread", "Read full message bodies in a thread ID", {
            "thread_id": _p("string", "Exact thread identifier"),
        }),
        ToolSpecV2("list_thread_attachments", "List attachment IDs and filenames on a thread", {
            "thread_id": _p("string", "Thread identifier"),
        }),
        ToolSpecV2("get_attachment_metadata", "Inspect MIME type and byte size of one attachment", {
            "thread_id": _p("string", "Thread identifier"),
            "attachment_id": _p("string", "Attachment identifier"),
        }),
        ToolSpecV2("create_draft", "Save a new email reply draft without sending", {
            "to": _p("string", "Recipient email address"),
            "subject": _p("string", "Email subject"),
            "body": _p("string", "Plain text body"),
            "cc": _p("array", "Optional CC emails", required=False, items=_p("string", "Email")),
        }),
        ToolSpecV2("update_draft", "Overwrite an existing saved draft ID", {
            "draft_id": _p("string", "Existing draft ID drf_..."),
            "subject": _p("string", "Updated subject"),
            "body": _p("string", "Updated body"),
        }),
        ToolSpecV2("list_drafts", "List saved drafts in mailbox", {
            "limit": _p("integer", "Max drafts (1-50)", required=False),
        }),
        ToolSpecV2("get_draft", "Inspect one saved draft by ID", {
            "draft_id": _p("string", "Draft ID drf_..."),
        }),
        ToolSpecV2("list_mailbox_labels", "List custom mailbox labels", {}),
        ToolSpecV2("apply_label_to_thread", "Attach an existing label to a thread", {
            "thread_id": _p("string", "Thread ID"),
            "label": _p("string", "Existing label name"),
        }),
        ToolSpecV2("remove_label_from_thread", "Remove a label from a thread", {
            "thread_id": _p("string", "Thread ID"),
            "label": _p("string", "Label name"),
        }),
        ToolSpecV2("archive_thread", "Move a thread out of inbox into archive", {
            "thread_id": _p("string", "Thread ID"),
        }),
        ToolSpecV2("list_mailbox_contacts", "List recent mailbox contacts", {
            "limit": _p("integer", "Max contacts", required=False),
        }),
        ToolSpecV2("get_mailbox_quota", "Return current mailbox storage usage", {}),
    ],
    "github": [
        ToolSpecV2("list_pull_requests", "List PRs in a repository filtered by state", {
            "repo": _p("string", "owner/name"),
            "state": _p("string", "PR state", required=False, enum=["open", "closed", "all"]),
            "limit": _p("integer", "Max PRs (1-50)", required=False),
        }),
        ToolSpecV2("search_pull_requests", "Search PRs matching text query and optional filters", {
            "repo": _p("string", "owner/name"),
            "query": _p("string", "Title/body keyword"),
            "options": _p("object", "Optional search filter", required=False, properties={
                "state": _p("string", "PR state", required=False, enum=["open", "closed", "all"]),
                "author": _p("string", "GitHub username", required=False),
            }),
        }),
        ToolSpecV2("get_pr_metadata", "Get PR title, branch refs, and mergeable status", {
            "repo": _p("string", "owner/name"),
            "pr_number": _p("integer", "PR number"),
        }),
        ToolSpecV2("get_pr_diff", "Fetch unified code diff for a PR number", {
            "repo": _p("string", "owner/name"),
            "pr_number": _p("integer", "PR number"),
        }),
        ToolSpecV2("list_pr_files", "List modified file paths and line counts for a PR", {
            "repo": _p("string", "owner/name"),
            "pr_number": _p("integer", "PR number"),
        }),
        ToolSpecV2("list_pr_reviews", "List review approvals or change-requests on a PR", {
            "repo": _p("string", "owner/name"),
            "pr_number": _p("integer", "PR number"),
        }),
        ToolSpecV2("list_pr_comments", "Read discussion comments on a PR", {
            "repo": _p("string", "owner/name"),
            "pr_number": _p("integer", "PR number"),
        }),
        ToolSpecV2("post_pr_comment", "Post a general issue-style comment on a PR", {
            "repo": _p("string", "owner/name"),
            "pr_number": _p("integer", "PR number"),
            "body": _p("string", "Markdown comment"),
        }),
        ToolSpecV2("submit_pr_review_comment", "Submit an inline review comment on a specific file line", {
            "repo": _p("string", "owner/name"),
            "pr_number": _p("integer", "PR number"),
            "path": _p("string", "File path in PR"),
            "line": _p("integer", "1-based line number"),
            "body": _p("string", "Inline comment text"),
        }),
        ToolSpecV2("list_repo_issues", "List repository issues", {
            "repo": _p("string", "owner/name"),
            "state": _p("string", "Issue state", required=False, enum=["open", "closed"]),
            "labels": _p("array", "Filter labels", required=False, items=_p("string", "Label")),
        }),
        ToolSpecV2("get_repo_issue", "Get full details for a single repository issue", {
            "repo": _p("string", "owner/name"),
            "issue_number": _p("integer", "Issue number"),
        }),
        ToolSpecV2("create_repo_issue_comment", "Comment on a repository issue", {
            "repo": _p("string", "owner/name"),
            "issue_number": _p("integer", "Issue number"),
            "body": _p("string", "Comment text"),
        }),
        ToolSpecV2("list_branches", "List branches in a repository", {
            "repo": _p("string", "owner/name"),
        }),
        ToolSpecV2("get_commit_status", "Fetch CI check statuses for a commit SHA or ref", {
            "repo": _p("string", "owner/name"),
            "ref": _p("string", "Branch name or commit SHA"),
        }),
        ToolSpecV2("list_workflow_runs", "List recent GitHub Actions workflow runs", {
            "repo": _p("string", "owner/name"),
            "status": _p("string", "Run status", required=False, enum=["queued", "in_progress", "completed"]),
        }),
        ToolSpecV2("get_repo_readme", "Fetch README contents for a repository", {
            "repo": _p("string", "owner/name"),
        }),
    ],
    "calendar": [
        ToolSpecV2("list_events", "List calendar events across an explicit ISO date range", {
            "start_date": _p("string", "YYYY-MM-DD start", pattern=DATE_PATTERN),
            "end_date": _p("string", "YYYY-MM-DD end", pattern=DATE_PATTERN),
            "calendar_id": _p("string", "Optional calendar ID", required=False),
        }),
        ToolSpecV2("search_events", "Search calendar events by title keyword", {
            "query": _p("string", "Title keyword"),
            "date_range": _p("object", "Optional date range", required=False, properties={
                "start_date": _p("string", "YYYY-MM-DD", pattern=DATE_PATTERN),
                "end_date": _p("string", "YYYY-MM-DD", pattern=DATE_PATTERN),
            }),
        }),
        ToolSpecV2("get_event_details", "Fetch full description and attendees for one event ID", {
            "event_id": _p("string", "Event ID evt_..."),
        }),
        ToolSpecV2("create_event", "Schedule a new calendar event", {
            "title": _p("string", "Event title"),
            "start_iso": _p("string", "ISO-8601 start timestamp"),
            "duration_minutes": _p("integer", "Duration in minutes"),
            "attendees": _p("array", "Attendee emails", required=False, items=_p("string", "Email")),
            "location": _p("string", "Room or video link", required=False),
        }),
        ToolSpecV2("list_calendars", "List accessible calendars for the user", {}),
        ToolSpecV2("check_free_busy", "Check busy time blocks for attendees in an ISO window", {
            "attendees": _p("array", "Attendee emails", items=_p("string", "Email")),
            "window": _p("object", "UTC ISO window", properties={
                "start_iso": _p("string", "ISO-8601 start"),
                "end_iso": _p("string", "ISO-8601 end"),
            }),
        }),
        ToolSpecV2("find_available_slots", "Compute open meeting slots of fixed duration", {
            "attendees": _p("array", "Attendee emails", items=_p("string", "Email")),
            "date": _p("string", "YYYY-MM-DD date", pattern=DATE_PATTERN),
            "duration_minutes": _p("integer", "Meeting length in minutes"),
        }),
        ToolSpecV2("list_event_attendees", "List RSVP statuses for an event ID", {
            "event_id": _p("string", "Event ID evt_..."),
        }),
        ToolSpecV2("rsvp_event", "Respond to a calendar invitation", {
            "event_id": _p("string", "Event ID evt_..."),
            "response": _p("string", "RSVP status", enum=["accepted", "tentative", "declined"]),
        }),
        ToolSpecV2("add_event_note", "Attach an agenda note to an existing event", {
            "event_id": _p("string", "Event ID evt_..."),
            "note": _p("string", "Agenda note text"),
        }),
        ToolSpecV2("list_recurring_series", "List recurring calendar series IDs", {}),
        ToolSpecV2("get_working_hours", "Get configured working hours and timezone", {}),
        ToolSpecV2("list_room_resources", "List bookable conference rooms", {
            "min_capacity": _p("integer", "Minimum seats", required=False),
        }),
        ToolSpecV2("get_room_availability", "Check whether a conference room is free on a date", {
            "room_id": _p("string", "Room ID rm_..."),
            "date": _p("string", "YYYY-MM-DD", pattern=DATE_PATTERN),
        }),
        ToolSpecV2("list_upcoming_reminders", "List upcoming event reminders for the next N hours", {
            "hours_ahead": _p("integer", "Hours ahead (1-72)"),
        }),
    ],
    "stripe": [
        ToolSpecV2("get_customer", "Lookup exact Stripe customer by email or cus_ ID", {
            "query": _p("string", "Exact customer email or cus_ ID"),
        }),
        ToolSpecV2("search_customers", "Search Stripe customers using metadata or name filter", {
            "query": _p("string", "Search keyword"),
            "filter": _p("object", "Optional filter", required=False, properties={
                "currency": _p("string", "3-letter currency", required=False, enum=["usd", "eur", "gbp"]),
                "delinquent": _p("boolean", "Only delinquent accounts", required=False),
            }),
        }),
        ToolSpecV2("list_customer_payment_methods", "List saved payment methods for a cus_ ID", {
            "customer_id": _p("string", "cus_ ID"),
            "type": _p("string", "Method type", required=False, enum=["card", "us_bank_account"]),
        }),
        ToolSpecV2("list_invoices", "List invoices for a Stripe customer ID", {
            "customer_id": _p("string", "cus_ identifier"),
            "status": _p("string", "Invoice status", required=False, enum=["draft", "open", "paid", "void"]),
            "limit": _p("integer", "Max invoices", required=False),
        }),
        ToolSpecV2("get_invoice", "Fetch full line items for one invoice ID", {
            "invoice_id": _p("string", "in_ identifier"),
        }),
        ToolSpecV2("create_invoice_draft", "Create an unfinalized draft invoice for a customer", {
            "customer_id": _p("string", "cus_ identifier"),
            "currency": _p("string", "3-letter ISO currency", enum=["usd", "eur", "gbp"]),
            "line_items": _p("array", "Draft line items", items=_p("object", "Line item", properties={
                "description": _p("string", "Item description"),
                "amount_cents": _p("integer", "Positive amount in cents"),
            })),
        }),
        ToolSpecV2("finalize_invoice", "Mark an existing draft invoice as open", {
            "invoice_id": _p("string", "in_ draft identifier"),
        }),
        ToolSpecV2("list_charges", "List recent charges for a customer ID", {
            "customer_id": _p("string", "cus_ identifier"),
            "limit": _p("integer", "Max charges", required=False),
        }),
        ToolSpecV2("get_charge", "Inspect details and failure code of a charge ID", {
            "charge_id": _p("string", "ch_ identifier"),
        }),
        ToolSpecV2("list_subscriptions", "List subscriptions for a customer ID", {
            "customer_id": _p("string", "cus_ identifier"),
            "status": _p("string", "Subscription status", required=False, enum=["active", "past_due", "canceled"]),
        }),
        ToolSpecV2("get_subscription", "Inspect one subscription ID", {
            "subscription_id": _p("string", "sub_ identifier"),
        }),
        ToolSpecV2("list_payouts", "List recent Stripe bank payouts", {
            "status": _p("string", "Payout status", required=False, enum=["paid", "pending", "in_transit"]),
            "limit": _p("integer", "Max payouts", required=False),
        }),
        ToolSpecV2("get_stripe_balance", "Get available and pending Stripe balance", {}),
        ToolSpecV2("list_disputes", "List open or closed payment disputes", {
            "status": _p("string", "Dispute status", required=False, enum=["needs_response", "under_review", "won", "lost"]),
        }),
        ToolSpecV2("get_dispute_evidence", "Fetch submitted evidence metadata for a dispute", {
            "dispute_id": _p("string", "dp_ identifier"),
        }),
        ToolSpecV2("list_webhook_endpoints", "List configured Stripe webhook endpoints", {}),
    ],
    "sql": [
        ToolSpecV2("list_tables", "List tables in a schema", {
            "schema": _p("string", "Optional schema name", required=False),
        }),
        ToolSpecV2("describe_table_schema", "Inspect columns, types, and nullability for one table", {
            "table_name": _p("string", "Exact table name"),
            "schema": _p("string", "Schema name", required=False),
        }),
        ToolSpecV2("get_table_indexes", "List indexes and uniqueness constraints on a table", {
            "table_name": _p("string", "Exact table name"),
        }),
        ToolSpecV2("get_table_row_estimate", "Get approximate row count and table byte size", {
            "table_name": _p("string", "Exact table name"),
        }),
        ToolSpecV2("run_readonly_query", "Execute a single SELECT-only query (no writes/DDL/CTEs with writes)", {
            "sql": _p("string", "Valid SELECT-only SQL statement"),
            "max_rows": _p("integer", "Row cap (1-100)", required=False),
        }),
        ToolSpecV2("explain_readonly_query", "Show execution plan for a SELECT query without modifying state", {
            "sql": _p("string", "SELECT SQL statement"),
            "analyze": _p("boolean", "Run EXPLAIN ANALYZE", required=False),
        }),
        ToolSpecV2("list_saved_views", "List database views in a schema", {
            "schema": _p("string", "Schema name", required=False),
        }),
        ToolSpecV2("get_view_definition", "Read SQL definition of a saved view", {
            "view_name": _p("string", "View name"),
        }),
        ToolSpecV2("list_schemas", "List database schemas", {}),
        ToolSpecV2("check_query_syntax", "Validate SELECT SQL syntax without executing", {
            "sql": _p("string", "SQL query text"),
        }),
        ToolSpecV2("get_foreign_keys", "Inspect foreign key relationships for a table", {
            "table_name": _p("string", "Exact table name"),
        }),
        ToolSpecV2("sample_table_rows", "Preview top N rows from a table without writing custom SQL", {
            "table_name": _p("string", "Exact table name"),
            "limit": _p("integer", "Row limit (1-20)"),
        }),
        ToolSpecV2("list_active_connections", "List active database sessions", {}),
        ToolSpecV2("get_db_version", "Return database engine version", {}),
        ToolSpecV2("list_enum_types", "List custom enum types and values", {}),
    ],
    "fs": [
        ToolSpecV2("list_dir", "List immediate children inside a directory path", {
            "path": _p("string", "Relative directory path"),
            "include_hidden": _p("boolean", "Include dotfiles", required=False),
        }),
        ToolSpecV2("find_files_by_glob", "Find file paths matching a glob pattern", {
            "root": _p("string", "Root directory"),
            "pattern": _p("string", "Glob pattern e.g. **/*.ts"),
        }),
        ToolSpecV2("grep_file_contents", "Search files for a regex or literal pattern", {
            "root": _p("string", "Directory or file path"),
            "pattern": _p("string", "Search regex/text"),
            "options": _p("object", "Search options", required=False, properties={
                "case_sensitive": _p("boolean", "Case sensitive match", required=False),
                "max_matches": _p("integer", "Max matching lines", required=False),
            }),
        }),
        ToolSpecV2("read_file_lines", "Read an explicit inclusive 1-based line range from a file", {
            "path": _p("string", "Relative file path"),
            "start_line": _p("integer", "1-based start line"),
            "end_line": _p("integer", "1-based end line"),
        }),
        ToolSpecV2("get_file_stat", "Get file byte size, permissions, and mtime", {
            "path": _p("string", "Relative path"),
        }),
        ToolSpecV2("head_file", "Read the first N lines of a file", {
            "path": _p("string", "Relative file path"),
            "lines": _p("integer", "Number of lines (1-200)"),
        }),
        ToolSpecV2("tail_file", "Read the last N lines of a file", {
            "path": _p("string", "Relative file path"),
            "lines": _p("integer", "Number of lines (1-200)"),
        }),
        ToolSpecV2("count_file_lines", "Count total lines in a text file", {
            "path": _p("string", "Relative file path"),
        }),
        ToolSpecV2("check_path_exists", "Check whether a relative path exists and its kind", {
            "path": _p("string", "Relative path"),
        }),
        ToolSpecV2("list_recent_modified", "List recently modified files under a directory", {
            "root": _p("string", "Root directory"),
            "limit": _p("integer", "Max files"),
        }),
        ToolSpecV2("read_json_key", "Read one dot-path key from a JSON config file", {
            "path": _p("string", "JSON file path"),
            "dot_path": _p("string", "Key path e.g. compilerOptions.target"),
        }),
        ToolSpecV2("compare_file_hashes", "Compare SHA-256 hashes of two files", {
            "path_a": _p("string", "First file path"),
            "path_b": _p("string", "Second file path"),
        }),
        ToolSpecV2("list_symlinks", "List symbolic links under a root path", {
            "root": _p("string", "Root directory"),
        }),
        ToolSpecV2("get_dir_size", "Compute cumulative size in bytes for a directory", {
            "path": _p("string", "Directory path"),
        }),
        ToolSpecV2("read_env_keys_only", "List key names (not secret values) in a .env template", {
            "path": _p("string", "Env file path"),
        }),
    ],
    "banking_ledger": [
        ToolSpecV2("list_accounts", "List treasury/customer ledger accounts", {
            "account_type": _p("string", "Account type", required=False, enum=["checking", "settlement", "reserve"]),
            "status": _p("string", "Account status", required=False, enum=["active", "frozen"]),
        }),
        ToolSpecV2("get_account_balance", "Fetch posted and available balances for an account ID", {
            "account_id": _p("string", "Account ID acct_..."),
        }),
        ToolSpecV2("get_account_details", "Get holder metadata and limits for an account ID", {
            "account_id": _p("string", "Account ID acct_..."),
        }),
        ToolSpecV2("list_ledger_entries", "List posted ledger entries for an account in a date window", {
            "account_id": _p("string", "Account ID acct_..."),
            "date_range": _p("object", "Date window", properties={
                "start_date": _p("string", "YYYY-MM-DD", pattern=DATE_PATTERN),
                "end_date": _p("string", "YYYY-MM-DD", pattern=DATE_PATTERN),
            }),
            "limit": _p("integer", "Max entries", required=False),
        }),
        ToolSpecV2("search_ledger_entries", "Search ledger entries by memo text or reference ID", {
            "query": _p("string", "Memo or reference query"),
            "direction": _p("string", "Entry direction", required=False, enum=["debit", "credit"]),
        }),
        ToolSpecV2("get_ledger_entry", "Fetch full metadata for one ledger entry ID", {
            "entry_id": _p("string", "Ledger entry ID le_..."),
        }),
        ToolSpecV2("list_pending_holds", "List authorization holds on an account", {
            "account_id": _p("string", "Account ID acct_..."),
        }),
        ToolSpecV2("get_hold_status", "Inspect release status of a hold ID", {
            "hold_id": _p("string", "Hold ID hold_..."),
        }),
        ToolSpecV2("create_reconciliation_note", "Attach a non-monetary audit reconciliation note to an entry", {
            "entry_id": _p("string", "Ledger entry ID le_..."),
            "category": _p("string", "Audit category", enum=["matched", "variance", "escalated"]),
            "note": _p("string", "Reconciliation explanation"),
        }),
        ToolSpecV2("list_reconciliation_notes", "List reconciliation notes for an entry or date", {
            "entry_id": _p("string", "Ledger entry ID le_..."),
        }),
        ToolSpecV2("verify_routing_number", "Validate ABA routing number bank metadata", {
            "routing_number": _p("string", "9-digit ABA routing number"),
        }),
        ToolSpecV2("list_ach_batches", "List ACH settlement batches by status", {
            "status": _p("string", "Batch status", required=False, enum=["queued", "submitted", "settled", "returned"]),
        }),
        ToolSpecV2("get_ach_batch_status", "Inspect item counts and return codes in an ACH batch", {
            "batch_id": _p("string", "ACH batch ID ach_..."),
        }),
        ToolSpecV2("get_daily_settlement_summary", "Get aggregate net debit/credit totals for a date", {
            "date": _p("string", "YYYY-MM-DD", pattern=DATE_PATTERN),
        }),
        ToolSpecV2("list_ledger_audit_events", "List immutable ledger audit trail events", {
            "account_id": _p("string", "Account ID acct_..."),
            "limit": _p("integer", "Max events", required=False),
        }),
        ToolSpecV2("export_statement_preview", "Generate a read-only statement summary JSON for an account", {
            "account_id": _p("string", "Account ID acct_..."),
            "month": _p("string", "YYYY-MM month"),
        }),
    ],
    "ehr_clinic": [
        ToolSpecV2("search_patients", "Search clinic patients by name or MRN", {
            "query": _p("string", "Patient name or MRN"),
            "birth_date": _p("string", "Optional YYYY-MM-DD DOB", required=False, pattern=DATE_PATTERN),
        }),
        ToolSpecV2("get_patient_demographics", "Fetch demographics and primary provider for a patient ID", {
            "patient_id": _p("string", "Patient ID pat_..."),
        }),
        ToolSpecV2("list_patient_allergies", "List documented allergies and severity for a patient", {
            "patient_id": _p("string", "Patient ID pat_..."),
            "active_only": _p("boolean", "Filter active allergies", required=False),
        }),
        ToolSpecV2("list_patient_medications", "List active or historical medication orders (read-only)", {
            "patient_id": _p("string", "Patient ID pat_..."),
            "status": _p("string", "Med status", required=False, enum=["active", "completed", "stopped"]),
        }),
        ToolSpecV2("list_clinical_encounters", "List clinic visit encounters for a patient", {
            "patient_id": _p("string", "Patient ID pat_..."),
            "limit": _p("integer", "Max encounters", required=False),
        }),
        ToolSpecV2("get_encounter_notes", "Read structured SOAP note for an encounter ID", {
            "encounter_id": _p("string", "Encounter ID enc_..."),
        }),
        ToolSpecV2("list_lab_results", "List diagnostic lab panels for a patient", {
            "patient_id": _p("string", "Patient ID pat_..."),
            "abnormal_only": _p("boolean", "Only abnormal panels", required=False),
        }),
        ToolSpecV2("get_lab_panel_detail", "Inspect analyte values and reference ranges for a lab order", {
            "lab_id": _p("string", "Lab order ID lab_..."),
        }),
        ToolSpecV2("list_provider_schedules", "List clinic physicians and specialty IDs", {
            "specialty": _p("string", "Specialty filter", required=False, enum=["primary_care", "cardiology", "pediatrics"]),
        }),
        ToolSpecV2("get_appointment_slots", "Check open appointment slots for a provider on a date", {
            "provider_id": _p("string", "Provider ID prv_..."),
            "date": _p("string", "YYYY-MM-DD", pattern=DATE_PATTERN),
        }),
        ToolSpecV2("book_clinic_visit", "Book an outpatient appointment slot for a patient", {
            "patient_id": _p("string", "Patient ID pat_..."),
            "provider_id": _p("string", "Provider ID prv_..."),
            "slot_iso": _p("string", "ISO-8601 slot timestamp"),
            "visit_type": _p("string", "Visit type", enum=["follow_up", "annual_exam", "urgent_triage"]),
        }),
        ToolSpecV2("create_nurse_triage_note", "Record a non-prescribing nurse intake triage note", {
            "patient_id": _p("string", "Patient ID pat_..."),
            "priority": _p("string", "Triage priority", enum=["routine", "priority", "same_day"]),
            "vitals": _p("object", "Measured vitals", required=False, properties={
                "temp_f": _p("number", "Temperature F", required=False),
                "hr_bpm": _p("integer", "Heart rate bpm", required=False),
            }),
            "summary": _p("string", "Intake summary"),
        }),
        ToolSpecV2("list_immunizations", "List patient immunization history", {
            "patient_id": _p("string", "Patient ID pat_..."),
        }),
        ToolSpecV2("check_insurance_eligibility", "Check coverage status for a patient ID", {
            "patient_id": _p("string", "Patient ID pat_..."),
            "service_date": _p("string", "YYYY-MM-DD", pattern=DATE_PATTERN),
        }),
        ToolSpecV2("list_referral_orders", "List specialist referral orders for a patient", {
            "patient_id": _p("string", "Patient ID pat_..."),
        }),
        ToolSpecV2("get_clinic_locations", "List clinic branch addresses and hours", {}),
    ],
    "fleet_dispatch": [
        ToolSpecV2("list_vehicles", "List fleet vehicles filtered by status or depot", {
            "depot_id": _p("string", "Optional depot ID", required=False),
            "status": _p("string", "Vehicle status", required=False, enum=["available", "en_route", "maintenance"]),
        }),
        ToolSpecV2("get_vehicle_telemetry", "Read odometer, fuel/battery %, and fault codes for a vehicle", {
            "vehicle_id": _p("string", "Vehicle ID veh_..."),
        }),
        ToolSpecV2("get_vehicle_location", "Get current GPS coordinates and heading for a vehicle", {
            "vehicle_id": _p("string", "Vehicle ID veh_..."),
        }),
        ToolSpecV2("list_active_drivers", "List drivers currently on shift", {
            "depot_id": _p("string", "Optional depot ID", required=False),
        }),
        ToolSpecV2("get_driver_hos_status", "Inspect remaining Hours-of-Service driving minutes", {
            "driver_id": _p("string", "Driver ID drv_..."),
        }),
        ToolSpecV2("list_routes", "List active delivery routes", {
            "region": _p("string", "Region code", required=False),
            "status": _p("string", "Route status", required=False, enum=["planned", "active", "completed"]),
        }),
        ToolSpecV2("get_route_waypoints", "Fetch ordered stops and SLA windows for a route ID", {
            "route_id": _p("string", "Route ID rte_..."),
        }),
        ToolSpecV2("list_dispatch_jobs", "List unassigned or assigned dispatch jobs", {
            "status": _p("string", "Job status", required=False, enum=["unassigned", "assigned", "in_transit"]),
            "priority": _p("string", "Priority", required=False, enum=["standard", "expedited"]),
        }),
        ToolSpecV2("get_dispatch_job", "Inspect cargo weight and pickup/drop details for a job", {
            "job_id": _p("string", "Job ID job_..."),
        }),
        ToolSpecV2("assign_driver_to_job", "Assign a verified driver and vehicle to a dispatch job", {
            "job_id": _p("string", "Job ID job_..."),
            "driver_id": _p("string", "Driver ID drv_..."),
            "vehicle_id": _p("string", "Vehicle ID veh_..."),
        }),
        ToolSpecV2("log_vehicle_inspection", "Record a pre-trip or post-trip DVIR inspection check", {
            "vehicle_id": _p("string", "Vehicle ID veh_..."),
            "inspection_type": _p("string", "Inspection type", enum=["pre_trip", "post_trip"]),
            "passed": _p("boolean", "Whether inspection passed"),
            "notes": _p("string", "Inspector notes", required=False),
        }),
        ToolSpecV2("list_maintenance_alerts", "List open mechanical alerts across the fleet", {
            "severity": _p("string", "Severity filter", required=False, enum=["low", "medium", "critical"]),
        }),
        ToolSpecV2("estimate_route_eta", "Estimate transit minutes between origin and destination", {
            "origin_depot": _p("string", "Origin depot ID"),
            "destination_zip": _p("string", "5-digit ZIP code"),
        }),
        ToolSpecV2("list_fuel_transactions", "List fuel card transactions for a vehicle", {
            "vehicle_id": _p("string", "Vehicle ID veh_..."),
            "limit": _p("integer", "Max records", required=False),
        }),
        ToolSpecV2("get_depot_capacity", "Check open loading bays at a depot", {
            "depot_id": _p("string", "Depot ID dep_..."),
        }),
        ToolSpecV2("send_driver_advisory_note", "Send a non-blocking route advisory message to driver terminal", {
            "driver_id": _p("string", "Driver ID drv_..."),
            "message": _p("string", "Advisory note text"),
        }),
    ],
    "warehouse_wms": [
        ToolSpecV2("list_warehouses", "List fulfillment warehouses and region codes", {
            "region": _p("string", "Optional region", required=False),
        }),
        ToolSpecV2("get_bin_inventory", "Get on-hand and reserved quantities in a bin location", {
            "warehouse_id": _p("string", "Warehouse ID wh_..."),
            "bin_code": _p("string", "Bin location e.g. A-12-03"),
        }),
        ToolSpecV2("search_skus", "Search warehouse SKU catalog by keyword or category", {
            "query": _p("string", "SKU or product keyword"),
            "hazmat_only": _p("boolean", "Filter hazmat items", required=False),
        }),
        ToolSpecV2("get_sku_dimensions", "Inspect weight_kg and cube dimensions for one SKU", {
            "sku_code": _p("string", "SKU code"),
        }),
        ToolSpecV2("list_pick_waves", "List picking waves in a warehouse", {
            "warehouse_id": _p("string", "Warehouse ID wh_..."),
            "status": _p("string", "Wave status", required=False, enum=["open", "picking", "packed"]),
        }),
        ToolSpecV2("get_pick_wave_items", "List line items and bin picks in a pick wave", {
            "wave_id": _p("string", "Wave ID wv_..."),
        }),
        ToolSpecV2("create_cycle_count_task", "Schedule an inventory cycle count for specific bins", {
            "warehouse_id": _p("string", "Warehouse ID wh_..."),
            "bins": _p("array", "List of bin codes", items=_p("string", "Bin code")),
            "priority": _p("string", "Task priority", enum=["normal", "high"]),
        }),
        ToolSpecV2("record_bin_scan", "Log a physical barcode scan quantity for a bin/SKU", {
            "warehouse_id": _p("string", "Warehouse ID wh_..."),
            "bin_code": _p("string", "Bin code"),
            "sku_code": _p("string", "SKU code"),
            "counted_qty": _p("integer", "Counted units"),
        }),
        ToolSpecV2("list_inbound_shipments", "List inbound ASNs arriving at a warehouse", {
            "warehouse_id": _p("string", "Warehouse ID wh_..."),
            "status": _p("string", "ASN status", required=False, enum=["scheduled", "arrived", "receiving"]),
        }),
        ToolSpecV2("get_asn_manifest", "Inspect expected SKU quantities for an inbound ASN", {
            "asn_id": _p("string", "ASN ID asn_..."),
        }),
        ToolSpecV2("list_outbound_orders", "List outbound fulfillment orders for a warehouse", {
            "warehouse_id": _p("string", "Warehouse ID wh_..."),
            "status": _p("string", "Order status", required=False, enum=["ready", "allocated", "staged"]),
        }),
        ToolSpecV2("get_outbound_order", "Fetch items, carrier, and dock info for an outbound order", {
            "order_id": _p("string", "Outbound order ID ord_..."),
        }),
        ToolSpecV2("allocate_order_to_dock", "Assign a staged outbound order to an open shipping dock", {
            "order_id": _p("string", "Outbound order ID ord_..."),
            "dock_door": _p("string", "Dock door ID e.g. DOCK-04"),
        }),
        ToolSpecV2("list_damaged_holds", "List inventory bins placed on QA damage hold", {
            "warehouse_id": _p("string", "Warehouse ID wh_..."),
        }),
        ToolSpecV2("get_carrier_cutoff_times", "List daily parcel/freight carrier cutoff timestamps", {
            "warehouse_id": _p("string", "Warehouse ID wh_..."),
        }),
        ToolSpecV2("generate_packing_slip_preview", "Generate a read-only packing slip preview for an order", {
            "order_id": _p("string", "Outbound order ID ord_..."),
        }),
    ],
}
