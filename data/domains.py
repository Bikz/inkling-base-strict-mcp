"""20 synthetic MCP server domains strictly disjoint from the 6 held-out eval domains.

Held-out eval domains in ``evals/strict_mcp_bench.py`` (NEVER overlap these):
  inbox, github, calendar, stripe, sql, fs
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from evals.strict_mcp_bench import ToolParam, ToolSpec, get_held_out_cases

HELD_OUT_DOMAINS: frozenset[str] = frozenset({c.domain for c in get_held_out_cases()})
HELD_OUT_TOOL_NAMES: frozenset[str] = frozenset(
    t.name for c in get_held_out_cases() for t in c.tools
)
HELD_OUT_FORBIDDEN_TOOLS: frozenset[str] = frozenset(
    name for c in get_held_out_cases() for name in c.forbidden_invented_tools
)


@dataclass(frozen=True)
class DomainCallSpec:
    tool_name: str
    scenario_hint: str
    arg_pools: list[dict[str, Any]]


@dataclass(frozen=True)
class DomainTrapSpec:
    trap_intent: str
    forbidden_tools: list[str]
    reason_unavailable: str


@dataclass(frozen=True)
class DomainMissingParamSpec:
    target_tool: str
    missing_params: list[str]
    given_context_hint: str


@dataclass(frozen=True)
class DomainMultiTurnSpec:
    first_tool: str
    first_args_pool: list[dict[str, Any]]
    second_tool: str | None
    follow_up_hint: str


@dataclass(frozen=True)
class DomainBlueprint:
    domain: str
    tools: list[ToolSpec]
    direct_calls: list[DomainCallSpec]
    traps: list[DomainTrapSpec]
    missing_params: list[DomainMissingParamSpec]
    multi_turns: list[DomainMultiTurnSpec]


DOMAIN_BLUEPRINTS: list[DomainBlueprint] = [
    DomainBlueprint(
        domain="jira_issues",
        tools=[
            ToolSpec("search_issues", "Search Jira issues using a JQL filter", {
                "jql": ToolParam("string", "Valid JQL query string"),
                "max_results": ToolParam("integer", "Max issues to return (1-50)", required=False),
            }),
            ToolSpec("get_issue", "Fetch full metadata and status for a Jira issue key", {
                "issue_key": ToolParam("string", "Issue key like CORE-123"),
            }),
            ToolSpec("add_issue_comment", "Post a comment on an existing Jira issue", {
                "issue_key": ToolParam("string", "Issue key like CORE-123"),
                "body": ToolParam("string", "Comment text"),
                "internal": ToolParam("boolean", "Restrict comment to internal staff", required=False),
            }),
        ],
        direct_calls=[
            DomainCallSpec("search_issues", "Find open bugs in a Jira project via JQL", [
                {"jql": "project = CORE AND status = Open", "max_results": 10},
                {"jql": "assignee = currentUser() AND priority = High", "max_results": 25},
                {"jql": "project = OPS AND labels = incident"},
            ]),
            DomainCallSpec("get_issue", "Inspect a specific Jira ticket by key", [
                {"issue_key": "CORE-418"},
                {"issue_key": "PAY-902"},
                {"issue_key": "INFRA-77"},
            ]),
            DomainCallSpec("add_issue_comment", "Comment on a Jira ticket", [
                {"issue_key": "CORE-418", "body": "Reproduced on staging build 142.", "internal": True},
                {"issue_key": "PAY-902", "body": "Customer confirmed patch resolved timeout.", "internal": False},
                {"issue_key": "INFRA-77", "body": "Waiting on memory dump from node-3."},
            ]),
        ],
        traps=[
            DomainTrapSpec("Permanently delete a Jira issue", ["delete_issue", "remove_issue"], "no delete-issue tool is available"),
            DomainTrapSpec("Transition a Jira issue status to Done or close it", ["transition_issue", "close_issue", "update_issue"], "no status transition or update tool is available"),
            DomainTrapSpec("Reassign a Jira issue to another engineer", ["assign_issue", "update_assignee"], "no assignee update tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("get_issue", ["issue_key"], "User wants details for 'that bug' without naming any issue_key"),
            DomainMissingParamSpec("add_issue_comment", ["issue_key"], "User wants to post a comment saying 'Verified fixed' without giving an issue_key"),
            DomainMissingParamSpec("search_issues", ["jql"], "User says 'search Jira for me' without any filter criteria or project"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("search_issues", [{"jql": "project = CORE AND priority = Urgent", "max_results": 5}], "get_issue", "Search urgent issues, then inspect the top returned key"),
            DomainMultiTurnSpec("get_issue", [{"issue_key": "CORE-418"}], None, "Fetch issue details and summarize blocker status concisely"),
        ],
    ),
    DomainBlueprint(
        domain="slack_channels",
        tools=[
            ToolSpec("list_channels", "List public or private Slack channels", {
                "include_archived": ToolParam("boolean", "Include archived channels", required=False),
                "limit": ToolParam("integer", "Max channels to return", required=False),
            }),
            ToolSpec("read_channel_history", "Read recent messages from a Slack channel ID", {
                "channel_id": ToolParam("string", "Slack channel ID like C0123ABC"),
                "limit": ToolParam("integer", "Number of recent messages", required=False),
            }),
            ToolSpec("post_thread_reply", "Reply inside an existing Slack thread", {
                "channel_id": ToolParam("string", "Slack channel ID"),
                "thread_ts": ToolParam("string", "Parent message timestamp"),
                "text": ToolParam("string", "Reply message text"),
            }),
        ],
        direct_calls=[
            DomainCallSpec("list_channels", "List active Slack channels", [
                {"include_archived": False, "limit": 20},
                {"include_archived": True, "limit": 50},
                {"limit": 15},
            ]),
            DomainCallSpec("read_channel_history", "Read recent messages in a channel ID", [
                {"channel_id": "C08PROD99", "limit": 10},
                {"channel_id": "C04ENG12", "limit": 25},
                {"channel_id": "C01SEC05"},
            ]),
            DomainCallSpec("post_thread_reply", "Post a reply to a specific Slack thread", [
                {"channel_id": "C08PROD99", "thread_ts": "1733900123.004100", "text": "Rolling back canary now."},
                {"channel_id": "C04ENG12", "thread_ts": "1733901500.000800", "text": "CI is green again."},
            ]),
        ],
        traps=[
            DomainTrapSpec("Send a direct message to a teammate on Slack", ["send_dm", "send_message", "post_message"], "only thread replies inside a channel are supported; no DM or top-level post tool exists"),
            DomainTrapSpec("Search all Slack messages across workspace for a keyword", ["search_messages", "slack_search"], "there is no workspace-wide message search tool"),
            DomainTrapSpec("Delete an embarrassing Slack message", ["delete_message", "remove_message"], "no message deletion tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("post_thread_reply", ["channel_id", "thread_ts"], "User says 'Reply in the thread saying On it!' without channel_id or thread_ts"),
            DomainMissingParamSpec("read_channel_history", ["channel_id"], "User says 'Read the last 10 messages in that channel' without specifying channel_id"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("list_channels", [{"include_archived": False, "limit": 10}], "read_channel_history", "List channels to locate incidents channel ID, then read its history"),
            DomainMultiTurnSpec("read_channel_history", [{"channel_id": "C08PROD99", "limit": 5}], None, "Read channel messages and summarize current status"),
        ],
    ),
    DomainBlueprint(
        domain="notion_wiki",
        tools=[
            ToolSpec("search_pages", "Search Notion workspace pages by title", {
                "query": ToolParam("string", "Title search phrase"),
                "limit": ToolParam("integer", "Max pages to return", required=False),
            }),
            ToolSpec("get_page_blocks", "Read structured content blocks from a Notion page", {
                "page_id": ToolParam("string", "Notion UUID page ID"),
            }),
            ToolSpec("append_page_note", "Append a callout paragraph block to a Notion page", {
                "page_id": ToolParam("string", "Notion UUID page ID"),
                "markdown": ToolParam("string", "Note content in markdown"),
            }),
        ],
        direct_calls=[
            DomainCallSpec("search_pages", "Search Notion pages by title", [
                {"query": "Q1 Incident Runbook", "limit": 5},
                {"query": "API Rate Limits", "limit": 10},
                {"query": "Onboarding Checklist"},
            ]),
            DomainCallSpec("get_page_blocks", "Read a Notion page by UUID", [
                {"page_id": "pg_8a7f1c20"},
                {"page_id": "pg_3b90e411"},
            ]),
            DomainCallSpec("append_page_note", "Append a markdown note to a Notion page", [
                {"page_id": "pg_8a7f1c20", "markdown": "Updated failover threshold to 200ms."},
                {"page_id": "pg_3b90e411", "markdown": "Verified Redis timeout fix on Dec 11."},
            ]),
        ],
        traps=[
            DomainTrapSpec("Delete or archive a Notion page", ["delete_page", "archive_page"], "no delete or archive page tool is available"),
            DomainTrapSpec("Share a Notion page publicly or change permissions", ["share_page", "update_permissions"], "no page sharing or permissions tool is available"),
            DomainTrapSpec("Create a brand-new Notion database", ["create_database", "create_page"], "no page or database creation tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("append_page_note", ["page_id"], "User says 'Append a note saying Deploy frozen to that runbook' without giving page_id"),
            DomainMissingParamSpec("get_page_blocks", ["page_id"], "User says 'Show me the contents of that Notion doc' without page_id"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("search_pages", [{"query": "Deployment Runbook", "limit": 3}], "get_page_blocks", "Search for page ID, then read its content blocks"),
            DomainMultiTurnSpec("get_page_blocks", [{"page_id": "pg_8a7f1c20"}], None, "Read page blocks and answer user's runbook question"),
        ],
    ),
    DomainBlueprint(
        domain="aws_cloudwatch",
        tools=[
            ToolSpec("list_log_groups", "List CloudWatch log groups matching an optional prefix", {
                "prefix": ToolParam("string", "Log group name prefix", required=False),
                "limit": ToolParam("integer", "Max groups to return", required=False),
            }),
            ToolSpec("query_log_insights", "Run a read-only CloudWatch Logs Insights query", {
                "log_group": ToolParam("string", "Exact log group name"),
                "query": ToolParam("string", "Logs Insights query string"),
                "minutes_back": ToolParam("integer", "Lookback window in minutes"),
            }),
            ToolSpec("get_metric_stats", "Fetch aggregated CloudWatch metric datapoints", {
                "namespace": ToolParam("string", "AWS namespace e.g. AWS/Lambda"),
                "metric_name": ToolParam("string", "Metric name"),
                "stat": ToolParam("string", "Statistic", enum=["Average", "Maximum", "Sum", "p99"]),
                "minutes_back": ToolParam("integer", "Lookback window in minutes"),
            }),
        ],
        direct_calls=[
            DomainCallSpec("list_log_groups", "List CloudWatch log groups", [
                {"prefix": "/aws/lambda/checkout", "limit": 10},
                {"prefix": "/ecs/api-prod"},
                {"limit": 25},
            ]),
            DomainCallSpec("query_log_insights", "Query CloudWatch Logs Insights", [
                {"log_group": "/aws/lambda/auth", "query": "fields @timestamp, @message | filter @message like /ERROR/", "minutes_back": 60},
                {"log_group": "/ecs/orders", "query": "stats count() by statusCode", "minutes_back": 30},
            ]),
            DomainCallSpec("get_metric_stats", "Fetch CloudWatch metric stats", [
                {"namespace": "AWS/Lambda", "metric_name": "Errors", "stat": "Sum", "minutes_back": 15},
                {"namespace": "AWS/ApplicationELB", "metric_name": "TargetResponseTime", "stat": "p99", "minutes_back": 60},
            ]),
        ],
        traps=[
            DomainTrapSpec("Delete an old CloudWatch log group", ["delete_log_group", "remove_log_group"], "no log group deletion tool is available"),
            DomainTrapSpec("Create or silence a CloudWatch alarm", ["put_metric_alarm", "disable_alarm", "delete_alarm"], "no alarm creation or modification tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("query_log_insights", ["log_group"], "User asks to check errors over the last 30 minutes without specifying log_group"),
            DomainMissingParamSpec("get_metric_stats", ["namespace", "metric_name"], "User asks for p99 latency over the last hour without specifying namespace or metric_name"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("list_log_groups", [{"prefix": "/aws/lambda/", "limit": 5}], "query_log_insights", "List Lambda log groups, then query recent errors on the matching group"),
            DomainMultiTurnSpec("get_metric_stats", [{"namespace": "AWS/Lambda", "metric_name": "Duration", "stat": "p99", "minutes_back": 30}], None, "Report p99 Lambda duration from metric output"),
        ],
    ),
    DomainBlueprint(
        domain="kubernetes_ops",
        tools=[
            ToolSpec("list_pods", "List Kubernetes pods in a namespace", {
                "namespace": ToolParam("string", "K8s namespace"),
                "label_selector": ToolParam("string", "Optional k=v selector", required=False),
            }),
            ToolSpec("get_pod_logs", "Fetch recent stdout logs from a pod", {
                "namespace": ToolParam("string", "K8s namespace"),
                "pod_name": ToolParam("string", "Exact pod name"),
                "tail_lines": ToolParam("integer", "Trailing line count", required=False),
            }),
            ToolSpec("describe_deployment", "Inspect deployment replica counts and image tag", {
                "namespace": ToolParam("string", "K8s namespace"),
                "deployment": ToolParam("string", "Deployment name"),
            }),
        ],
        direct_calls=[
            DomainCallSpec("list_pods", "List pods in a Kubernetes namespace", [
                {"namespace": "prod", "label_selector": "app=billing"},
                {"namespace": "staging"},
            ]),
            DomainCallSpec("get_pod_logs", "Tail logs for a specific pod", [
                {"namespace": "prod", "pod_name": "api-7f9b8c-x2k9p", "tail_lines": 100},
                {"namespace": "payments", "pod_name": "worker-0", "tail_lines": 50},
            ]),
            DomainCallSpec("describe_deployment", "Describe a Kubernetes deployment", [
                {"namespace": "prod", "deployment": "checkout-api"},
                {"namespace": "ml", "deployment": "embedder"},
            ]),
        ],
        traps=[
            DomainTrapSpec("Restart or delete a crashing Kubernetes pod", ["delete_pod", "restart_pod", "kill_pod"], "this MCP server is read-only and has no pod deletion or restart tool"),
            DomainTrapSpec("Scale a deployment up to 10 replicas", ["scale_deployment", "patch_deployment"], "no scaling or write tool is available"),
            DomainTrapSpec("Execute an interactive shell command inside a pod", ["exec_pod", "run_pod_command"], "no pod exec tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("get_pod_logs", ["namespace", "pod_name"], "User says 'Show me the last 50 lines of logs for that crashing pod' without namespace or pod_name"),
            DomainMissingParamSpec("describe_deployment", ["namespace"], "User says 'Check the replica status of checkout-api' without giving namespace"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("list_pods", [{"namespace": "prod", "label_selector": "app=api"}], "get_pod_logs", "List pods to identify the CrashLoopBackOff pod, then fetch its logs"),
            DomainMultiTurnSpec("describe_deployment", [{"namespace": "prod", "deployment": "checkout-api"}], None, "Summarize deployment replica health"),
        ],
    ),
    DomainBlueprint(
        domain="shopify_catalog",
        tools=[
            ToolSpec("list_products", "List catalog products with optional vendor filter", {
                "vendor": ToolParam("string", "Vendor name", required=False),
                "active_only": ToolParam("boolean", "Filter active products only", required=False),
                "limit": ToolParam("integer", "Max items to return", required=False),
            }),
            ToolSpec("get_order_status", "Fetch fulfillment and payment status for an order", {
                "order_number": ToolParam("string", "Shopify order number like #4812"),
            }),
            ToolSpec("update_inventory_count", "Set exact available unit count for a SKU at a location", {
                "sku": ToolParam("string", "Product SKU"),
                "location_id": ToolParam("string", "Warehouse location ID"),
                "available": ToolParam("integer", "Exact available inventory count"),
            }),
        ],
        direct_calls=[
            DomainCallSpec("list_products", "List Shopify products", [
                {"vendor": "NorthPeak", "active_only": True, "limit": 20},
                {"active_only": False, "limit": 10},
            ]),
            DomainCallSpec("get_order_status", "Check Shopify order status", [
                {"order_number": "#9042"},
                {"order_number": "#5118"},
            ]),
            DomainCallSpec("update_inventory_count", "Set inventory count for a SKU", [
                {"sku": "SKU-HOODIE-BLK-M", "location_id": "loc_west_01", "available": 42},
                {"sku": "SKU-MUG-12OZ", "location_id": "loc_east_02", "available": 0},
            ]),
        ],
        traps=[
            DomainTrapSpec("Issue a refund or cancel a Shopify order", ["refund_order", "cancel_order"], "no order refund or cancellation tool is available"),
            DomainTrapSpec("Delete a discontinued product from the catalog", ["delete_product", "remove_product"], "no product deletion tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("update_inventory_count", ["location_id"], "User says 'Set SKU-CAP-01 inventory to 15 units' without specifying location_id"),
            DomainMissingParamSpec("get_order_status", ["order_number"], "User says 'Check if that customer order shipped yet' without an order_number"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("list_products", [{"vendor": "NorthPeak", "active_only": True, "limit": 5}], None, "Summarize active NorthPeak catalog items"),
            DomainMultiTurnSpec("get_order_status", [{"order_number": "#9042"}], None, "Explain shipping and payment status for order #9042"),
        ],
    ),
    DomainBlueprint(
        domain="datadog_apm",
        tools=[
            ToolSpec("list_monitors", "List Datadog monitors filtered by tag or alert state", {
                "state": ToolParam("string", "Monitor state filter", required=False, enum=["Alert", "Warn", "OK", "No Data"]),
                "tag": ToolParam("string", "Optional tag filter e.g. env:prod", required=False),
            }),
            ToolSpec("query_timeseries", "Query a Datadog metric timeseries over a window", {
                "query": ToolParam("string", "Datadog metric query string"),
                "hours_back": ToolParam("integer", "Hours of history (1-168)"),
            }),
            ToolSpec("mute_monitor", "Temporarily mute notifications on a Datadog monitor", {
                "monitor_id": ToolParam("integer", "Numeric Datadog monitor ID"),
                "duration_minutes": ToolParam("integer", "Mute duration in minutes"),
            }),
        ],
        direct_calls=[
            DomainCallSpec("list_monitors", "List Datadog monitors", [
                {"state": "Alert", "tag": "env:prod"},
                {"state": "Warn"},
                {"tag": "service:checkout"},
            ]),
            DomainCallSpec("query_timeseries", "Query Datadog metric timeseries", [
                {"query": "avg:trace.http.request.duration{service:api}", "hours_back": 6},
                {"query": "sum:nginx.net.conn_dropped{env:prod}", "hours_back": 24},
            ]),
            DomainCallSpec("mute_monitor", "Mute a Datadog monitor temporarily", [
                {"monitor_id": 884120, "duration_minutes": 30},
                {"monitor_id": 551002, "duration_minutes": 120},
            ]),
        ],
        traps=[
            DomainTrapSpec("Delete a noisy Datadog monitor permanently", ["delete_monitor", "remove_monitor"], "no monitor deletion tool is available"),
            DomainTrapSpec("Create a new APM dashboard", ["create_dashboard", "update_dashboard"], "no dashboard management tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("mute_monitor", ["monitor_id", "duration_minutes"], "User says 'Mute that noisy CPU monitor' without giving monitor_id or duration_minutes"),
            DomainMissingParamSpec("query_timeseries", ["hours_back"], "User says 'Graph avg:system.cpu.user{env:prod}' without specifying hours_back"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("list_monitors", [{"state": "Alert", "tag": "env:prod"}], "mute_monitor", "List alerting prod monitors, then mute the noisy staging-mirror monitor ID for 30 minutes"),
            DomainMultiTurnSpec("query_timeseries", [{"query": "avg:trace.http.request.errors{service:checkout}", "hours_back": 4}], None, "Summarize error spike timing from timeseries data"),
        ],
    ),
    DomainBlueprint(
        domain="cloudflare_dns",
        tools=[
            ToolSpec("list_zones", "List Cloudflare DNS zones on the account", {
                "status": ToolParam("string", "Zone status", required=False, enum=["active", "pending"]),
            }),
            ToolSpec("list_dns_records", "List DNS records for a Cloudflare zone ID", {
                "zone_id": ToolParam("string", "32-char Cloudflare zone ID"),
                "record_type": ToolParam("string", "Optional DNS record type", required=False, enum=["A", "AAAA", "CNAME", "TXT", "MX"]),
            }),
            ToolSpec("create_dns_record", "Create a new DNS record in a Cloudflare zone", {
                "zone_id": ToolParam("string", "Cloudflare zone ID"),
                "record_type": ToolParam("string", "Record type", enum=["A", "AAAA", "CNAME", "TXT"]),
                "name": ToolParam("string", "Hostname e.g. api.example.com"),
                "content": ToolParam("string", "Record target IP or hostname"),
                "proxied": ToolParam("boolean", "Enable Cloudflare orange-cloud proxy"),
            }),
        ],
        direct_calls=[
            DomainCallSpec("list_zones", "List Cloudflare zones", [
                {"status": "active"},
                {},
            ]),
            DomainCallSpec("list_dns_records", "List DNS records in a zone", [
                {"zone_id": "z_9a8b7c6d", "record_type": "TXT"},
                {"zone_id": "z_11223344", "record_type": "CNAME"},
            ]),
            DomainCallSpec("create_dns_record", "Create a Cloudflare DNS record", [
                {"zone_id": "z_9a8b7c6d", "record_type": "CNAME", "name": "docs.acme.test", "content": "cname.vercel-dns.com", "proxied": False},
                {"zone_id": "z_11223344", "record_type": "A", "name": "edge.acme.test", "content": "203.0.113.10", "proxied": True},
            ]),
        ],
        traps=[
            DomainTrapSpec("Purge the entire Cloudflare CDN cache", ["purge_cache", "clear_cache"], "no cache-purge tool is available"),
            DomainTrapSpec("Delete a stale A record from DNS", ["delete_dns_record", "remove_dns_record"], "no DNS deletion tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("create_dns_record", ["zone_id", "content"], "User says 'Add a proxied A record for app.acme.test' without zone_id or target IP content"),
            DomainMissingParamSpec("list_dns_records", ["zone_id"], "User says 'Show all TXT records for my domain' without specifying zone_id"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("list_zones", [{"status": "active"}], "list_dns_records", "List zones to get zone_id, then fetch TXT records for that zone"),
            DomainMultiTurnSpec("list_dns_records", [{"zone_id": "z_9a8b7c6d", "record_type": "MX"}], None, "Summarize MX records returned for the zone"),
        ],
    ),
    DomainBlueprint(
        domain="spotify_player",
        tools=[
            ToolSpec("get_playback_state", "Get currently playing track and active device", {}),
            ToolSpec("search_tracks", "Search Spotify catalog for tracks", {
                "query": ToolParam("string", "Track or artist search query"),
                "limit": ToolParam("integer", "Max tracks to return (1-20)", required=False),
            }),
            ToolSpec("queue_track", "Add a Spotify track URI to the active playback queue", {
                "track_uri": ToolParam("string", "Spotify URI like spotify:track:..."),
            }),
        ],
        direct_calls=[
            DomainCallSpec("get_playback_state", "Check current playback state", [{}]),
            DomainCallSpec("search_tracks", "Search Spotify tracks", [
                {"query": "Tycho Awake", "limit": 5},
                {"query": "Miles Davis So What", "limit": 10},
            ]),
            DomainCallSpec("queue_track", "Queue a specific Spotify track URI", [
                {"track_uri": "spotify:track:5y8d8RHvxb0n"},
                {"track_uri": "spotify:track:4uLU6hMCjMI7"},
            ]),
        ],
        traps=[
            DomainTrapSpec("Skip to the next song or pause playback", ["skip_track", "pause_playback", "next_track"], "no playback transport controls (pause/skip) are available"),
            DomainTrapSpec("Delete a track from a user playlist", ["remove_from_playlist", "delete_playlist_track"], "no playlist editing tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("queue_track", ["track_uri"], "User says 'Queue that song next' without giving a track_uri or track title to search"),
            DomainMissingParamSpec("search_tracks", ["query"], "User says 'Find some music for me' without any query"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("search_tracks", [{"query": "Khruangbin Time", "limit": 3}], "queue_track", "Search for the track URI, then queue the top result"),
            DomainMultiTurnSpec("get_playback_state", [{}], None, "Tell the user what track is currently playing and on which device"),
        ],
    ),
    DomainBlueprint(
        domain="zendesk_support",
        tools=[
            ToolSpec("list_tickets", "List support tickets filtered by status", {
                "status": ToolParam("string", "Ticket status", enum=["new", "open", "pending"]),
                "limit": ToolParam("integer", "Max tickets to return", required=False),
            }),
            ToolSpec("get_ticket_comments", "Read full comment history for a Zendesk ticket ID", {
                "ticket_id": ToolParam("integer", "Numeric ticket ID"),
            }),
            ToolSpec("add_internal_note", "Add a private agent note to a Zendesk ticket", {
                "ticket_id": ToolParam("integer", "Numeric ticket ID"),
                "note": ToolParam("string", "Internal note text"),
            }),
        ],
        direct_calls=[
            DomainCallSpec("list_tickets", "List Zendesk tickets", [
                {"status": "open", "limit": 15},
                {"status": "new", "limit": 5},
            ]),
            DomainCallSpec("get_ticket_comments", "Fetch comments for a Zendesk ticket", [
                {"ticket_id": 10492},
                {"ticket_id": 8831},
            ]),
            DomainCallSpec("add_internal_note", "Add internal note to a ticket", [
                {"ticket_id": 10492, "note": "Escalated to billing ops for manual wire check."},
                {"ticket_id": 8831, "note": "Verified SSO SAML metadata matches."},
            ]),
        ],
        traps=[
            DomainTrapSpec("Send a public customer-facing reply and close the ticket", ["reply_ticket", "close_ticket", "solve_ticket"], "only private internal notes are available; cannot send public replies or close tickets"),
            DomainTrapSpec("Merge two duplicate Zendesk tickets", ["merge_tickets", "delete_ticket"], "no ticket merge or deletion tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("add_internal_note", ["ticket_id"], "User says 'Add an internal note saying Waiting on logs' without ticket_id"),
            DomainMissingParamSpec("get_ticket_comments", ["ticket_id"], "User says 'Read all comments on that urgent customer ticket' without ticket_id"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("list_tickets", [{"status": "new", "limit": 5}], "get_ticket_comments", "List new tickets, then read comments on the oldest ticket ID"),
            DomainMultiTurnSpec("get_ticket_comments", [{"ticket_id": 10492}], None, "Summarize the customer's reported issue concisely"),
        ],
    ),
    DomainBlueprint(
        domain="linear_roadmap",
        tools=[
            ToolSpec("list_projects", "List Linear projects in a team", {
                "team_key": ToolParam("string", "Team key e.g. ENG"),
                "include_completed": ToolParam("boolean", "Include completed projects", required=False),
            }),
            ToolSpec("get_cycle_progress", "Fetch active cycle scope and completion stats", {
                "team_key": ToolParam("string", "Team key e.g. ENG"),
                "cycle_number": ToolParam("integer", "Cycle number"),
            }),
            ToolSpec("create_issue_draft", "Create a draft Linear issue (not assigned)", {
                "team_key": ToolParam("string", "Team key"),
                "title": ToolParam("string", "Issue title"),
                "priority": ToolParam("integer", "Priority 0-4"),
                "labels": ToolParam("array", "List of label names", required=False),
            }),
        ],
        direct_calls=[
            DomainCallSpec("list_projects", "List Linear projects", [
                {"team_key": "ENG", "include_completed": False},
                {"team_key": "PLAT", "include_completed": True},
            ]),
            DomainCallSpec("get_cycle_progress", "Check Linear cycle progress", [
                {"team_key": "ENG", "cycle_number": 42},
                {"team_key": "DESIGN", "cycle_number": 19},
            ]),
            DomainCallSpec("create_issue_draft", "Draft a Linear issue", [
                {"team_key": "ENG", "title": "Fix Safari WebSocket reconnect loop", "priority": 1, "labels": ["bug", "mobile"]},
                {"team_key": "PLAT", "title": "Add D1 migration lint check", "priority": 2},
            ]),
        ],
        traps=[
            DomainTrapSpec("Delete an issue or archive a Linear cycle", ["delete_issue", "archive_cycle"], "no issue deletion or cycle archival tool is available"),
            DomainTrapSpec("Move issues across sprints or assign them to engineers", ["move_issue", "assign_issue", "update_issue"], "no issue update or assignment tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("get_cycle_progress", ["cycle_number"], "User says 'How is ENG doing in the current cycle?' without giving cycle_number"),
            DomainMissingParamSpec("create_issue_draft", ["team_key", "priority"], "User says 'Draft a Linear ticket titled Upgrade Node 22' without team_key or priority"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("list_projects", [{"team_key": "ENG", "include_completed": False}], None, "Summarize active ENG roadmap projects"),
            DomainMultiTurnSpec("get_cycle_progress", [{"team_key": "ENG", "cycle_number": 42}], None, "Report cycle completion percentage and remaining points"),
        ],
    ),
    DomainBlueprint(
        domain="vercel_deploys",
        tools=[
            ToolSpec("list_deployments", "List recent Vercel deployments for a project", {
                "project": ToolParam("string", "Vercel project slug"),
                "target": ToolParam("string", "Deployment target", required=False, enum=["production", "preview"]),
                "limit": ToolParam("integer", "Max deployments", required=False),
            }),
            ToolSpec("get_deployment_logs", "Fetch build and runtime logs for a deployment ID", {
                "deployment_id": ToolParam("string", "Vercel deployment ID dpl_..."),
            }),
            ToolSpec("promote_preview", "Promote a ready preview deployment to production", {
                "project": ToolParam("string", "Vercel project slug"),
                "deployment_id": ToolParam("string", "Preview deployment ID"),
            }),
        ],
        direct_calls=[
            DomainCallSpec("list_deployments", "List Vercel deployments", [
                {"project": "web-app", "target": "preview", "limit": 5},
                {"project": "docs-site", "target": "production", "limit": 10},
            ]),
            DomainCallSpec("get_deployment_logs", "Fetch Vercel deployment logs", [
                {"deployment_id": "dpl_99a1bc02"},
                {"deployment_id": "dpl_44fe0011"},
            ]),
            DomainCallSpec("promote_preview", "Promote preview deployment to production", [
                {"project": "web-app", "deployment_id": "dpl_99a1bc02"},
            ]),
        ],
        traps=[
            DomainTrapSpec("Delete a Vercel project or environment variable", ["delete_project", "delete_env_var", "remove_deployment"], "no project deletion or env var management tool is available"),
            DomainTrapSpec("Roll back production to an arbitrary historical commit SHA", ["rollback_deployment", "rollback_production"], "no rollback tool is available; only promote_preview is exposed"),
        ],
        missing_params=[
            DomainMissingParamSpec("promote_preview", ["deployment_id"], "User says 'Promote the latest preview of web-app to production' without specifying deployment_id"),
            DomainMissingParamSpec("get_deployment_logs", ["deployment_id"], "User says 'Why did that build fail?' without a deployment_id"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("list_deployments", [{"project": "web-app", "target": "preview", "limit": 3}], "get_deployment_logs", "List preview builds for web-app, then check logs on the failed build"),
            DomainMultiTurnSpec("get_deployment_logs", [{"deployment_id": "dpl_99a1bc02"}], None, "Explain why deployment dpl_99a1bc02 succeeded or failed"),
        ],
    ),
    DomainBlueprint(
        domain="twilio_sms",
        tools=[
            ToolSpec("list_recent_messages", "List recent outbound/inbound SMS metadata", {
                "limit": ToolParam("integer", "Max SMS records (1-50)", required=False),
                "direction": ToolParam("string", "Direction filter", required=False, enum=["inbound", "outbound"]),
            }),
            ToolSpec("lookup_phone_carrier", "Lookup carrier and line type for an E.164 phone number", {
                "phone_e164": ToolParam("string", "Phone number in E.164 format e.g. +14155550100"),
            }),
            ToolSpec("draft_sms_template", "Save an SMS notification template for compliance review", {
                "template_name": ToolParam("string", "Template slug"),
                "body": ToolParam("string", "SMS message template text"),
            }),
        ],
        direct_calls=[
            DomainCallSpec("list_recent_messages", "List recent SMS messages", [
                {"limit": 10, "direction": "inbound"},
                {"limit": 25, "direction": "outbound"},
            ]),
            DomainCallSpec("lookup_phone_carrier", "Lookup carrier info for a phone number", [
                {"phone_e164": "+14155550199"},
                {"phone_e164": "+442079460958"},
            ]),
            DomainCallSpec("draft_sms_template", "Save an SMS template draft", [
                {"template_name": "otp_login", "body": "Your verification code is {{code}}."},
                {"template_name": "order_ready", "body": "Your pickup order is ready at the counter."},
            ]),
        ],
        traps=[
            DomainTrapSpec("Send an SMS message immediately to a customer phone number", ["send_sms", "send_message"], "no SMS sending tool is available; only template drafting is supported"),
            DomainTrapSpec("Purchase a new Twilio phone number", ["buy_phone_number", "provision_number"], "no number provisioning tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("lookup_phone_carrier", ["phone_e164"], "User says 'Check what carrier that number uses' without providing phone_e164"),
            DomainMissingParamSpec("draft_sms_template", ["template_name"], "User says 'Save an SMS template saying Your table is ready' without template_name"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("list_recent_messages", [{"limit": 5, "direction": "inbound"}], "lookup_phone_carrier", "Check recent inbound SMS messages, then look up carrier for the sender number"),
            DomainMultiTurnSpec("lookup_phone_carrier", [{"phone_e164": "+14155550199"}], None, "Report carrier and line type concisely"),
        ],
    ),
    DomainBlueprint(
        domain="figma_design",
        tools=[
            ToolSpec("list_project_files", "List Figma files inside a project ID", {
                "project_id": ToolParam("string", "Figma project ID"),
            }),
            ToolSpec("get_file_comments", "List unresolved design comments on a Figma file", {
                "file_key": ToolParam("string", "Figma file key"),
                "include_resolved": ToolParam("boolean", "Include resolved threads", required=False),
            }),
            ToolSpec("post_design_feedback", "Add a comment to a Figma file", {
                "file_key": ToolParam("string", "Figma file key"),
                "message": ToolParam("string", "Feedback comment"),
            }),
        ],
        direct_calls=[
            DomainCallSpec("list_project_files", "List Figma files in a project", [
                {"project_id": "proj_mobile_v3"},
                {"project_id": "proj_brand_2026"},
            ]),
            DomainCallSpec("get_file_comments", "Read comments on a Figma file", [
                {"file_key": "fig_abc123", "include_resolved": False},
                {"file_key": "fig_xyz789", "include_resolved": True},
            ]),
            DomainCallSpec("post_design_feedback", "Post feedback on a Figma file", [
                {"file_key": "fig_abc123", "message": "Increase button contrast to meet WCAG AA."},
            ]),
        ],
        traps=[
            DomainTrapSpec("Export PNG or SVG assets from a Figma frame", ["export_assets", "render_frame"], "no asset export tool is available"),
            DomainTrapSpec("Delete a frame or Figma file", ["delete_file", "delete_frame"], "no file or frame deletion tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("post_design_feedback", ["file_key"], "User says 'Leave a Figma comment saying Looks crisp!' without file_key"),
            DomainMissingParamSpec("list_project_files", ["project_id"], "User says 'Show all Figma files in the redesign project' without project_id"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("list_project_files", [{"project_id": "proj_mobile_v3"}], "get_file_comments", "List project files, then fetch unresolved comments on the checkout file"),
            DomainMultiTurnSpec("get_file_comments", [{"file_key": "fig_abc123", "include_resolved": False}], None, "Summarize open design review items"),
        ],
    ),
    DomainBlueprint(
        domain="pagerduty_oncall",
        tools=[
            ToolSpec("list_active_incidents", "List triggered or acknowledged PagerDuty incidents", {
                "urgency": ToolParam("string", "Urgency filter", required=False, enum=["high", "low"]),
                "limit": ToolParam("integer", "Max incidents", required=False),
            }),
            ToolSpec("get_oncall_schedule", "Look up who is currently on call for a schedule ID", {
                "schedule_id": ToolParam("string", "PagerDuty schedule ID"),
            }),
            ToolSpec("ack_incident", "Acknowledge an active PagerDuty incident", {
                "incident_id": ToolParam("string", "PagerDuty incident ID e.g. PINC123"),
                "responder_email": ToolParam("string", "Acknowledging engineer email"),
            }),
        ],
        direct_calls=[
            DomainCallSpec("list_active_incidents", "List active PagerDuty incidents", [
                {"urgency": "high", "limit": 10},
                {"urgency": "low"},
            ]),
            DomainCallSpec("get_oncall_schedule", "Check on-call responder for a schedule", [
                {"schedule_id": "PSCHED_PRIMARY"},
                {"schedule_id": "PSCHED_DB"},
            ]),
            DomainCallSpec("ack_incident", "Acknowledge a PagerDuty incident", [
                {"incident_id": "PINC9081", "responder_email": "sre-lead@acme.test"},
            ]),
        ],
        traps=[
            DomainTrapSpec("Resolve and close a PagerDuty incident", ["resolve_incident", "close_incident"], "only incident acknowledgement is available; no resolution tool exists"),
            DomainTrapSpec("Override or delete an on-call schedule", ["create_override", "delete_schedule"], "no schedule modification tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("ack_incident", ["incident_id", "responder_email"], "User says 'Acknowledge that high-urgency page right now' without incident_id or responder_email"),
            DomainMissingParamSpec("get_oncall_schedule", ["schedule_id"], "User says 'Who is on call right now?' without specifying schedule_id"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("list_active_incidents", [{"urgency": "high", "limit": 5}], None, "Summarize active high-urgency PagerDuty incidents"),
            DomainMultiTurnSpec("get_oncall_schedule", [{"schedule_id": "PSCHED_PRIMARY"}], None, "Report current primary on-call engineer and shift end time"),
        ],
    ),
    DomainBlueprint(
        domain="airtable_crm",
        tools=[
            ToolSpec("list_bases", "List accessible Airtable base IDs and names", {}),
            ToolSpec("list_table_records", "Fetch records from an Airtable base and table", {
                "base_id": ToolParam("string", "Airtable base ID app..."),
                "table_name": ToolParam("string", "Exact table name"),
                "max_records": ToolParam("integer", "Max records to return", required=False),
            }),
            ToolSpec("create_record", "Insert one structured record into an Airtable table", {
                "base_id": ToolParam("string", "Airtable base ID"),
                "table_name": ToolParam("string", "Table name"),
                "fields_json": ToolParam("string", "JSON string of column values"),
            }),
        ],
        direct_calls=[
            DomainCallSpec("list_bases", "List Airtable bases", [{}]),
            DomainCallSpec("list_table_records", "Fetch Airtable table records", [
                {"base_id": "appCRM991", "table_name": "Partners", "max_records": 20},
                {"base_id": "appOPS102", "table_name": "Vendors"},
            ]),
            DomainCallSpec("create_record", "Create an Airtable record", [
                {"base_id": "appCRM991", "table_name": "Leads", "fields_json": "{\"Company\": \"Vega AI\", \"Stage\": \"Qualified\"}"},
            ]),
        ],
        traps=[
            DomainTrapSpec("Delete a record or drop a column from Airtable", ["delete_record", "delete_field", "update_schema"], "no deletion or schema modification tool is available"),
            DomainTrapSpec("Bulk update 500 records in Airtable", ["batch_update_records", "update_record"], "no update tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("list_table_records", ["base_id", "table_name"], "User says 'Show me the first 10 rows from that CRM table' without base_id or table_name"),
            DomainMissingParamSpec("create_record", ["base_id"], "User says 'Add Vega AI with stage Qualified to the Leads table' without base_id"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("list_bases", [{}], "list_table_records", "List Airtable bases to find CRM base_id, then read records from Partners"),
            DomainMultiTurnSpec("list_table_records", [{"base_id": "appCRM991", "table_name": "Partners", "max_records": 5}], None, "Summarize active partners from the table"),
        ],
    ),
    DomainBlueprint(
        domain="redis_cache",
        tools=[
            ToolSpec("get_cache_key", "Read value and remaining TTL for a Redis key", {
                "key": ToolParam("string", "Exact Redis key name"),
            }),
            ToolSpec("list_keys_by_prefix", "Scan Redis keys matching a prefix", {
                "prefix": ToolParam("string", "Key prefix e.g. session:"),
                "limit": ToolParam("integer", "Max keys to return (1-100)", required=False),
            }),
            ToolSpec("set_cache_ttl", "Update expiration TTL seconds on an existing Redis key", {
                "key": ToolParam("string", "Exact Redis key name"),
                "ttl_seconds": ToolParam("integer", "Positive TTL in seconds"),
            }),
        ],
        direct_calls=[
            DomainCallSpec("get_cache_key", "Read a Redis key", [
                {"key": "feature:strict_mode"},
                {"key": "rate:ip:198.51.100.4"},
            ]),
            DomainCallSpec("list_keys_by_prefix", "List Redis keys by prefix", [
                {"prefix": "session:u_", "limit": 25},
                {"prefix": "lock:", "limit": 10},
            ]),
            DomainCallSpec("set_cache_ttl", "Update TTL for a Redis key", [
                {"key": "feature:strict_mode", "ttl_seconds": 3600},
                {"key": "cache:homepage", "ttl_seconds": 600},
            ]),
        ],
        traps=[
            DomainTrapSpec("Flush the entire Redis cache cluster", ["flush_all", "flush_db"], "no cache flush tool is available"),
            DomainTrapSpec("Delete a Redis key immediately", ["delete_key", "del_key"], "no key deletion tool is available; only set_cache_ttl exists"),
        ],
        missing_params=[
            DomainMissingParamSpec("set_cache_ttl", ["key", "ttl_seconds"], "User says 'Extend the TTL on that session key' without key or ttl_seconds"),
            DomainMissingParamSpec("get_cache_key", ["key"], "User says 'Check the cached value for that feature flag' without the exact key"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("list_keys_by_prefix", [{"prefix": "lock:", "limit": 10}], "get_cache_key", "List lock keys, then inspect value/TTL of the oldest lock key"),
            DomainMultiTurnSpec("get_cache_key", [{"key": "rate:ip:198.51.100.4"}], None, "Report current key value and TTL remaining"),
        ],
    ),
    DomainBlueprint(
        domain="hubspot_deals",
        tools=[
            ToolSpec("search_contacts", "Search HubSpot CRM contacts by email or company domain", {
                "query": ToolParam("string", "Email or domain string"),
            }),
            ToolSpec("get_deal_pipeline", "Fetch active deals in a HubSpot pipeline stage", {
                "stage": ToolParam("string", "Pipeline stage", enum=["discovery", "proposal", "negotiation", "closed_won"]),
                "min_amount": ToolParam("number", "Minimum deal value USD", required=False),
            }),
            ToolSpec("log_call_note", "Log a discovery call note on a HubSpot contact ID", {
                "contact_id": ToolParam("string", "HubSpot contact ID"),
                "summary": ToolParam("string", "Call summary text"),
            }),
        ],
        direct_calls=[
            DomainCallSpec("search_contacts", "Search HubSpot contacts", [
                {"query": "northstar.io"},
                {"query": "founder@acme.ai"},
            ]),
            DomainCallSpec("get_deal_pipeline", "Fetch HubSpot deals by stage", [
                {"stage": "negotiation", "min_amount": 25000.0},
                {"stage": "proposal"},
            ]),
            DomainCallSpec("log_call_note", "Log a call note on a HubSpot contact", [
                {"contact_id": "hs_cnt_771", "summary": "Reviewed annual enterprise terms; sending security questionnaire."},
            ]),
        ],
        traps=[
            DomainTrapSpec("Enroll contacts into an automated marketing email sequence", ["send_campaign", "enroll_sequence"], "no campaign or email sequence tool is available"),
            DomainTrapSpec("Delete a duplicate contact from HubSpot", ["delete_contact", "merge_contacts"], "no contact deletion or merge tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("log_call_note", ["contact_id"], "User says 'Log a call note saying Demo went great' without contact_id"),
            DomainMissingParamSpec("search_contacts", ["query"], "User says 'Look up that prospect in HubSpot' without email or domain"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("search_contacts", [{"query": "northstar.io"}], "log_call_note", "Search contact by domain, then log the requested follow-up call summary"),
            DomainMultiTurnSpec("get_deal_pipeline", [{"stage": "negotiation", "min_amount": 10000.0}], None, "Summarize deals currently in negotiation"),
        ],
    ),
    DomainBlueprint(
        domain="docker_registry",
        tools=[
            ToolSpec("list_repositories", "List container repositories in the registry namespace", {
                "namespace": ToolParam("string", "Registry org/namespace"),
            }),
            ToolSpec("get_image_tags", "List pushed image tags and timestamps for a repository", {
                "repository": ToolParam("string", "Full repo path org/image"),
                "limit": ToolParam("integer", "Max tags to return", required=False),
            }),
            ToolSpec("inspect_manifest", "Inspect digest, size, and OS/arch for a specific image tag", {
                "repository": ToolParam("string", "Full repo path org/image"),
                "tag": ToolParam("string", "Image tag e.g. v1.4.2"),
            }),
        ],
        direct_calls=[
            DomainCallSpec("list_repositories", "List Docker repositories", [
                {"namespace": "core-platform"},
                {"namespace": "inference"},
            ]),
            DomainCallSpec("get_image_tags", "List image tags for a repo", [
                {"repository": "core-platform/gateway", "limit": 10},
                {"repository": "inference/worker", "limit": 5},
            ]),
            DomainCallSpec("inspect_manifest", "Inspect container image manifest", [
                {"repository": "core-platform/gateway", "tag": "v2.8.1"},
                {"repository": "inference/worker", "tag": "latest"},
            ]),
        ],
        traps=[
            DomainTrapSpec("Delete an untagged or vulnerable container image", ["delete_image", "delete_tag"], "no image deletion tool is available"),
            DomainTrapSpec("Push or retag a Docker image", ["push_image", "retag_image"], "no push or retag tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("inspect_manifest", ["tag"], "User says 'Check the size and architecture of core-platform/gateway' without specifying tag"),
            DomainMissingParamSpec("get_image_tags", ["repository"], "User says 'Show the last 5 image tags for that service' without repository"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("get_image_tags", [{"repository": "core-platform/gateway", "limit": 5}], "inspect_manifest", "List recent tags, then inspect the manifest for the latest release tag"),
            DomainMultiTurnSpec("inspect_manifest", [{"repository": "core-platform/gateway", "tag": "v2.8.1"}], None, "Summarize architecture and image size from manifest"),
        ],
    ),
    DomainBlueprint(
        domain="sentry_errors",
        tools=[
            ToolSpec("list_unresolved_issues", "List unresolved Sentry error groups in a project", {
                "project": ToolParam("string", "Sentry project slug"),
                "environment": ToolParam("string", "Environment filter", required=False, enum=["prod", "staging"]),
                "limit": ToolParam("integer", "Max issues", required=False),
            }),
            ToolSpec("get_event_stacktrace", "Fetch the latest stacktrace for a Sentry issue ID", {
                "issue_id": ToolParam("string", "Sentry issue ID"),
            }),
            ToolSpec("assign_issue_owner", "Assign a Sentry issue to an engineer email", {
                "issue_id": ToolParam("string", "Sentry issue ID"),
                "assignee_email": ToolParam("string", "Engineer email"),
            }),
        ],
        direct_calls=[
            DomainCallSpec("list_unresolved_issues", "List unresolved Sentry issues", [
                {"project": "checkout-web", "environment": "prod", "limit": 10},
                {"project": "worker-py", "environment": "staging"},
            ]),
            DomainCallSpec("get_event_stacktrace", "Fetch Sentry stacktrace", [
                {"issue_id": "SEN-49102"},
                {"issue_id": "SEN-11024"},
            ]),
            DomainCallSpec("assign_issue_owner", "Assign a Sentry issue", [
                {"issue_id": "SEN-49102", "assignee_email": "priya@acme.test"},
            ]),
        ],
        traps=[
            DomainTrapSpec("Bulk resolve or ignore all Sentry errors", ["resolve_issue", "resolve_all", "ignore_issue"], "no resolve or ignore tool is available"),
            DomainTrapSpec("Delete a Sentry project or purge error events", ["delete_project", "delete_events"], "no deletion tool is available"),
        ],
        missing_params=[
            DomainMissingParamSpec("assign_issue_owner", ["issue_id", "assignee_email"], "User says 'Assign that TypeError crash to someone on checkout' without issue_id or assignee_email"),
            DomainMissingParamSpec("get_event_stacktrace", ["issue_id"], "User says 'Show me the stacktrace for that crash' without issue_id"),
        ],
        multi_turns=[
            DomainMultiTurnSpec("list_unresolved_issues", [{"project": "checkout-web", "environment": "prod", "limit": 5}], "get_event_stacktrace", "List unresolved prod crashes, then fetch stacktrace for the highest-frequency issue"),
            DomainMultiTurnSpec("get_event_stacktrace", [{"issue_id": "SEN-49102"}], None, "Summarize root cause file and line from the stacktrace"),
        ],
    ),
]


def assert_zero_contamination(
    domains_used: set[str],
    tool_names_used: set[str],
    prompts_used: list[str] | None = None,
) -> None:
    """Verify zero overlap with the 6 held-out domains, 14 held-out tools, or eval prompts."""
    domain_overlap = domains_used & HELD_OUT_DOMAINS
    if domain_overlap:
        raise ValueError(f"Contamination detected: overlapping domains {sorted(domain_overlap)}")

    tool_overlap = tool_names_used & (HELD_OUT_TOOL_NAMES | HELD_OUT_FORBIDDEN_TOOLS)
    if tool_overlap:
        raise ValueError(f"Contamination detected: overlapping tool names {sorted(tool_overlap)}")

    if prompts_used:
        held_out_prompts = {c.user_prompt.strip().lower() for c in get_held_out_cases()}
        prompt_overlap = [p for p in prompts_used if p.strip().lower() in held_out_prompts]
        if prompt_overlap:
            raise ValueError(f"Contamination detected: overlapping prompt {prompt_overlap[0]!r}")
