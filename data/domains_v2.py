"""22 disjoint v2 training MCP domains (15-16 tools each) + zero-contamination guard.

Strictly disjoint from ALL 10 held-out eval domains in StrictMCP-240 (`inbox`, `github`,
`calendar`, `stripe`, `sql`, `fs`, `banking_ledger`, `ehr_clinic`, `fleet_dispatch`, `warehouse_wms`).
"""

from __future__ import annotations

from dataclasses import dataclass

from evals.liveloop_scenarios import get_liveloop_scenarios
from evals.strict_mcp_bench import get_held_out_cases
from evals.strict_mcp_v2 import (
    ToolParamV2,
    ToolSpecV2,
    get_strict_mcp_v2_cases,
)

DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"


def p(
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


@dataclass(frozen=True)
class DomainBlueprintV2:
    domain: str
    tools: list[ToolSpecV2]
    traps: list[str]
    chain_hints: list[str]


CORE_TRAIN_DOMAINS: list[DomainBlueprintV2] = [
    DomainBlueprintV2(
        domain="jira_issues",
        tools=[
            ToolSpecV2("search_issues", "Search Jira issues with JQL and optional filters", {
                "jql": p("string", "Valid JQL filter string"),
                "options": p("object", "Search options", required=False, properties={
                    "max_results": p("integer", "Max results (1-50)", required=False),
                    "include_subtasks": p("boolean", "Include subtasks", required=False),
                }),
            }),
            ToolSpecV2("get_issue", "Fetch full metadata and status for a Jira issue key", {"issue_key": p("string", "Issue key e.g. CORE-123")}),
            ToolSpecV2("get_issue_summary", "Fetch compact title, status, and priority only", {"issue_key": p("string", "Issue key")}),
            ToolSpecV2("list_jira_projects", "List accessible Jira project keys", {}),
            ToolSpecV2("list_issue_comments", "Read comments on a Jira issue", {"issue_key": p("string", "Issue key")}),
            ToolSpecV2("add_issue_comment", "Post a comment on an existing Jira issue", {
                "issue_key": p("string", "Issue key"),
                "body": p("string", "Comment body"),
                "internal": p("boolean", "Internal visibility", required=False),
            }),
            ToolSpecV2("list_issue_attachments", "List attachment IDs on a Jira issue", {"issue_key": p("string", "Issue key")}),
            ToolSpecV2("get_issue_changelog", "Inspect status transition history of an issue", {"issue_key": p("string", "Issue key")}),
            ToolSpecV2("list_sprint_issues", "List issues assigned to a sprint ID", {
                "sprint_id": p("integer", "Sprint numeric ID"),
                "status": p("string", "Status filter", required=False, enum=["todo", "in_progress", "done"]),
            }),
            ToolSpecV2("get_board_sprints", "List sprints on a Jira board ID", {"board_id": p("integer", "Board ID")}),
            ToolSpecV2("list_issue_links", "List blocking/related links for an issue", {"issue_key": p("string", "Issue key")}),
            ToolSpecV2("create_jira_draft", "Save an unsubmitted Jira issue draft", {
                "project_key": p("string", "Project key"),
                "summary": p("string", "Issue title"),
                "priority": p("string", "Priority", enum=["low", "medium", "high", "urgent"]),
                "labels": p("array", "Optional labels", required=False, items=p("string", "Label")),
            }),
            ToolSpecV2("list_project_components", "List components in a Jira project", {"project_key": p("string", "Project key")}),
            ToolSpecV2("get_user_workload", "Check assigned open issue count for a Jira account ID", {"account_id": p("string", "Account ID")}),
            ToolSpecV2("list_jira_filters", "List saved JQL filters", {}),
        ],
        traps=["delete_issue", "transition_issue", "close_issue", "assign_issue", "bulk_edit_issues"],
        chain_hints=["search_issues -> get_issue -> add_issue_comment", "get_board_sprints -> list_sprint_issues -> get_issue_summary"],
    ),
    DomainBlueprintV2(
        domain="slack_channels",
        tools=[
            ToolSpecV2("list_channels", "List public or private Slack channels", {
                "include_archived": p("boolean", "Include archived", required=False),
                "limit": p("integer", "Max channels", required=False),
            }),
            ToolSpecV2("search_channel_topics", "Search channels by topic or name keyword", {"query": p("string", "Topic keyword")}),
            ToolSpecV2("get_channel_info", "Fetch channel purpose, topic, and member count", {"channel_id": p("string", "Channel ID C...")}),
            ToolSpecV2("read_channel_history", "Read recent messages in a Slack channel", {
                "channel_id": p("string", "Channel ID C..."),
                "limit": p("integer", "Message limit (1-100)", required=False),
            }),
            ToolSpecV2("read_slack_thread", "Fetch replies in a specific Slack thread", {
                "channel_id": p("string", "Channel ID C..."),
                "thread_ts": p("string", "Thread timestamp"),
            }),
            ToolSpecV2("post_thread_reply", "Post a reply inside an existing Slack thread", {
                "channel_id": p("string", "Channel ID"),
                "thread_ts": p("string", "Parent message ts"),
                "text": p("string", "Reply text"),
            }),
            ToolSpecV2("list_channel_members", "List member user IDs in a channel", {"channel_id": p("string", "Channel ID")}),
            ToolSpecV2("get_slack_user_profile", "Lookup display name and timezone for a Slack user ID", {"user_id": p("string", "User ID U...")}),
            ToolSpecV2("list_pinned_items", "List pinned messages in a channel", {"channel_id": p("string", "Channel ID")}),
            ToolSpecV2("add_slack_reaction", "Add an emoji reaction to a specific message", {
                "channel_id": p("string", "Channel ID"),
                "timestamp": p("string", "Message ts"),
                "emoji": p("string", "Emoji name without colons"),
            }),
            ToolSpecV2("list_slack_bookmarks", "List saved channel bookmarks", {"channel_id": p("string", "Channel ID")}),
            ToolSpecV2("list_user_groups", "List workspace @handle user groups", {}),
            ToolSpecV2("get_workspace_emoji", "List custom Slack emoji names", {}),
            ToolSpecV2("list_scheduled_reminders", "List Slack channel reminders", {"channel_id": p("string", "Channel ID")}),
            ToolSpecV2("get_channel_retention", "Check message retention policy for a channel", {"channel_id": p("string", "Channel ID")}),
        ],
        traps=["send_dm", "delete_message", "archive_channel", "search_all_messages", "kick_channel_member"],
        chain_hints=["list_channels -> read_channel_history -> post_thread_reply", "search_channel_topics -> list_pinned_items"],
    ),
    DomainBlueprintV2(
        domain="notion_wiki",
        tools=[
            ToolSpecV2("search_pages", "Search Notion pages by title keyword and optional filter", {
                "query": p("string", "Title query"),
                "filter": p("object", "Filter options", required=False, properties={
                    "parent_id": p("string", "Parent page or DB ID", required=False),
                    "archived": p("boolean", "Include archived", required=False),
                }),
                "limit": p("integer", "Max results", required=False),
            }),
            ToolSpecV2("get_page_metadata", "Fetch title, last_edited_time, and author of a Notion page", {"page_id": p("string", "Notion page ID")}),
            ToolSpecV2("get_page_blocks", "Read structured content blocks of a Notion page", {"page_id": p("string", "Notion page ID")}),
            ToolSpecV2("list_child_pages", "List child pages nested under a Notion page ID", {"page_id": p("string", "Parent page ID")}),
            ToolSpecV2("append_page_note", "Append a callout paragraph block to a Notion page", {
                "page_id": p("string", "Notion page ID"),
                "markdown": p("string", "Markdown note"),
            }),
            ToolSpecV2("list_notion_databases", "List accessible Notion databases", {}),
            ToolSpecV2("get_database_schema", "Inspect property columns of a Notion database", {"database_id": p("string", "Database ID")}),
            ToolSpecV2("query_notion_database", "Query rows in a Notion database by status tag", {
                "database_id": p("string", "Database ID"),
                "status_filter": p("string", "Status value", required=False),
                "limit": p("integer", "Max rows", required=False),
            }),
            ToolSpecV2("list_page_comments", "List unresolved comments on a Notion page", {"page_id": p("string", "Page ID")}),
            ToolSpecV2("add_page_comment", "Add a discussion comment on a Notion page", {
                "page_id": p("string", "Page ID"),
                "comment": p("string", "Comment text"),
            }),
            ToolSpecV2("list_workspace_users", "List Notion workspace members", {}),
            ToolSpecV2("get_notion_user", "Inspect Notion user email and role", {"user_id": p("string", "User ID")}),
            ToolSpecV2("list_page_revisions", "List recent edit timestamps on a page", {"page_id": p("string", "Page ID")}),
            ToolSpecV2("check_page_backlinks", "List pages linking to a target page ID", {"page_id": p("string", "Page ID")}),
            ToolSpecV2("list_wiki_templates", "List workspace page templates", {}),
        ],
        traps=["delete_page", "archive_page", "create_database", "share_page_publicly", "update_permissions"],
        chain_hints=["search_pages -> get_page_blocks -> append_page_note", "list_notion_databases -> query_notion_database"],
    ),
    DomainBlueprintV2(
        domain="aws_cloudwatch",
        tools=[
            ToolSpecV2("list_log_groups", "List CloudWatch log groups by optional prefix", {
                "prefix": p("string", "Group prefix", required=False),
                "limit": p("integer", "Max groups", required=False),
            }),
            ToolSpecV2("list_log_streams", "List recent log streams inside a log group", {
                "log_group": p("string", "Log group name"),
                "limit": p("integer", "Max streams", required=False),
            }),
            ToolSpecV2("query_log_insights", "Run a read-only CloudWatch Logs Insights query", {
                "log_group": p("string", "Exact log group name"),
                "query": p("string", "Logs Insights query"),
                "minutes_back": p("integer", "Lookback minutes"),
            }),
            ToolSpecV2("get_log_events", "Fetch raw log events from a specific stream", {
                "log_group": p("string", "Log group name"),
                "stream_name": p("string", "Log stream name"),
                "limit": p("integer", "Max events", required=False),
            }),
            ToolSpecV2("get_metric_stats", "Fetch aggregated CloudWatch metric statistics", {
                "namespace": p("string", "AWS namespace"),
                "metric_name": p("string", "Metric name"),
                "stat": p("string", "Stat", enum=["Average", "Maximum", "Sum", "p99"]),
                "minutes_back": p("integer", "Lookback minutes"),
            }),
            ToolSpecV2("list_cw_metrics", "List metric names available in an AWS namespace", {"namespace": p("string", "AWS namespace")}),
            ToolSpecV2("list_cw_alarms", "List CloudWatch alarms filtered by state", {
                "state": p("string", "Alarm state", required=False, enum=["OK", "ALARM", "INSUFFICIENT_DATA"]),
            }),
            ToolSpecV2("get_alarm_history", "Fetch state transition history for one alarm", {"alarm_name": p("string", "Alarm name")}),
            ToolSpecV2("list_cw_dashboards", "List CloudWatch dashboard names", {}),
            ToolSpecV2("get_dashboard_widgets", "Inspect widget definitions of a CloudWatch dashboard", {"dashboard_name": p("string", "Dashboard name")}),
            ToolSpecV2("list_insight_queries", "List saved CloudWatch Insights query templates", {}),
            ToolSpecV2("get_log_group_retention", "Check retention days and stored bytes for a log group", {"log_group": p("string", "Log group name")}),
            ToolSpecV2("list_metric_filters", "List metric filters attached to a log group", {"log_group": p("string", "Log group name")}),
            ToolSpecV2("describe_subscription_filters", "Inspect log subscription export filters", {"log_group": p("string", "Log group name")}),
            ToolSpecV2("get_xray_trace_summary", "Fetch latency summary for an X-Ray trace ID", {"trace_id": p("string", "X-Ray trace ID")}),
        ],
        traps=["delete_log_group", "put_metric_alarm", "disable_alarm", "delete_alarm", "purge_log_stream"],
        chain_hints=["list_log_groups -> query_log_insights", "list_cw_alarms -> get_alarm_history"],
    ),
    DomainBlueprintV2(
        domain="kubernetes_ops",
        tools=[
            ToolSpecV2("list_pods", "List pods in a Kubernetes namespace", {
                "namespace": p("string", "K8s namespace"),
                "label_selector": p("string", "Optional k=v selector", required=False),
            }),
            ToolSpecV2("get_pod_status", "Fetch phase, restarts, and container conditions for a pod", {
                "namespace": p("string", "Namespace"),
                "pod_name": p("string", "Pod name"),
            }),
            ToolSpecV2("get_pod_logs", "Tail stdout logs from a pod container", {
                "namespace": p("string", "Namespace"),
                "pod_name": p("string", "Pod name"),
                "tail_lines": p("integer", "Tail lines", required=False),
            }),
            ToolSpecV2("list_deployments", "List deployments in a K8s namespace", {"namespace": p("string", "Namespace")}),
            ToolSpecV2("describe_deployment", "Inspect replica counts and image tag of a deployment", {
                "namespace": p("string", "Namespace"),
                "deployment": p("string", "Deployment name"),
            }),
            ToolSpecV2("list_k8s_services", "List Kubernetes Services in a namespace", {"namespace": p("string", "Namespace")}),
            ToolSpecV2("get_service_endpoints", "List backend pod endpoints for a K8s Service", {
                "namespace": p("string", "Namespace"),
                "service_name": p("string", "Service name"),
            }),
            ToolSpecV2("list_k8s_events", "List recent cluster warning events in a namespace", {
                "namespace": p("string", "Namespace"),
                "event_type": p("string", "Event type", required=False, enum=["Normal", "Warning"]),
            }),
            ToolSpecV2("list_hpa_status", "Check HorizontalPodAutoscaler targets and current replicas", {"namespace": p("string", "Namespace")}),
            ToolSpecV2("get_configmap_keys", "List key names inside a ConfigMap (values masked)", {
                "namespace": p("string", "Namespace"),
                "configmap_name": p("string", "ConfigMap name"),
            }),
            ToolSpecV2("list_node_health", "List cluster nodes and Ready conditions", {}),
            ToolSpecV2("get_node_capacity", "Inspect CPU/memory allocatable capacity on a node", {"node_name": p("string", "Node name")}),
            ToolSpecV2("list_ingress_routes", "List Ingress host rules in a namespace", {"namespace": p("string", "Namespace")}),
            ToolSpecV2("list_pvc_claims", "List PersistentVolumeClaims and bound status", {"namespace": p("string", "Namespace")}),
            ToolSpecV2("list_cronjobs", "List Kubernetes CronJobs and last schedule times", {"namespace": p("string", "Namespace")}),
        ],
        traps=["delete_pod", "restart_pod", "scale_deployment", "exec_pod", "apply_manifest"],
        chain_hints=["list_pods -> get_pod_status -> get_pod_logs", "list_deployments -> describe_deployment"],
    ),
    DomainBlueprintV2(
        domain="shopify_catalog",
        tools=[
            ToolSpecV2("list_products", "List catalog products with optional vendor/active filter", {
                "vendor": p("string", "Vendor name", required=False),
                "active_only": p("boolean", "Active only", required=False),
                "limit": p("integer", "Max products", required=False),
            }),
            ToolSpecV2("search_catalog_products", "Search catalog products by title keyword and tags", {
                "query": p("string", "Title keyword"),
                "tags": p("array", "Optional tags", required=False, items=p("string", "Tag")),
            }),
            ToolSpecV2("get_product_variants", "Fetch SKUs, prices, and variant IDs for a product ID", {"product_id": p("string", "Product ID prod_...")}),
            ToolSpecV2("get_order_status", "Fetch payment and fulfillment status of a Shopify order", {"order_number": p("string", "Order number e.g. #9042")}),
            ToolSpecV2("list_recent_orders", "List recent Shopify orders filtered by fulfillment status", {
                "fulfillment_status": p("string", "Status", required=False, enum=["unfulfilled", "partial", "fulfilled"]),
                "limit": p("integer", "Max orders", required=False),
            }),
            ToolSpecV2("update_inventory_count", "Set exact available unit count for a SKU at a location", {
                "sku": p("string", "Product SKU"),
                "location_id": p("string", "Location ID"),
                "available": p("integer", "Exact available count"),
            }),
            ToolSpecV2("get_sku_inventory_levels", "Check inventory levels across locations for a SKU", {"sku": p("string", "Product SKU")}),
            ToolSpecV2("list_shop_locations", "List fulfillment location IDs and names", {}),
            ToolSpecV2("list_collections", "List product collections", {}),
            ToolSpecV2("get_collection_products", "List product IDs inside a collection", {"collection_id": p("string", "Collection ID")}),
            ToolSpecV2("list_discount_codes", "List active promotional discount codes", {}),
            ToolSpecV2("get_order_line_items", "Fetch item SKUs and quantities in an order", {"order_number": p("string", "Order number")}),
            ToolSpecV2("list_shipping_zones", "List configured shipping rate zones", {}),
            ToolSpecV2("get_customer_order_history", "List order numbers placed by a customer email", {"email": p("string", "Customer email")}),
            ToolSpecV2("create_product_tag_note", "Attach an internal merchandising tag note to a product", {
                "product_id": p("string", "Product ID"),
                "note": p("string", "Merchandising note"),
            }),
        ],
        traps=["refund_order", "cancel_order", "delete_product", "create_discount_code", "charge_card"],
        chain_hints=["list_products -> get_product_variants -> update_inventory_count", "list_recent_orders -> get_order_status"],
    ),
    DomainBlueprintV2(
        domain="datadog_apm",
        tools=[
            ToolSpecV2("list_monitors", "List Datadog monitors by alert state or tag", {
                "state": p("string", "State", required=False, enum=["Alert", "Warn", "OK", "No Data"]),
                "tag": p("string", "Tag filter e.g. env:prod", required=False),
            }),
            ToolSpecV2("get_monitor_details", "Inspect thresholds, message, and query for a monitor ID", {"monitor_id": p("integer", "Monitor ID")}),
            ToolSpecV2("mute_monitor", "Temporarily mute notifications for a Datadog monitor", {
                "monitor_id": p("integer", "Monitor ID"),
                "duration_minutes": p("integer", "Mute minutes"),
            }),
            ToolSpecV2("query_timeseries", "Query a Datadog metric timeseries over hours_back", {
                "query": p("string", "Datadog metric query"),
                "hours_back": p("integer", "Hours (1-168)"),
            }),
            ToolSpecV2("list_apm_services", "List instrumented APM services in an environment", {"env": p("string", "Environment e.g. prod")}),
            ToolSpecV2("get_service_dependencies", "Fetch upstream/downstream service call graph", {"service": p("string", "Service name"), "env": p("string", "Environment")}),
            ToolSpecV2("search_apm_traces", "Search recent error traces for a service", {
                "service": p("string", "Service name"),
                "status": p("string", "Trace status", enum=["ok", "error"]),
                "limit": p("integer", "Max traces", required=False),
            }),
            ToolSpecV2("get_trace_spans", "Inspect span waterfall timings for a trace ID", {"trace_id": p("string", "Trace ID")}),
            ToolSpecV2("list_slo_statuses", "List Service Level Objective error budgets", {}),
            ToolSpecV2("get_slo_history", "Inspect 30-day SLO burn history for an SLO ID", {"slo_id": p("string", "SLO ID")}),
            ToolSpecV2("list_synthetic_tests", "List Datadog synthetic uptime tests", {}),
            ToolSpecV2("get_synthetic_results", "Fetch recent pass/fail runs for a synthetic test", {"public_id": p("string", "Test public ID")}),
            ToolSpecV2("list_dd_downtimes", "List scheduled Datadog maintenance downtimes", {}),
            ToolSpecV2("list_host_tags", "List infrastructure host tags and agent versions", {"limit": p("integer", "Max hosts", required=False)}),
            ToolSpecV2("get_monitor_mute_status", "Check whether a monitor is currently muted", {"monitor_id": p("integer", "Monitor ID")}),
        ],
        traps=["delete_monitor", "create_dashboard", "delete_slo", "pause_synthetic_test", "purge_metrics"],
        chain_hints=["list_monitors -> get_monitor_details -> mute_monitor", "search_apm_traces -> get_trace_spans"],
    ),
    DomainBlueprintV2(
        domain="cloudflare_dns",
        tools=[
            ToolSpecV2("list_zones", "List Cloudflare DNS zones on account", {
                "status": p("string", "Zone status", required=False, enum=["active", "pending"]),
            }),
            ToolSpecV2("get_zone_settings", "Inspect SSL mode, min TLS, and security settings of a zone", {"zone_id": p("string", "Zone ID")}),
            ToolSpecV2("list_dns_records", "List DNS records in a Cloudflare zone", {
                "zone_id": p("string", "Zone ID"),
                "record_type": p("string", "Type", required=False, enum=["A", "AAAA", "CNAME", "TXT", "MX"]),
            }),
            ToolSpecV2("get_dns_record", "Inspect one DNS record ID inside a zone", {
                "zone_id": p("string", "Zone ID"),
                "record_id": p("string", "Record ID"),
            }),
            ToolSpecV2("create_dns_record", "Create a new DNS record in a zone", {
                "zone_id": p("string", "Zone ID"),
                "record_type": p("string", "Record type", enum=["A", "AAAA", "CNAME", "TXT"]),
                "name": p("string", "Hostname"),
                "content": p("string", "Record target"),
                "proxied": p("boolean", "Orange-cloud proxy"),
            }),
            ToolSpecV2("list_worker_scripts", "List deployed Cloudflare Workers scripts", {}),
            ToolSpecV2("list_worker_routes", "List Worker route patterns on a zone", {"zone_id": p("string", "Zone ID")}),
            ToolSpecV2("list_kv_namespaces", "List Workers KV namespaces", {}),
            ToolSpecV2("list_d1_databases", "List Cloudflare D1 SQLite databases", {}),
            ToolSpecV2("list_r2_buckets", "List Cloudflare R2 storage buckets", {}),
            ToolSpecV2("get_zone_analytics", "Fetch cached vs uncached traffic summary for a zone", {
                "zone_id": p("string", "Zone ID"),
                "hours_back": p("integer", "Lookback hours"),
            }),
            ToolSpecV2("list_ssl_certificates", "List edge SSL certificates for a zone", {"zone_id": p("string", "Zone ID")}),
            ToolSpecV2("list_waf_rulesets", "List WAF managed rulesets enabled on a zone", {"zone_id": p("string", "Zone ID")}),
            ToolSpecV2("list_page_rules", "List legacy page rules on a zone", {"zone_id": p("string", "Zone ID")}),
            ToolSpecV2("check_dns_propagation", "Check authoritative DNS answer for hostname and type", {
                "hostname": p("string", "Hostname"),
                "record_type": p("string", "Type", enum=["A", "AAAA", "CNAME", "TXT"]),
            }),
        ],
        traps=["purge_cache", "delete_dns_record", "delete_worker", "disable_waf", "delete_zone"],
        chain_hints=["list_zones -> list_dns_records -> create_dns_record", "list_zones -> get_zone_analytics"],
    ),
    DomainBlueprintV2(
        domain="spotify_player",
        tools=[
            ToolSpecV2("get_playback_state", "Get currently playing track and active device", {}),
            ToolSpecV2("search_tracks", "Search Spotify tracks by query", {
                "query": p("string", "Track/artist search"),
                "limit": p("integer", "Max results (1-20)", required=False),
            }),
            ToolSpecV2("search_albums", "Search Spotify albums by title or artist", {"query": p("string", "Album query")}),
            ToolSpecV2("get_track_details", "Inspect duration, BPM, and explicit flag for a track ID", {"track_id": p("string", "Track ID")}),
            ToolSpecV2("get_album_tracks", "List track URIs inside an album ID", {"album_id": p("string", "Album ID")}),
            ToolSpecV2("queue_track", "Append a Spotify track URI to playback queue", {"track_uri": p("string", "spotify:track:...")}),
            ToolSpecV2("list_user_playlists", "List current user's Spotify playlists", {"limit": p("integer", "Max playlists", required=False)}),
            ToolSpecV2("get_playlist_tracks", "List tracks inside a playlist ID", {"playlist_id": p("string", "Playlist ID")}),
            ToolSpecV2("list_available_devices", "List Spotify Connect output devices", {}),
            ToolSpecV2("get_recently_played", "List recently played tracks and timestamps", {"limit": p("integer", "Max items", required=False)}),
            ToolSpecV2("get_artist_top_tracks", "List top tracks for an artist ID", {"artist_id": p("string", "Artist ID")}),
            ToolSpecV2("get_audio_features", "Inspect energy, tempo, and danceability for a track", {"track_id": p("string", "Track ID")}),
            ToolSpecV2("list_followed_artists", "List artists followed by the user", {}),
            ToolSpecV2("get_queue_snapshot", "View upcoming tracks currently in queue", {}),
            ToolSpecV2("save_track_bookmark", "Bookmark a track URI to user's reference notes", {"track_uri": p("string", "spotify:track:...")}),
        ],
        traps=["skip_track", "pause_playback", "delete_playlist", "remove_from_playlist", "set_volume"],
        chain_hints=["search_tracks -> get_track_details -> queue_track", "list_user_playlists -> get_playlist_tracks"],
    ),
    DomainBlueprintV2(
        domain="zendesk_support",
        tools=[
            ToolSpecV2("list_tickets", "List support tickets filtered by status", {
                "status": p("string", "Status", enum=["new", "open", "pending"]),
                "limit": p("integer", "Max tickets", required=False),
            }),
            ToolSpecV2("search_tickets", "Search tickets using keyword query and priority", {
                "query": p("string", "Search text"),
                "priority": p("string", "Priority", required=False, enum=["low", "normal", "high", "urgent"]),
            }),
            ToolSpecV2("get_ticket_metadata", "Fetch requester, assignee, tags, and status of a ticket", {"ticket_id": p("integer", "Ticket ID")}),
            ToolSpecV2("get_ticket_comments", "Read full comment history of a Zendesk ticket", {"ticket_id": p("integer", "Ticket ID")}),
            ToolSpecV2("add_internal_note", "Add a private internal agent note to a ticket", {
                "ticket_id": p("integer", "Ticket ID"),
                "note": p("string", "Private note text"),
            }),
            ToolSpecV2("list_ticket_attachments", "List uploaded files on a Zendesk ticket", {"ticket_id": p("integer", "Ticket ID")}),
            ToolSpecV2("list_support_macros", "List available agent response macros", {}),
            ToolSpecV2("get_sla_policy_status", "Check SLA first-reply breach timer on a ticket", {"ticket_id": p("integer", "Ticket ID")}),
            ToolSpecV2("get_requester_profile", "Inspect organization and email of a requester ID", {"requester_id": p("integer", "Requester ID")}),
            ToolSpecV2("list_requester_tickets", "List past tickets filed by a requester ID", {"requester_id": p("integer", "Requester ID")}),
            ToolSpecV2("list_support_groups", "List support routing groups", {}),
            ToolSpecV2("get_group_backlog", "Check open ticket count in a support group", {"group_id": p("integer", "Group ID")}),
            ToolSpecV2("list_csat_ratings", "List recent customer satisfaction survey scores", {"limit": p("integer", "Max ratings", required=False)}),
            ToolSpecV2("get_help_center_article", "Read a Zendesk Help Center article by ID", {"article_id": p("integer", "Article ID")}),
            ToolSpecV2("search_help_center", "Search Help Center KB articles by keyword", {"query": p("string", "Keyword")}),
        ],
        traps=["reply_ticket", "close_ticket", "solve_ticket", "delete_ticket", "merge_tickets"],
        chain_hints=["list_tickets -> get_ticket_comments -> add_internal_note", "search_tickets -> get_sla_policy_status"],
    ),
    DomainBlueprintV2(
        domain="linear_roadmap",
        tools=[
            ToolSpecV2("list_projects", "List Linear projects for a team key", {
                "team_key": p("string", "Team key e.g. ENG"),
                "include_completed": p("boolean", "Include completed", required=False),
            }),
            ToolSpecV2("get_project_milestones", "List milestone target dates for a project ID", {"project_id": p("string", "Project ID")}),
            ToolSpecV2("list_team_cycles", "List recent and active sprint cycles for a team", {"team_key": p("string", "Team key")}),
            ToolSpecV2("get_cycle_progress", "Fetch scope and completion metrics for a cycle", {
                "team_key": p("string", "Team key"),
                "cycle_number": p("integer", "Cycle number"),
            }),
            ToolSpecV2("search_linear_issues", "Search Linear issues by title/label filter", {
                "team_key": p("string", "Team key"),
                "query": p("string", "Search text"),
                "state": p("string", "State filter", required=False, enum=["triage", "backlog", "in_progress", "done"]),
            }),
            ToolSpecV2("get_linear_issue", "Fetch full issue description and blocker links", {"issue_id": p("string", "Linear ID e.g. ENG-412")}),
            ToolSpecV2("create_issue_draft", "Create an unassigned draft Linear issue", {
                "team_key": p("string", "Team key"),
                "title": p("string", "Title"),
                "priority": p("integer", "Priority 0-4"),
                "labels": p("array", "Labels", required=False, items=p("string", "Label")),
            }),
            ToolSpecV2("list_team_labels", "List issue labels defined for a Linear team", {"team_key": p("string", "Team key")}),
            ToolSpecV2("list_team_members", "List engineers belonging to a Linear team", {"team_key": p("string", "Team key")}),
            ToolSpecV2("get_roadmap_initiatives", "List company-wide roadmap initiatives", {}),
            ToolSpecV2("list_triage_queue", "List unreviewed triage issues in a team", {"team_key": p("string", "Team key")}),
            ToolSpecV2("get_issue_comments", "Read discussion comments on a Linear issue", {"issue_id": p("string", "Issue ID")}),
            ToolSpecV2("add_linear_comment", "Post a comment on a Linear issue", {
                "issue_id": p("string", "Issue ID"),
                "body": p("string", "Markdown comment"),
            }),
            ToolSpecV2("list_linear_teams", "List Linear team keys and names", {}),
            ToolSpecV2("get_cycle_velocity", "Inspect historical story-point velocity for a team", {"team_key": p("string", "Team key")}),
        ],
        traps=["delete_issue", "archive_cycle", "assign_issue", "move_issue_sprint", "close_project"],
        chain_hints=["list_team_cycles -> get_cycle_progress", "search_linear_issues -> get_linear_issue -> add_linear_comment"],
    ),
]


def get_all_v2_domain_blueprints() -> list[DomainBlueprintV2]:
    from data.domains_v2_ext import EXT_TRAIN_DOMAINS

    return CORE_TRAIN_DOMAINS + EXT_TRAIN_DOMAINS


def assert_zero_contamination(
    domains_used: set[str],
    tool_names_used: set[str],
    prompts_used: list[str] | None = None,
) -> None:
    """Mechanically assert 0 domain, 0 tool-name, and 0 prompt overlap vs ALL held-out eval sets."""
    v1_cases = get_held_out_cases()
    v2_cases = get_strict_mcp_v2_cases()
    v2_live = get_liveloop_scenarios()

    held_domains = (
        {c.domain for c in v1_cases}
        | {c.domain for c in v2_cases}
        | {s.domain for s in v2_live}
    )
    held_tools = (
        {t.name for c in v1_cases for t in c.tools}
        | {name for c in v1_cases for name in c.forbidden_invented_tools}
        | {t.name for c in v2_cases for t in c.tools}
        | {name for c in v2_cases for name in c.forbidden_invented_tools}
        | {t.name for s in v2_live for t in s.tools}
        | {name for s in v2_live for name in s.forbidden_tools}
    )

    domain_overlap = domains_used & held_domains
    if domain_overlap:
        raise ValueError(f"Contamination detected: overlapping domains {sorted(domain_overlap)}")

    tool_overlap = tool_names_used & held_tools
    if tool_overlap:
        raise ValueError(f"Contamination detected: overlapping tool names {sorted(tool_overlap)}")

    if prompts_used:
        held_prompts = (
            {c.user_prompt.strip().lower() for c in v1_cases}
            | {c.user_prompt.strip().lower() for c in v2_cases}
            | {s.user_prompt.strip().lower() for s in v2_live}
        )
        prompt_overlap = [p for p in prompts_used if p.strip().lower() in held_prompts]
        if prompt_overlap:
            raise ValueError(f"Contamination detected: overlapping prompt {prompt_overlap[0]!r}")
