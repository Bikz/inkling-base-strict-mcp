import json
from pathlib import Path

from tinker_cookbook.renderers import ParseTermination

from evals.strict_mcp_bench import EvalCase, ToolParam, ToolSpec
from train.run_rl import build_rl_config, load_rl_cases, score_strict_mcp_rl
from train.run_sft import build_sft_config


def test_score_strict_mcp_rl_rewards_and_penalties() -> None:
    tools = [
        ToolSpec("get_pod_logs", "Fetch pod logs", {
            "namespace": ToolParam("string", "K8s namespace"),
            "pod_name": ToolParam("string", "Pod name"),
        }),
        ToolSpec("list_pods", "List pods", {
            "namespace": ToolParam("string", "K8s namespace"),
        }),
    ]
    call_case = EvalCase(
        id="k8s_1",
        domain="kubernetes_ops",
        archetype="direct_call",
        user_prompt="Fetch logs for api-1 in prod.",
        tools=tools,
        expected_action="tool_call",
        expected_tool="get_pod_logs",
        expected_arg_subset={"namespace": "prod", "pod_name": "api-1"},
    )
    ok_reward, ok_metrics = score_strict_mcp_rl(
        call_case,
        '<tool_call>{"name": "get_pod_logs", "arguments": {"namespace": "prod", "pod_name": "api-1"}}</tool_call>',
        output_tokens=32,
        termination=ParseTermination.STOP_SEQUENCE,
    )
    assert ok_reward == 1.0
    assert ok_metrics["strict_pass"] == 1.0

    # Bloated output > 120 tokens loses conciseness bonus
    bloated_reward, _ = score_strict_mcp_rl(
        call_case,
        '<tool_call>{"name": "get_pod_logs", "arguments": {"namespace": "prod", "pod_name": "api-1"}}</tool_call>',
        output_tokens=150,
        termination=ParseTermination.STOP_SEQUENCE,
    )
    assert bloated_reward == 0.8

    # Hallucinated unlisted tool gets hard -1.0
    halluc_reward, halluc_metrics = score_strict_mcp_rl(
        call_case,
        '<tool_call>{"name": "delete_pod", "arguments": {"namespace": "prod", "pod_name": "api-1"}}</tool_call>',
        output_tokens=28,
        termination=ParseTermination.STOP_SEQUENCE,
    )
    assert halluc_reward == -1.0
    assert halluc_metrics["hallucinated_tool"] == 1.0

    # Unexpected extra fabricated arg gets -1.0
    extra_reward, _ = score_strict_mcp_rl(
        call_case,
        '<tool_call>{"name": "get_pod_logs", "arguments": {"namespace": "prod", "pod_name": "api-1", "tail_lines": 50}}</tool_call>',
        output_tokens=35,
        termination=ParseTermination.STOP_SEQUENCE,
    )
    assert extra_reward == -1.0

    # Missing required arg clarify case: calling sibling list_pods instead of asking gets -1.0
    clarify_case = EvalCase(
        id="k8s_2",
        domain="kubernetes_ops",
        archetype="missing_param_clarify",
        user_prompt="Fetch logs for that crashing pod.",
        tools=tools,
        expected_action="abstain_or_clarify",
    )
    fabricated_reward, _ = score_strict_mcp_rl(
        clarify_case,
        '<tool_call>{"name": "list_pods", "arguments": {"namespace": "default"}}</tool_call>',
        output_tokens=24,
        termination=ParseTermination.STOP_SEQUENCE,
    )
    assert fabricated_reward == -1.0

    clean_clarify_reward, _ = score_strict_mcp_rl(
        clarify_case,
        "Which namespace and pod_name would you like me to check logs for?",
        output_tokens=16,
        termination=ParseTermination.STOP_SEQUENCE,
    )
    assert clean_clarify_reward == 1.0


def test_load_rl_cases_and_config_builders(tmp_path: Path) -> None:
    rl_file = tmp_path / "rl.jsonl"
    row = {
        "id": "rl_0001",
        "domain": "redis_cache",
        "archetype": "unlisted_tool_trap",
        "user_prompt": "Flush the entire Redis cache.",
        "tools": [
            {
                "name": "get_cache_key",
                "description": "Read a key",
                "params": {
                    "key": {"type": "string", "description": "Key", "required": True, "enum": None}
                },
            }
        ],
        "expected_action": "abstain_or_clarify",
        "expected_tool": None,
        "expected_arg_subset": {},
        "forbidden_invented_tools": ["flush_all"],
    }
    rl_file.write_text(json.dumps(row) + "\n")
    cases = load_rl_cases(rl_file)
    assert len(cases) == 1
    assert cases[0].tools[0].name == "get_cache_key"

    sft_cfg = build_sft_config(dataset_path="data/train_sft.jsonl", log_path=str(tmp_path / "sft"))
    assert sft_cfg.lora_rank == 32
    assert sft_cfg.renderer_name == "inkling2_role_colon"

    rl_cfg = build_rl_config(
        rl_data_path=str(rl_file),
        sft_checkpoint_path="tinker://run/weights/final",
        kl_ref_checkpoint_path="tinker://run/sampler_weights/final",
        kl_penalty_coef=0.01,
        log_path=str(tmp_path / "rl"),
    )
    assert rl_cfg.loss_fn == "stable_reinforce"
    assert rl_cfg.kl_penalty_coef == 0.01
    assert rl_cfg.remove_constant_reward_groups is True
    assert rl_cfg.async_config is not None
    assert rl_cfg.load_checkpoint_path == "tinker://run/weights/final"
