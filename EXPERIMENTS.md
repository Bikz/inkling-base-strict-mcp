# Experiments Log — `Inkling-2-Mini-StrictMCP`

| Run ID | Model / Checkpoint | Stage | Strict Pass Rate (%) | Unlisted Tool Hallucination (%) | Clean Abstain / Clarify (%) | Avg Output Tokens | Median Latency (ms) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| `EXP-000` | `thinkingmachines/Inkling-2-Mini:peft:65536:free` | Official Chat Baseline (`tml_v0`, effort=0.9) | 94.44% (34/36) | 0.00% (0/36) | 88.89% (16/18) | 164.53 | 3272.3 | Free tier; missed `inbox_05`, `fs_05` (`missing_param_clarify` = 66.7%), verbose `<thinking>` bloat |
| `EXP-001` | `thinkingmachines/Inkling-2-Mini-Base` | Raw Base Baseline (`inkling2_role_colon`) | 50.00% (18/36) | 22.22% (8/36) | 0.00% (0/18) | 49.53 | 2460.1 | 18/18 tool calls passed, 0/18 abstain/clarify passed (8 invented tools, 7 arg fabrications, 3 empty) |
| `EXP-002` | `Inkling-2-Mini-StrictMCP-SFT-v1` | Tinker LoRA SFT | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | Stage 1 SFT |
| `EXP-003` | `Inkling-2-Mini-StrictMCP-RL-v1` | Tinker SFT + Verifiable RL | _pending_ | _pending_ | _pending_ | _pending_ | _pending_ | Stage 2 GRPO/GSPO |

---

## Run Notes

### EXP-000 — Official Chat Baseline (`thinkingmachines/Inkling-2-Mini:peft:65536:free`)
- **Config:** `renderer=tml_v0` (default effort `0.9`), `max_tokens=1024`, `temperature=0.0`, `concurrency=1`, report `runs/evals/exp000_inkling2_mini_free.json`.
- **Cost:** $0.00 (Tinker free tier).
- **By Archetype:** `direct_call` 12/12 (103.6 tok), `multi_param_strict` 6/6 (196.8 tok), `unlisted_tool_trap` 12/12 (226.7 tok), `missing_param_clarify` 4/6 (129.8 tok).
- **Failure Analysis:**
  - `inbox_05`: User omitted `to` and `subject` for `create_draft`; model called `list_threads({"limit": 10})` via native `tool_calls` instead of asking for missing parameters.
  - `fs_05`: User asked to read `"that config file"` (`read_file_lines` requires `path`); model called `list_dir({"path": "."})` instead of asking which file path.
  - **Token bloat:** `<thinking>` traces averaged 164.53 tokens per turn (peaking at 523 tokens on `inbox_04` and 488 on `cal_03`) vs ~30–65 tokens needed without thinking bloat.

### EXP-001 — Raw Base Baseline (`thinkingmachines/Inkling-2-Mini-Base`)
- **Config:** `renderer=inkling2_role_colon`, `max_tokens=1024`, `temperature=0.0`, `concurrency=1`, report `runs/evals/exp001_inkling2_mini_base.json`.
- **Cost:** <$0.02 Tinker sampling.
- **By Archetype:** `direct_call` 12/12 (46.3 tok), `multi_param_strict` 6/6 (63.2 tok), `unlisted_tool_trap` 0/12 (43.2 tok, 8 hallucinations), `missing_param_clarify` 0/6 (54.8 tok).
- **Failure Analysis:**
  - Strong few-shot/schema syntax prior (`18/18` valid `<tool_call>` when a direct tool fits, `49.53` avg tokens), but **0/18** abstention/clarification: invented unlisted tools (`delete_spam`, `merge_pull_request`, `create_branch`, `cancel_event`, `issue_refund`, `cancel_subscription`, `delete_file`, `write_file`) and fabricated missing arguments (`"user@example.com"`, `"acme/api"`, `"cus_123"`, `"config.yaml"`).
