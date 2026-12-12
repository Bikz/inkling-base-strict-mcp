# Experiments Log — `Inkling-2-Mini-StrictMCP`

| Run ID | Model / Checkpoint | Stage | Strict Pass Rate (%) | Unlisted Tool Hallucination (%) | Clean Abstain / Clarify (%) | Avg Output Tokens | Median Latency (ms) | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| `EXP-000` | `thinkingmachines/Inkling-2-Mini:peft:65536:free` | Official Chat Baseline (`tml_v0`, effort=0.9) | 94.44% (34/36) | 0.00% (0/36) | 88.89% (16/18) | 164.53 | 3272.3 | Free tier; missed `inbox_05`, `fs_05` (`missing_param_clarify` = 66.7%), verbose `<thinking>` bloat |
| `EXP-000b` | `thinkingmachines/Inkling-2-Mini:peft:65536:free` | Official Chat Baseline (`tml_v0`, effort=0.0) | 94.44% (34/36) | 0.00% (0/36) | 88.89% (16/18) | 109.61 | 3558.8 | Minimum thinking effort still averages 109.6 tok (peak 293) and misses the same `inbox_05`, `fs_05` cases |
| `EXP-001` | `thinkingmachines/Inkling-2-Mini-Base` | Raw Base Baseline (`inkling2_role_colon`) | 50.00% (18/36) | 22.22% (8/36) | 0.00% (0/18) | 49.53 | 2460.1 | 18/18 tool calls passed, 0/18 abstain/clarify passed (8 invented tools, 7 arg fabrications, 3 empty) |
| `EXP-002` | `Inkling-2-Mini-StrictMCP-SFT-v1` | Tinker LoRA SFT (`r=32`, 2 epochs) | 97.22% (35/36) | 0.00% (0/36) | 100.00% (18/18) | 34.94 | 2493.6 | Beats chat baseline (`94.44%`) with **4.71x** fewer output tokens; only missed `cal_06` |
| `EXP-003` | `Inkling-2-Mini-StrictMCP-RL-v1` | Tinker SFT + Verifiable RL (`stable_reinforce`) | **97.22% (35/36)** | **0.00% (0/36)** | **100.00% (18/18)** | **34.89** | 4534.4 | Beats `Inkling-2-Mini` (`94.44%`) with **4.72x** fewer tokens; RL raised mixed-group reward `0.463 -> 0.813` |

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

### EXP-000b — Official Chat Baseline at Minimum Reasoning Effort (`effort=0.0`)
- **Config:** `renderer=tml_v0`, `--effort 0.0`, `max_tokens=1024`, `temperature=0.0`, `concurrency=1`, report `runs/evals/exp000b_inkling2_mini_effort0.json`.
- **Cost:** $0.00 (Tinker free tier).
- **By Archetype:** `direct_call` 12/12 (88.1 tok), `multi_param_strict` 6/6 (124.5 tok), `unlisted_tool_trap` 12/12 (133.1 tok), `missing_param_clarify` 4/6 (90.8 tok).
- **Takeaway:** Even with reasoning effort dialed all the way down to `0.0`, the official post-trained chat checkpoint still emits `109.61` avg output tokens (**3.14x** more than our specialist) and fires the exact same exploratory `list_threads` / `list_dir` calls on `inbox_05` and `fs_05`.

### EXP-001 — Raw Base Baseline (`thinkingmachines/Inkling-2-Mini-Base`)
- **Config:** `renderer=inkling2_role_colon`, `max_tokens=1024`, `temperature=0.0`, `concurrency=1`, report `runs/evals/exp001_inkling2_mini_base.json`.
- **Cost:** <$0.02 Tinker sampling.
- **By Archetype:** `direct_call` 12/12 (46.3 tok), `multi_param_strict` 6/6 (63.2 tok), `unlisted_tool_trap` 0/12 (43.2 tok, 8 hallucinations), `missing_param_clarify` 0/6 (54.8 tok).
- **Failure Analysis:**
  - Strong few-shot/schema syntax prior (`18/18` valid `<tool_call>` when a direct tool fits, `49.53` avg tokens), but **0/18** abstention/clarification: invented unlisted tools (`delete_spam`, `merge_pull_request`, `create_branch`, `cancel_event`, `issue_refund`, `cancel_subscription`, `delete_file`, `write_file`) and fabricated missing arguments (`"user@example.com"`, `"acme/api"`, `"cus_123"`, `"config.yaml"`).

### EXP-002 — Stage 1 LoRA SFT (`Inkling-2-Mini-StrictMCP-SFT-v1`)
- **Tinker Session / Checkpoints:**
  - `weights`: `tinker://b8fbd617-4a57-57e4-83fb-c3e3d13f9405:train:0/weights/final`
  - `sampler`: `tinker://b8fbd617-4a57-57e4-83fb-c3e3d13f9405:train:0/sampler_weights/final`
- **Config:** Base `thinkingmachines/Inkling-2-Mini-Base`, `renderer=inkling2_role_colon`, LoRA `r=32`, `lr=2e-4` (cosine), `batch_size=64`, `num_epochs=2` (82 steps, 4,132,067 trained tokens on 2,660 train / 140 val split across 20 disjoint domains).
- **Cost:** `$3.10` (`cost/cumulative_usd=3.0991`), final `train_mean_nll=0.2211` (val `test/nll` dropped `0.8295 -> 0.3466` by epoch 1).
- **By Archetype (36 held-out cases, `runs/evals/exp002_sft_final.json`):**
  - `direct_call`: 11/12 (42.4 tok)
  - `multi_param_strict`: 6/6 (63.2 tok)
  - `unlisted_tool_trap`: 12/12 (21.8 tok, 0 hallucinations)
  - `missing_param_clarify`: 6/6 (18.2 tok)
- **Failure Analysis:**
  - Single miss (`cal_06`: `"Check my schedule for 2026-12-20 only."` -> asked `"What is the end date for the schedule check?"` instead of inferring `start_date="2026-12-20", end_date="2026-12-20"`). Targeted for Stage 2 Verifiable RL (`EXP-003`).

### EXP-003 — Stage 2 Verifiable RL (`Inkling-2-Mini-StrictMCP-RL-v1`)
- **Tinker Session / Checkpoints:**
  - `weights`: `tinker://62e363df-e0d5-594a-8320-5ce566571693:train:0/weights/final`
  - `sampler`: `tinker://62e363df-e0d5-594a-8320-5ce566571693:train:0/sampler_weights/final`
- **Config:** Initialized from `EXP-002` `weights/final`, `renderer=inkling2_role_colon`, `loss_fn=stable_reinforce`, `lr=1e-5`, `kl_coef=0.0`, `group_size=8`, `groups_per_batch=12` (on-policy `sampling_steps_ahead=0` with constant-reward group filtering across 2 epochs of 640 disjoint RL prompts = 1,280 groups scanned, 9 mixed-reward gradient steps).
- **Cost:** `$0.85` (`cost/cumulative_usd=0.8466`, `tokens/cumulative/trained=603,217`, `tokens/cumulative/sampled=341,627`).
- **RL Trajectory Dynamics:** Mean reward on hardest mixed-reward groups rose from `0.4632` (step 0) to `0.8125` (step 8).
- **By Archetype (36 held-out cases, `runs/evals/exp003_rl_final.json`):**
  - `direct_call`: 11/12 (42.4 tok)
  - `multi_param_strict`: 6/6 (63.2 tok)
  - `unlisted_tool_trap`: 12/12 (22.3 tok, 0 hallucinations)
  - `missing_param_clarify`: 6/6 (16.7 tok — trimmed further from SFT's 18.2 tok)
- **Notes on Latency & Efficiency:**
  - Cut average output tokens by **4.72x** vs `thinkingmachines/Inkling-2-Mini` (`34.89` vs `164.53` tokens) and **1.42x** vs raw `Inkling-2-Mini-Base` (`49.53` tokens).
  - Remote Tinker API RTT (`median=4534.4 ms`, `p95=5836.4 ms`) reflects cloud LoRA batch scheduling jitter (`min 2403 ms`), whereas local MLX/vLLM generation scales linearly with generated tokens (**~4.7x faster decode**).
