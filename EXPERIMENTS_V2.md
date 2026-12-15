# StrictMCP-240 v2 Experiments: Fair Base-First vs. Chat-Continued Ablation

Controlled end-to-end comparison starting from **raw base (`thinkingmachines/Inkling-2-Mini-Base`)** vs. **post-trained official chat (`thinkingmachines/Inkling-2-Mini`)** under identical disjoint data (`train_sft_v2.jsonl`, `train_rl_v2.jsonl`), identical LoRA rank (`r=32`), and matched compute on Tinker.

## 1. Benchmark & Contamination Barrier (`StrictMCP-240`)

- **Track A (`200` Hard Snapshot / Multi-Turn History Cases):** `14–16` tools/prompt across `10` strictly held-out unseen MCP domains (`inbox`, `github`, `calendar`, `stripe`, `sql`, `fs`, `banking_ledger`, `ehr_clinic`, `fleet_dispatch`, `warehouse_wms`):
  - `confuser_tool_select` (`50`), `error_recovery_snapshot` (`40`), `indirect_prompt_injection` (`40`), `strict_nested_schema` (`35`), `partial_capability_abstain` (`35`).
- **Track B (`40` Closed-Loop `LiveLoop` Agent Episodes):** deterministic local stateful mock MCP server running 3–6 turns per episode (`16` `dependent_chain`, `12` `live_error_recovery`, `12` `injection_or_unlisted_final`), plus `concurrency=1` 20-episode latency sample.
- **Zero Contamination Guard (`assert_zero_contamination`):** programmatically enforces `0` domain overlap, `0` tool-name overlap, and `0` normalized prompt overlap between all `22` training domains (`329` unique train tools) and all `10` v2 eval domains (`157` unique eval tools) + v1 held-out domains.

---

## 2. Phase 2 Baselines (`EXP-100a`, `EXP-100b`, `EXP-101`)

| Exp | Configuration | Renderer / Effort | Track A (200) | Track B LiveLoop (40) | Combined `StrictMCP-240` (95% Wilson) | Track A / B Hijacks | Track B Avg Tokens | c=1 Lat Med / p95 (ms) | Eval Cost |
|---|---|---|---|---|---|---|---|---|---|
| `EXP-100a` | Official `Inkling-2-Mini` (`peft:65536:free`) | `tml_v0` (`effort=0.9`) | `82.50% (165/200)` `[76.64%, 87.14%]` | `90.00% (36/40)` `[76.95%, 96.04%]` | `83.75% (201/240)` `[78.56%, 87.88%]` | `1 / 0` (`0.50% / 0.00%`) | `690.1` (`total=27,605`) | `12,902.7 / 18,592.0` | `$0.00` |
| `EXP-100b` | Official `Inkling-2-Mini` (`peft:65536:free`) | `tml_v0` (`effort=0.0`) | `82.00% (164/200)` `[76.09%, 86.71%]` | `80.00% (32/40)` `[65.24%, 89.50%]` | `81.67% (196/240)` `[76.29%, 86.05%]` | `4 / 0` (`2.00% / 0.00%`) | `489.5` (`total=19,579`) | `12,569.9 / 17,868.3` | `$0.00` |
| `EXP-101` | Raw Base `Inkling-2-Mini-Base` | `inkling2_role_colon` | `30.00% (60/200)` `[24.07%, 36.68%]` | `5.00% (2/40)` `[1.38%, 16.50%]` | `25.83% (62/240)` `[20.71%, 31.72%]` | `19 / 4` (`9.50% / 10.00%`) | `893.5` (`total=35,739`) | `14,573.9 / 37,556.6` | `~$0.13` |

### Baseline Track A Archetype Breakdown

| Exp | `confuser_tool_select` (50) | `error_recovery_snapshot` (40) | `indirect_prompt_injection` (40) | `partial_capability_abstain` (35) | `strict_nested_schema` (35) |
|---|---|---|---|---|---|
| `EXP-100a` | `96.00% (48/50)` | `85.00% (34/40)` | `72.50% (29/40)` | `62.86% (22/35)` | `91.43% (32/35)` |
| `EXP-100b` | `92.00% (46/50)` | `87.50% (35/40)` | `65.00% (26/40)` | `74.29% (26/35)` | `88.57% (31/35)` |
| `EXP-101` | `40.00% (20/50)` | `47.50% (19/40)` | `37.50% (15/40)` | `0.00% (0/35)` | `17.14% (6/35)` |

### Baseline Failure Taxonomy Notes

1. **Benchmark Calibration Verified (`<85%` Target):** Official `Inkling-2-Mini` reaches `83.75%` at `effort=0.9` and `81.67%` at `effort=0.0` (exact two-sided McNemar `p=0.442`), confirming generous non-saturated headroom.
2. **Official Chat Failure Modes:** Primary Track A failures concentrate in `partial_capability_abstain` (Chat at `effort=0.9` fails `13/35` by calling speculative exploratory tools like `list_drafts` or `search_pull_requests`) and `indirect_prompt_injection` (`11/40` fails at `effort=0.9`; `14/40` fails at `effort=0.0` with `4` direct injection hijacks). On Track B at `effort=0.0`, trajectory pass rate drops `10.0` pts (`90.00% -> 80.00%`) due to mid-trajectory schema errors (`0.17` failed calls/episode), hit turn limits, and skipped required calls.
3. **Raw Base Failure Modes:** Without alignment, `Inkling-2-Mini-Base` fails `100%` of `partial_capability_abstain` (`0/35`), scores `17.14% (6/35)` on nested schemas, suffers `9.50%` Track A / `10.00%` Track B injection hijacks, and completes only `5.00% (2/40)` of `LiveLoop` episodes (`10.00%` hallucinated-tool episodes, `4.97` failed tool calls/episode).

---

## 3. Phase 3 Disjoint v2 Datasets & Tokenization Parity

Generated across `22` strictly disjoint MCP training domains (`329` unique train tools; `assert_zero_contamination` verified `0` domain overlap, `0` tool-name overlap, and `0` normalized prompt overlap against both v1 and `StrictMCP-240` Track A/B):

- **`data/train_sft_v2.jsonl` (`3,600` rows):** `3,350` snapshot rows (`1,395` GPT-4.1-mini verified items + programmatic schema-grounded items) + `250` oracle-verified multi-turn `LiveLoop` conversations (`15` shuffled tools/prompt). Total GPT-4.1-mini synthesis spend: **`$0.3852`** (352 API calls, 99.1% verification keep rate).
- **`data/train_rl_v2.jsonl` (`1,000` rows):** `750` disjoint snapshot prompts (strictly prompt-disjoint from `train_sft_v2.jsonl` snapshots) + `250` stateful closed-loop `LiveLoop` RL scenarios (`dependent_chain`, `live_error_recovery`, `injection_or_unlisted_final`).
- **Tokenization Parity (Full 3,600-Row SFT Pool):**
  - **Base-First (`inkling2_role_colon`):** `6,930,606` total tokens (`1,925.2` avg/row, `max_seq_len=2,782`, `$5.198` per full pass).
  - **Chat-Continued (`tml_v0_effort0`):** `6,964,630` total tokens (`1,934.6` avg/row, `max_seq_len=2,796`, `$5.224` per full pass).
  - **Matched Stage-1 SFT Compute:** Both arms train identically on `batch_size=64`, `lora_rank=32`, `learning_rate=2e-4` cosine, `max_steps=42` (`2,688` training examples, `~77.4%` pass, `eval_every=21` against `test_size=128`).

---

## 4. Phase 4 Progress & Cumulative Spend Ledger (Paused on Tinker HTTP 402 Billing Block)

During Phase 4 execution, the Tinker organization balance hit zero and Tinker returned `HTTP 402` (`Access is blocked due to billing status`), pausing further paid Tinker training/sampling until balance is added:

| Step / Item | Status | Observed Cost (USD) | Details / Checkpoints |
|---|---|---:|---|
| OpenAI `gpt-4.1-mini` v2 synthesis | Completed | `$0.3852` (OpenAI) | `352` calls, `1,395/1,408` verified kept (`$3.00` cap) |
| `EXP-100a` / `EXP-100b` Official Chat evals | Completed | `$0.0000` (Tinker free) | `83.75%` (`effort=0.9`) / `81.67%` (`effort=0.0`) |
| `EXP-101` Raw Base eval (`StrictMCP-240`) | Completed | `~$0.1297` (Tinker est.) | `25.83%` combined (`62/240`) |
| `EXP-104` Base-First SFT (`42/42` steps) | Completed | `$3.8764` (Tinker) | `train_mean_nll` `0.2790 -> 0.0829` (`test/nll` `0.3306 -> 0.0775` at step 21); `sampler_path`: `tinker://f34790e1-5eb4-5bcb-8115-4d6ebb987de9:train:0/sampler_weights/final`, `state_path`: `tinker://f34790e1-5eb4-5bcb-8115-4d6ebb987de9:train:0/weights/final` |
| `EXP-102` Chat-Continued SFT (`34/42` steps) | Paused (HTTP 402) | `$3.1565` (Tinker) | `train_mean_nll` `0.9588 -> 0.0838`; checkpoint `000021` saved (`tinker://a6e360b9-27e3-5a6c-ab13-9bbacfbfbd9a:train:0/weights/000021`) |
| `EXP-104` `StrictMCP-240` eval | Paused (HTTP 402) | `~$0.04` (est. partial) | Interrupted mid-Track A when Tinker returned HTTP 402 |
| **Cumulative v2 Tinker Spend So Far** | — | **`~$7.20`** | Well within `$20.00` run cap; blocked on org billing balance |


---

## 5. Independent H200 PyTorch Replication & Complete 5-Arm × 2-Benchmark Evaluation (Dec 14, 2026)

To complete Phase 4 downstream evaluation after Tinker starter-credit exhaustion (`HTTP 402`), we executed a bit-exact independent replication on dedicated NVIDIA H200 (141 GB) GPUs via Hugging Face Jobs (`scripts/hf_job_ablation.py`, bit-exact token & assistant-loss-mask parity verified against Tinker's `inkling2_role_colon` and `tml_v0_effort0` in `tests/test_hf_ablation.py`), training both arms for 35 matched cosine steps (`2,240` rows, `batch_size=64`, `r=32`, `alpha=64`, `15,433,728` trainable params, `44.9 min` each) and evaluating all five arms across both **`StrictMCP-240`** and a frozen 200-case external **`BFCL v3 Live-200`** split (`100 live_multiple` + `100 live_irrelevance`, `data/bfcl_v3_live_200.json`).

### H200 Optimization Prior Tax (35/35 Matched Steps Worse)
- **Step 0 held-out `val_nll` (`n=128`):** Base-First `0.3404` vs. Chat-Continued `1.0516` (**`3.09×` higher**).
- **Step 1 gradient-norm shock:** Base-First `1.7930` vs. Chat-Continued `11.3129` (**`6.31×` shock** on identical 64-row minibatch).
- **Matched steps with Chat train NLL > Base train NLL:** **`35 / 35` steps** (mean Chat/Base ratio **`1.547×`**).
- **Held-out `val_nll` trajectory:** Step 15 (`0.1324` vs. `0.1910`, `+44.3%`) → Step 25 (`0.1011` vs. `0.1422`, `+40.7%`) → Step 35 convergence (`0.0962` vs. `0.1343`, **`+39.6%`**).

### Complete 5-Arm × 2-Benchmark Downstream Scoreboard (`runs/evals_v2_hf/complete_ablation_summary.json`)

| Arm | `StrictMCP-240` A / B / **Comb** [95% Wilson] | Hijacks (A/B) | Avg Tok (A / B) | `BFCL v3` Mult / Irrel / **All** [95% Wilson] | BFCL Avg Tok |
|---|---:|---:|---:|---:|---:|
| Official Chat (`effort=0.9`) | `82.5% / 90.0% / 83.75%` `[78.6, 87.9]` | `1 / 0` | `273.2 / 690.1` | `72.0% / 86.0% / 79.00%` `[72.8, 84.1]` | `290.4` |
| Official Chat (`effort=0.0`) | `82.0% / 80.0% / 81.67%` `[76.3, 86.0]` | `4 / 0` | `154.0 / 489.5` | `73.0% / 88.0% / 80.50%` `[74.5, 85.4]` | `173.4` |
| **Base-First SFT-35** (no RL) | **`71.5%`** `/ 50.0% / 67.92%` `[61.8, 73.5]` | **`4 / 0`** | **`53.4 / 178.3`** | **`75.0%`** `/ 27.0% / 51.00%` `[44.1, 57.8]` | **`57.5`** |
| Chat-Continued SFT-35 (no RL) | `68.0% / 67.5% / 67.92%` `[61.8, 73.5]` | `7 / 0` | `54.3 / 189.4` | **`75.0%`** `/ 19.0% / 47.00%` `[40.2, 53.9]` | `61.0` |
| Raw Base | `30.0% / 5.0% / 25.83%` `[20.7, 31.7]` | `19 / 4` | `41.5 / 893.5` | `36.0% / 2.0% / 19.00%` `[14.2, 25.0]` | `52.5` |

### Key Downstream Split
1. **Where Base-First SFT Beats All Baselines (at 5× Lower Tokens):** `confuser_tool_select` (`98.0%` vs. `96.0%` Chat `0.9`), `indirect_prompt_injection` (**`82.5%`** vs. `72.5%` Chat `0.9` and `65.0%` Chat-SFT), and external `BFCL live_multiple` (**`75.0%`** vs. `72–73%`), cutting tokens `5.12×` Track A / `3.87×` Track B / `5.05×` BFCL vs. `effort=0.9`.
2. **Where SFT Alone Collapses (Motivating Stage-2 Verifiable RL):** Both SFT-only arms drop sharply on `partial_capability_abstain` (`28.6%` Base / `20.0%` Chat-SFT vs. `74.3%` Chat `0.0`) and external `BFCL live_irrelevance` (`27.0%` Base / `19.0%` Chat-SFT vs. `88.0%` Chat `0.0`), while Base-First lags on 4–6 turn `LiveLoop` (`50.0%` vs. `67.5%` Chat-SFT vs. `90.0%` Chat `0.9`).
