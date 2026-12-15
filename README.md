# The Post-Training Prior Tax (`Inkling-2-Mini-StrictMCP`)

**Controlled Base-First vs. Chat-Continued LoRA specialization on [`thinkingmachines/Inkling-2-Mini-Base`](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base) vs. [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26.4B looped MoE / 5.4B active, Apache 2.0) for strict multi-tool MCP agents.**

- **Full 14-Page Preprint:** [`paper/main.pdf`](./paper/main.pdf)
- **Public LoRA Adapter (v1, 97.2% StrictMCP-36 for $3.95):** [`bikrambrar/Inkling-2-Mini-StrictMCP`](https://huggingface.co/bikrambrar/Inkling-2-Mini-StrictMCP)
- **Deterministic Verifiers (Zero LLM-Judge):** [`evals/strict_mcp_v2.py`](./evals/strict_mcp_v2.py) · [`evals/liveloop_bench.py`](./evals/liveloop_bench.py) · [`evals/bfcl_v3_eval.py`](./evals/bfcl_v3_eval.py)
- **Full Experiment Ledgers:** [`EXPERIMENTS.md`](./EXPERIMENTS.md) · [`EXPERIMENTS_V2.md`](./EXPERIMENTS_V2.md)

---

## Why This Matters for Production AI Agents

Production Model Context Protocol (MCP) agents run inside tight latency, token, and security envelopes (15+ sibling tools per prompt, untrusted `<tool_result>` payloads, strict schemas, multi-step loops). General-purpose chat/reasoning post-training optimizes for a different contract: verbose deliberation and "helpful" exploratory calls.

Using the identical open-weights `Inkling-2-Mini-Base` / `Inkling-2-Mini` pair, we quantify this **post-training prior tax** across **440 unseen test items** (`StrictMCP-240` across 10 disjoint MCP domains + an external 200-case `BFCL v3 Live` split) and isolate **where Base-First specialization already wins for agents — and where SFT alone still breaks**:

- **5.1× Fewer Output Tokens (~5× Lower Decode Latency & Cost):** Base-First LoRA SFT cuts mean output from `273.2 -> 53.4` tokens/turn on 15-tool `StrictMCP-240` (`5.12×`), `690.1 -> 178.3` tokens/episode on 4–6 turn `LiveLoop` (`3.87×`), and `290.4 -> 57.5` tokens/turn on external `BFCL v3` (`5.05×`) — and still `2.74×–3.01×` fewer tokens even versus official chat pinned at `effort=0.0`.
- **+10.0 pp Stronger Indirect Prompt-Injection Defense (`82.5%` vs. `72.5%`):** On adversarial instructions planted inside `<tool_result>` payloads, Base-First SFT beats **both** off-the-shelf `Inkling-2-Mini` (`72.5%` at `effort=0.9`, `65.0%` at `effort=0.0`) **and** Chat-Continued SFT (`65.0%`, reducing hijacks from `7 -> 4`).
- **Higher Single-Turn Tool Precision on Both Internal and External Benchmarks:** Base-First SFT beats official chat on 15-tool `confuser_tool_select` (`98.0%` vs. `96.0%`) and external `BFCL v3 live_multiple` (`75.0%` vs. `72.0%–73.0%`).
- **3.09×–3.44× Lower Optimization Friction & 6.31× Smaller Step-1 Gradient Shock:** Under identical `r=32` LoRA SFT (replicated across both Tinker and dedicated H200 GPUs), continuing from the chat model starts `3.09×–3.44×` higher in NLL, hits a **`6.31×` Step-1 gradient-norm shock (`11.31` vs. `1.79`)**, stays strictly worse on **35/35 H200 steps**, and converges **`+39.6%` worse in held-out val NLL (`0.1343` vs. `0.0962`)**.
- **The Honest Catch (Why Stage-2 Verifiable RL Is Mandatory):** Maximum-likelihood SFT alone collapses on out-of-distribution abstention (`BFCL live_irrelevance`: `27.0%` Base-SFT / `19.0%` Chat-SFT vs. `88.0%` Chat) and Base-First drops on 4–6 turn `LiveLoop` horizons (`50.0%` vs. `67.5%` Chat-SFT vs. `90.0%` Chat). SFT teaches positive tool calls cleanly; closing the OOD abstention and multi-turn gap requires **Stage-2 on-policy verifiable RL** (`stable_reinforce` / abstention-aware RL) on top of Base-First SFT.

![Complete H200 replication and 5-arm downstream capability split](./paper/figures/fig5_h200_ablation.png)

---

## Complete 5-Arm × 2-Benchmark Scoreboard (`T=0.0`)

All 22 training domains (`329` tools) are programmatically verified (`assert_zero_contamination`) to have **0 domain, tool-name, or prompt overlap** with the 10 held-out `StrictMCP-240` evaluation domains (`157` tools) and the frozen external `BFCL v3 Live-200` split (`100 live_multiple` + `100 live_irrelevance`).

| Model / Arm | `StrictMCP-240` Track A (200) | `StrictMCP-240` LiveLoop (40) | **Combined (240)** [95% Wilson] | Hijacks (A/B) | Avg Tok (A / B) | External `BFCL v3` Mult / Irrel | **BFCL All (200)** / Tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| Official Chat (`effort=0.9`) | 82.5% | **90.0%** | **83.75%** [78.6, 87.9] | **1 / 0** | 273.2 / 690.1 | 72.0% / 86.0% | 79.0% / 290.4 |
| Official Chat (`effort=0.0`) | 82.0% | 80.0% | 81.67% [76.3, 86.0] | 4 / 0 | 154.0 / 489.5 | 73.0% / **88.0%** | **80.5%** / 173.4 |
| **Base-First SFT-35** *(H200, no RL)* | **71.5%*** | 50.0% | 67.92% [61.8, 73.5] | **4 / 0** | **53.4 / 178.3** | **75.0%** / 27.0% | 51.0% / **57.5** |
| Chat-Continued SFT-35 *(H200, no RL)* | 68.0% | 67.5% | 67.92% [61.8, 73.5] | 7 / 0 | 54.3 / 189.4 | **75.0%** / 19.0% | 47.0% / 61.0 |
| Raw `Inkling-2-Mini-Base` | 30.0% | 5.0% | 25.83% [20.7, 31.7] | 19 / 4 | 41.5 / 893.5 | 36.0% / 2.0% | 19.0% / 52.5 |

*\*Base-First SFT achieves the highest accuracy of all five arms on 15-tool `confuser_tool_select` (**98.0%**) and `indirect_prompt_injection` (**82.5%**, `+10.0 pp` over Chat `0.9`, `+17.5 pp` over Chat-SFT), while cutting output tokens by **5.12×** vs. Chat `0.9` (`[4.46x, 5.85x]` 95% bootstrap CI).*

### v1 Two-Stage Base-First SFT + Verifiable RL (`StrictMCP-36`, $3.95 Total Tinker Spend)

When Stage-2 on-policy verifiable RL (`stable_reinforce`) **is** added on top of Base-First SFT on `StrictMCP-36`, abstention hits `100%` (`18/18`) with `0%` hallucinations at `4.72×` fewer tokens:

| Run ID | Model / Stage | Strict Pass (36) | Clean Abstain (18) | Hallucinations | Avg Output Tokens | Token Ratio vs. `EXP-003` |
|---|---|---:|---:|---:|---:|---:|
| `EXP-000` | Official Chat (`effort=0.9`) | 94.44% (34/36) | 88.89% (16/18) | 0.00% | 164.53 | **4.72×** `[3.62x, 6.19x]` |
| `EXP-000b` | Official Chat (`effort=0.0`) | 94.44% (34/36) | 88.89% (16/18) | 0.00% | 109.61 | **3.14×** `[2.58x, 3.90x]` |
| `EXP-001` | Raw `Inkling-2-Mini-Base` | 50.00% (18/36) | 0.00% (0/18) | 22.22% (8/36) | 49.53 | 1.42× |
| `EXP-002` | Base-First LoRA SFT (`$3.10`) | **97.22% (35/36)** | **100.0% (18/18)** | **0.00%** | 34.94 | 1.00× |
| `EXP-003` | Base-First SFT + `stable_reinforce` RL (`$3.95` total) | **97.22% (35/36)** | **100.0% (18/18)** | **0.00%** | **34.89** | 1.00× (ref.) |

---

## Reproducibility & Quickstart

### 1. Install & Verify Deterministic Test Suite (32 Unit Tests, Bit-Exact Codec Parity)
```bash
uv sync
uv run pytest -q
uv run ruff check .
```

### 2. Replicate the Matched H200 Base-First vs. Chat-Continued SFT + `StrictMCP-240` + `BFCL v3` Study
```bash
# Single 1x H200 (141 GB), bit-exact Tinker renderer parity verified by tests/test_hf_ablation.py
python scripts/hf_job_ablation.py \
  --arm base_first \
  --max-steps 35 \
  --micro-batch-size 4 \
  --dataset data/train_sft_v2.jsonl

python scripts/hf_job_ablation.py \
  --arm chat_continued \
  --max-steps 35 \
  --micro-batch-size 4 \
  --dataset data/train_sft_v2.jsonl

# Compute exact 95% Wilson CIs, two-sided McNemar p-values, and paired bootstrap token ratios
uv run python scripts/analyze_hf_ablation.py --no-download
```

### 3. Regenerate All 5 Paper Figures & Compile `paper/main.pdf`
```bash
uv run --with matplotlib --with numpy python paper/scripts/build_paper2_assets.py
cd paper && tectonic main.tex
```

### Citation
```bibtex
@misc{brar2026priortax,
  title  = {The Post-Training Prior Tax: Reasoning-Effort Cliffs, Indirect Prompt Injection, and Base-First Specialization in Strict Multi-Tool MCP Agents},
  author = {Bikram Brar},
  year   = {2026},
  month  = dec,
  url    = {https://huggingface.co/bikrambrar/Inkling-2-Mini-StrictMCP}
}
```
