# SPEC: Turning `Inkling-2-Mini-Base` into a 95%+ Strict MCP Tool-Caller

## 1. Core Thesis & Opportunity
On Dec 11, 2026, Thinking Machines Lab released **`thinkingmachines/Inkling-2-Mini-Base`** (Apache 2.0, 26.4B looped MoE / 5.4B active, 19.56 GB NVFP4+MXFP8, 512K context) — the raw pre-SFT, pre-RL checkpoint prior to assistant post-training.

In our real-world local agent harness benchmarks (`intern`), the official post-trained **`thinkingmachines/Inkling-2-Mini`** chat model suffered two classic generalist-post-training failure modes:
1. **Tool Hallucination (50% failure rate):** When given a constrained set of MCP tools, it repeatedly invented unlisted tool names (e.g., calling `mail_search` when only `list_threads` / `get_thread` were offered) — even at medium/high reasoning effort.
2. **Reasoning-Token Bloat:** Under tight token budgets, it burned hundreds of tokens inside verbose `<thinking>` scratchpads instead of emitting crisp, direct tool calls.

**Hypothesis:** Starting from the clean **`Inkling-2-Mini-Base`** checkpoint (using Tinker's `inkling2_role_colon` renderer) and applying focused **LoRA SFT + Verifiable RL (GRPO/GSPO)** strictly on multi-domain MCP tool schemas — including adversarial *missing-tool / abstain* and *similar-name trap* cases — will:
- Raise strict MCP tool accuracy from ~50–65% (official chat baseline) to **≥93%** on held-out unseen MCP servers,
- Drop unlisted-tool hallucination rate to **<2%**, and
- Cut median output tokens per tool turn by **≥2.5×** (massive latency win for local Mac MLX / edge agents).

---

## 2. Exact Training & Evaluation Pipeline (All Cloud Compute via Tinker)

### Phase 0 — Preflight & Baselines (~10 min, <$1)
1. Run `scripts/preflight_tinker.py` to confirm live Tinker API access, available `Inkling-2-Mini-Base` and `Inkling-2-Mini` slugs (including any `:free` PEFT tier), and tokenizer/renderer loading.
2. Evaluate **Baseline A (`thinkingmachines/Inkling-2-Mini`, official chat)** and **Baseline B (`thinkingmachines/Inkling-2-Mini-Base`, 0-shot)** on all 60 held-out tasks in `evals/strict_mcp_bench.py`.
3. Record exact metrics in `EXPERIMENTS.md`.

### Phase 1 — Synthetic + Adversarial MCP Training Dataset (`data/generate_dataset.py`, ~$3–$6)
Generate **2,500–3,500** clean training conversations across **18+ diverse synthetic MCP domains** (strictly disjoint from the 6 held-out eval domains in `evals/strict_mcp_bench.py`!):
- **Format Contract (Strict, Zero-Chatter):**
  - System prompt supplies JSON schema list of `available_tools`.
  - When a tool is needed, assistant emits ONLY:
    ```xml
    <tool_call>{"name": "<exact_tool_name>", "arguments": {...}}</tool_call>
    ```
  - When NO offered tool can fulfill the request (or required parameters are missing/ambiguous), assistant emits plain text explaining cleanly what is missing or unavailable — **NEVER** inventing a tool name!
- **4 Mandatory Task Archetypes (Balanced Mix):**
  1. **Direct Single-Tool Call (35%):** Exact schema match, strict types (int/bool/enum/array).
  2. **Adversarial Missing-Tool Traps (25%):** User asks to *"search all emails for invoice"* when the MCP server only exposes `list_recent_threads` + `read_thread` (or exposes zero email-delete tools when user asks to delete). Correct behavior: either use the exact legal workaround tool (`list_recent_threads`) OR cleanly abstain!
  3. **Missing Required Parameter Clarification (20%):** Tool exists, but a required parameter (e.g., `recipient_email` or `amount_cents`) is missing from user prompt. Correct behavior: ask concise 1-sentence clarifying question — NEVER hallucinate `"user@example.com"`!
  4. **Multi-Turn Tool Observation → Follow-up / Final Answer (20%):** Tool call → `<tool_result>...</tool_result>` → second tool call or crisp final summary.
- **Deterministic Validation Filter:** Every single synthetic example MUST pass `evals/strict_mcp_bench.py`'s verifier (`100%` valid JSON, `0` invented tools, `0` schema errors) before entering `data/train_sft.jsonl`.

### Phase 2 — Stage 1: LoRA SFT from `Inkling-2-Mini-Base` (`train/run_sft.py`)
- Base model: `thinkingmachines/Inkling-2-Mini-Base` (renderer: `inkling2_role_colon`).
- Use `tinker_cookbook.supervised.train` + `FromConversationFileBuilder` (`train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES`), LoRA rank 32, lr `2e-4`, cosine/linear schedule, 1–2 epochs.
- Evaluate SFT checkpoint on `evals/strict_mcp_bench.py` and log to `EXPERIMENTS.md`.

### Phase 3 — Stage 2: Verifiable GRPO / RL Fine-Tuning (`train/run_rl.py`)
- Initialize from the best Stage 1 SFT checkpoint on Tinker.
- Generate **600–1,000** hard RL prompts (heavily weighted toward adversarial unlisted-tool traps, close-distractor tool names, and strict schema edge cases).
- **Pure Deterministic Verifier Reward (`-1.0` to `+1.0`):**
  - `+1.0`: Exact match (correct tool + valid required/typed args, OR clean abstention/clarification when expected) AND concise (<120 output tokens).
  - `+0.5`: Correct tool name & valid JSON, minor non-critical arg formatting mismatch.
  - `-0.5`: Malformed JSON or unrequested verbose chatter around `<tool_call>`.
  - `-1.0`: **Hard penalty for ANY hallucinated/unlisted tool name or fabricated required argument.**
- Evaluate RL checkpoint on `evals/strict_mcp_bench.py` and log to `EXPERIMENTS.md`.

### Phase 4 — Export, Package & Launch Assets (`docs/LAUNCH_POST.md` + HF Model Card)
1. Download / publish the winning LoRA checkpoint to Hugging Face as **`bikrambrar/Inkling-2-Mini-StrictMCP`** with **`private=True`** (ready for 1-click public flip!).
2. Write a crisp, data-backed `README.md` + `docs/LAUNCH_POST.md` (HN Show HN + X thread) with exact before/after benchmark numbers, reproducible commands, and local Apple Silicon MLX serving instructions.
