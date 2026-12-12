# AGENTS.md — Inkling-2-Mini-Base → StrictMCP

## Mission
Post-train Thinking Machines Lab's newly released open-weights base model (`thinkingmachines/Inkling-2-Mini-Base`, Apache 2.0, 26.4B looped MoE / 5.4B active, released Dec 11, 2026) via **Tinker serverless LoRA SFT + verifiable RL (GRPO/GSPO)** into **`Inkling-2-Mini-StrictMCP`**: a blazing-fast, concise, zero-hallucination MCP tool-calling specialist that demonstrably beats official post-trained `thinkingmachines/Inkling-2-Mini` on strict tool adherence and token efficiency.

## Non-Negotiable Rules
1. **Secrets via Keychain ONLY:** Always run commands that need keys through `~/.local/bin/secret run TINKER_API_KEY OPENAI_API_KEY HF_TOKEN -- uv run ...`. NEVER print, log, or commit any secret value.
2. **Mac Mini 24 GB RAM Constraint:** This Mac Mini has 24 GB RAM — **do NOT attempt to load the 19.56 GB weights locally into RAM on this machine.** Run ALL sampling, SFT training, and RL rollouts serverlessly on **Tinker** (`TINKER_API_KEY`).
3. **Spend Guardrail:** Check whether `thinkingmachines/Inkling-2-Mini-Base:peft:65536:free` (or equivalent free tier) is live via `scripts/preflight_tinker.py` first. Keep total combined paid Tinker + OpenAI synthetic-data spend **strictly under $25**; pause and report if any run would exceed $25.
4. **Scientific Integrity (Zero Eval Contamination):**
   - `evals/strict_mcp_bench.py` is the **held-out test set** (60 cases across 6 MCP server domains). NEVER include held-out test prompts or exact fixtures in training data!
   - Measure **both** `thinkingmachines/Inkling-2-Mini` (official chat baseline) AND `thinkingmachines/Inkling-2-Mini-Base` (raw baseline) on the exact same held-out benchmark *before* training, and record every number in `EXPERIMENTS.md`.
5. **Safe Publishing:** When uploading trained LoRA weights & model card to Hugging Face (`bikrambrar/Inkling-2-Mini-StrictMCP`), upload with `private=True` first so the founder can review the benchmark numbers and flip it public in 1 click.
6. **Git Hygiene:** Use personal identity (`Bikz` / `Bikrambrar25@gmail.com`). Keep modules focused (<500 lines), run `uv run pytest` and `uv run ruff check .` before committing.

## Canonical Files
- `SPEC.md` — Full experimental design, data recipe, reward function, and launch deliverables.
- `EXPERIMENTS.md` — Live lab notebook comparing every checkpoint on the held-out StrictMCP benchmark.
- `evals/strict_mcp_bench.py` — Deterministic 60-case MCP benchmark + strict JSON/schema/hallucination verifier.
- `scripts/preflight_tinker.py` — Live Tinker connectivity, available model slugs, and smoke test.
