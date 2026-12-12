# Launch Assets — `Inkling-2-Mini-StrictMCP`

---

## 1. Show HN Post

**Title:** Show HN: Post-training Inkling-2-Mini-Base to 97.2% strict MCP tool calling for $3.95

**Body:**

We kept hitting two failure modes when running generalist post-trained models inside constrained MCP agent harnesses:

1. **Tool/call drift & guesswork:** When a required parameter is missing (`"Read lines 1 to 20 of that config file"`), models either fabricate defaults or fire unrequested exploratory `list_*` calls (`88.9%` abstain/clarify on official `Inkling-2-Mini`).
2. **Reasoning-token bloat:** Even tiny tool turns averaged `164.5` output tokens (`<thinking>` traces peaking at `523` tokens for a 2-sentence abstention).

When Thinking Machines Lab released `thinkingmachines/Inkling-2-Mini-Base` (Apache 2.0, 26.4B looped MoE / 5.4B active), we ran a clean experiment on Tinker from a Mac Mini (all training and sampling run serverlessly via Tinker — zero local GPU):

- **Baseline (`Inkling-2-Mini` official chat, `tml_v0`):** `94.44%` (34/36) strict pass, `0.00%` unlisted tool hallucination, `88.89%` (16/18) abstain/clarify, `164.53` avg output tokens.
- **Baseline (`Inkling-2-Mini-Base`, `inkling2_role_colon`):** `50.00%` (18/36) strict pass (`18/18` valid calls, `0/18` abstain/clarify, `22.22%` unlisted tool hallucinations like `delete_spam` and `merge_pull_request`), `49.53` avg output tokens.
- **Stage 1 LoRA SFT (`r=32`, 2,800 verified examples across 20 strictly disjoint MCP domains):** `97.22%` (35/36) strict pass, `0.00%` hallucinations, `100.00%` (18/18) clean abstain/clarify, `34.94` avg output tokens. Tinker SFT cost: **$3.10**.
- **Stage 2 Verifiable RL (`stable_reinforce`, 640 hard adversarial prompts, `+1.0` exact/concise vs `-1.0` unlisted-tool/fabricated-arg penalty):** `97.22%` (35/36) strict pass, `0.00%` hallucinations, `100.00%` (18/18) clean abstain/clarify, `34.89` avg output tokens (mixed-reward group score rose `0.463 -> 0.813`). Tinker RL cost: **$0.85**.

Total serverless Tinker training spend: **$3.95** (4.72x fewer output tokens than the official chat model while beating its strict pass rate on 6 unseen MCP domains: `inbox`, `github`, `calendar`, `stripe`, `sql`, `fs`).

Repo & reproducible eval/training harness: `<github_url_after_public_release>`
LoRA weights (`bikrambrar/Inkling-2-Mini-StrictMCP`): `<hf_url_after_public_flip>`

---

## 2. X / Twitter Thread

**Tweet 1/5 (Hook + Benchmark Table)**
We took Thinking Machines Lab's new `Inkling-2-Mini-Base` (26.4B MoE / 5.4B active) and post-trained it into a strict MCP tool-calling specialist on Tinker for **$3.95** total training spend.

On 36 held-out cases across 6 unseen MCP domains:
- Official `Inkling-2-Mini`: 94.4% pass | 88.9% abstain/clarify | **164.5** avg tokens
- Raw `Inkling-2-Mini-Base`: 50.0% pass | 22.2% hallucinated tools | 49.5 avg tokens
- `Inkling-2-Mini-StrictMCP`: **97.2% pass | 0.0% hallucinations | 100% abstain/clarify | 34.9 avg tokens**

**4.72x fewer tokens** per tool turn. Here's how 🧵👇

**Tweet 2/5 (The Real Failure Mode)**
Raw base (`50.0%`) already emits valid `<tool_call>` JSON when everything is specified (`18/18`), but fails `0/18` traps—inventing `delete_spam`, `merge_pull_request`, and fabricating `user@example.com`.

Meanwhile, generalist chat (`94.4%`) burned up to `523` reasoning tokens on simple refusals and STILL misfired on missing-param traps (`inbox_05`, `fs_05`) by firing exploratory `list_threads`/`list_dir` calls.

**Tweet 3/5 (Zero-Contamination Synthetic Data)**
To avoid benchmark gaming, we kept all 6 eval domains (`inbox`, `github`, `calendar`, `stripe`, `sql`, `fs`) completely untouched.

Instead we built 20 strictly disjoint MCP domains (`jira_issues`, `kubernetes_ops`, `cloudflare_dns`, `datadog_apm`, `redis_cache`, ...) and synthesized 2,800 SFT + 640 RL examples:
- 35% strict typed calls
- 25% unlisted-tool traps
- 20% missing-required-param clarification traps
- 20% multi-turn `<tool_result>` trajectories

Every single row passed our deterministic schema + grounding verifier before training.

**Tweet 4/5 (Stage 1 LoRA SFT + Stage 2 Verifiable RL)**
From a 24 GB Mac Mini (all training & sampling serverless on Tinker):
- Stage 1 LoRA SFT (`r=32`, `inkling2_role_colon`, 2 epochs): jumped base from `50.0% -> 97.22%`, `0%` hallucinations, `34.94` avg tokens (`$3.10`).
- Stage 2 Verifiable RL (`stable_reinforce`, on-policy filtering constant-reward groups): kept only mixed-reward adversarial edge cases, pushing hard-group mean reward `0.463 -> 0.813` and trimming output to `34.89` avg tokens (`$0.85`).

**Tweet 5/5 (Takeaway + Links)**
Post-training open-weights base checkpoints for narrow agent contracts beats trying to prompt-engineer reasoning bloat out of generalist chat models—and costs less than a coffee on Tinker.

Code, deterministic benchmark, & LoRA adapter (`bikrambrar/Inkling-2-Mini-StrictMCP`): `<links_after_public_flip>`
