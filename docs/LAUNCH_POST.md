# `Inkling-2-Mini-StrictMCP` — Audited Launch Pack

> **Competition Check (Dec 11, 2026 ~6:30 PM PT):** Still **100% first-mover** on both Hugging Face (only raw GGUF/MLX quants of the un-tuned base model exist, 0 downloads) and Hacker News (only Thinking Machines' official announcement).  
> **Privacy & Security Audit:** `gitleaks` scanned all commits (`0 leaks found`); removed all personal `~/.local/bin/secret` paths and stale `60 cases` docstrings across the repo; HF repo [`bikrambrar/Inkling-2-Mini-StrictMCP`](https://huggingface.co/bikrambrar/Inkling-2-Mini-StrictMCP) is still **`private=True`** until you decide to flip it public.

---

## 1. Double- & Triple-Checked Results (Including `EXP-000b` at `effort=0.0`!)

All 6 held-out eval domains (`inbox`, `github`, `calendar`, `stripe`, `sql`, `fs`) were verified strictly disjoint (`0` domain overlap, `0` tool-name overlap) from the 20 synthetic training domains (`2,800` SFT + `640` RL verified rows).

| Run ID | Model / Checkpoint | Strict Pass | Hallucinated Tools | Clean Abstain / Clarify | Avg Output Tokens | Median API RTT | Total Tinker Spend |
|---|---|---:|---:|---:|---:|---:|---:|
| `EXP-001` | Raw `Inkling-2-Mini-Base` (`inkling2_role_colon`) | 50.00% (18/36) | **22.22%** (8/36) | **0.00%** (0/18) | 49.53 | 2,460 ms | <\$0.02 |
| `EXP-000` | Official `Inkling-2-Mini` (`tml_v0`, default `effort=0.9`) | 94.44% (34/36) | 0.00% (0/36) | 88.89% (16/18) | **164.53** | 3,272 ms | \$0.00 (free) |
| `EXP-000b` | Official `Inkling-2-Mini` (`tml_v0`, **min `effort=0.0`**) | 94.44% (34/36) | 0.00% (0/36) | 88.89% (16/18) | **109.61** | 3,559 ms | \$0.00 (free) |
| `EXP-002` | **Our Stage 1 LoRA SFT (`r=32`, 2 epochs)** | **97.22% (35/36)** | **0.00% (0/36)** | **100.00% (18/18)** | 34.94 | **2,494 ms** | \$3.10 |
| `EXP-003` | **Our Stage 2 SFT + Verifiable RL (`stable_reinforce`)** | **97.22% (35/36)** | **0.00% (0/36)** | **100.00% (18/18)** | **34.89** | 4,534 ms* | \$0.85 (**\$3.95 total**) |

### Honest Scientific Findings (Pre-Empting Every HN Critique)
1. **Why the `effort=0.0` check (`EXP-000b`) is the killer finding:** Even when you dial official `Inkling-2-Mini` all the way down to **`effort=0.0`**, it STILL emits **`109.61` avg tokens/turn** (peaking at `293` tokens on `cal_04`) and fails the exact same 2 strict-abstention cases (`inbox_05`, `fs_05`). Starting cleanly from `Inkling-2-Mini-Base` cuts output tokens **3.14× vs `effort=0.0`** and **4.72× vs default `effort=0.9`**!
2. **Honesty on `n=36` and SFT vs RL:** We state plainly that `35/36` vs `34/36` is a 1-case margin on `n=36` (and that official `Inkling-2-Mini`'s 2 misses were exploratory `list_threads`/`list_dir` calls rather than invented tools), and that **Stage 1 SFT did the heavy lifting (`50.0% → 97.2%`, `34.94 tok`)** while Stage 2 RL improved hardest mixed-reward training groups (`0.463 → 0.813`) and tightened phrasing on 11/36 held-out cases (`34.94 → 34.89 tok`). That honesty earns massive credibility on HN and with researchers.
3. **Pre-publish checklist:** Verify `bikrambrar/Inkling-2-Mini-StrictMCP` on Hugging Face is flipped public and `github.com/Bikz/inkling-base-strict-mcp` matches the paper tables before posting.

---

## 2. Ready-to-Post Show HN Draft

**Title:**
`Show HN: Post-training Inkling-2-Mini-Base into a strict MCP tool caller for $3.95`

**Body:**
When Thinking Machines Lab released `Inkling-2-Mini-Base` (Apache 2.0, 26.4B looped MoE / 5.4B active) today, I wanted to test a practical hypothesis: for constrained MCP tool-calling harnesses, is it better to post-train directly from a clean base checkpoint than to fight the baked-in reasoning/exploration habits of a generalist chat model?

I built a small deterministic 36-case held-out benchmark across 6 MCP domains (`inbox`, `github`, `calendar`, `stripe`, `sql`, `fs`) testing exact schema calls, unlisted-tool traps, and missing-required-parameter clarification, then trained a rank-32 LoRA adapter from `Inkling-2-Mini-Base` serverlessly on Tinker (from a 24 GB Mac Mini, zero local GPU) using 20 strictly disjoint synthetic MCP domains (0 domain overlap, 0 tool-name overlap):

- **Raw `Inkling-2-Mini-Base` (`inkling2_role_colon`):** 50.0% (18/36) strict pass — 18/18 valid tool calls, but 0/18 on traps/clarifications (22.2% unlisted tool hallucinations like `delete_spam`, `merge_pull_request`, `issue_refund`, plus fabricated arguments like `user@example.com`). 49.5 avg tokens.
- **Official `Inkling-2-Mini` (`tml_v0`, default `effort=0.9`):** 94.4% (34/36) pass, 0% invented tools, 88.9% abstain/clarify, **164.5 avg output tokens** (peaking at 523 tokens on a 2-sentence refusal).
- **Official `Inkling-2-Mini` (`tml_v0`, minimum `effort=0.0`):** 94.4% (34/36) pass, 0% invented tools, 88.9% abstain/clarify — **still 109.6 avg output tokens** (peak 293).
- **Stage 1 LoRA SFT from Base (`r=32`, 2,800 verified examples, \$3.10 on Tinker):** 97.2% (35/36) pass, 0% hallucinations, 100% (18/18) abstain/clarify, **34.94 avg output tokens**.
- **Stage 2 Verifiable RL (`stable_reinforce`, 640 adversarial prompts, \$0.85 on Tinker):** 97.2% (35/36) pass, 0% hallucinations, 100% abstain/clarify, **34.89 avg output tokens** (hard mixed-reward training groups climbed 0.463 -> 0.813).

Two caveats upfront:
1. 35/36 vs 34/36 on n=36 is a 1-case margin, and the official chat model's two misses were exploratory `list_threads`/`list_dir` calls rather than hallucinated tools (while our single miss was asking for an end date on `"2026-12-20 only"`).
2. Stage 1 SFT did almost all of the headline jump from the raw base model; Stage 2 RL mostly sharpened refusal/clarification conciseness on mixed-reward edge cases.

The real surprise for me was the token tax: even with reasoning effort dialed all the way down to `0.0`, the generalist chat checkpoint still emitted 3.14x more tokens per turn than a specialist trained directly from the base checkpoint (4.72x at default effort) — and getting there from raw base weights cost \$3.95 total on Tinker.

Code, deterministic benchmark, and dataset generator: `<YOUR_GITHUB_URL>`
LoRA weights (`bikrambrar/Inkling-2-Mini-StrictMCP`): `<YOUR_HF_URL>`

---

## 3. Ready-to-Post X / Twitter Thread

**Tweet 1/4:**
Thinking Machines Lab dropped `Inkling-2-Mini-Base` (26.4B MoE / 5.4B active, Apache 2.0) today.

I post-trained it from raw base weights into a strict MCP tool-calling specialist on Tinker for **$3.95 total** — and benchmarked it against official `Inkling-2-Mini` at BOTH default (`effort=0.9`) and minimum (`effort=0.0`) reasoning effort:

- Raw Base: 50.0% pass | 22.2% hallucinated tools | 49.5 tok
- Official Chat (`effort=0.9`): 94.4% pass | 0% halluc. | **164.5 tok**
- Official Chat (`effort=0.0`): 94.4% pass | 0% halluc. | **109.6 tok**
- `Inkling-2-Mini-StrictMCP`: **97.2% pass | 0% halluc. | 100% abstain/clarify | 34.9 tok**

**3.14x fewer tokens even vs `effort=0.0`** (4.72x vs default). Thread on what actually worked 🧵👇

**Tweet 2/4:**
Raw `Inkling-2-Mini-Base` already has a surprisingly strong `<tool_call>` JSON prior (18/18 on direct calls), but fails 0/18 abstention traps — eagerly inventing `delete_spam`, `merge_pull_request`, `issue_refund`, and fabricating `user@example.com`.

Meanwhile, generalist `Inkling-2-Mini` carries a heavy token/exploration prior even when you set `effort=0.0` (109.6 avg tokens, peaking at 293 tokens on a refusal, and firing unrequested `list_threads`/`list_dir` calls on missing-param prompts).

**Tweet 3/4:**
Recipe (zero local GPU — all serverless on Tinker):
- 20 strictly disjoint synthetic MCP domains (0 domain or tool-name overlap with the 6 held-out eval domains: `inbox`, `github`, `calendar`, `stripe`, `sql`, `fs`)
- 2,800 verified SFT rows + 640 adversarial RL prompts
- Stage 1 LoRA SFT (`r=32`, `inkling2_role_colon`, 2 epochs): **50.0% -> 97.2%**, 34.94 tok (**$3.10**)
- Stage 2 Verifiable RL (`stable_reinforce`, filtering constant-reward groups): pushed mixed-reward groups `0.463 -> 0.813`, trimmed to 34.89 tok (**$0.85**)

**Tweet 4/4:**
Honest takeaway: SFT from a clean base checkpoint did the heavy lifting, and skipping generalist chat priors gave a 3.1x–4.7x token reduction on constrained tool harnesses for less than a coffee.

Open-source recipe, benchmark, & LoRA weights: `<GITHUB_URL>` / `<HF_URL>`
CC @thinkymachines @johnschulman2

---

## 4. Ready-to-Send Email to `inkling@thinkingmachines.ai` (For `Inkling-2-Small-Base` 594B-A17B Access!)

**To:** `inkling@thinkingmachines.ai`  
**Subject:** Research access request: `Inkling-2-Small-Base` — Day-1 Tinker SFT+RL results on `Inkling-2-Mini-Base`

Hi John and the Thinking Machines team,

Thank you for open-sourcing `Inkling-2-Mini-Base` under Apache 2.0 and wiring it straight into Tinker.

Right after today's release, I ran a controlled base-to-specialist post-training experiment on Tinker to measure how much "generalist post-training tax" (token overhead + exploratory tool drift) you can remove when training a strict MCP tool-calling policy directly from raw base weights versus using the official chat checkpoint:

- **Setup:** 6 strictly held-out MCP domains (`inbox`, `github`, `calendar`, `stripe`, `sql`, `fs`; 36 deterministic test cases covering typed calls, unlisted-tool traps, and missing-required-parameter clarification), trained on 20 strictly disjoint synthetic MCP domains (`2,800` SFT + `640` verifiable RL prompts, 0 domain/tool overlap).
- **Results (all evaluated at `temperature=0.0` on Tinker):**
  - Raw `Inkling-2-Mini-Base` (`inkling2_role_colon`): `50.0%` (18/36) strict pass (`18/18` direct calls, `0/18` abstain/clarify, `22.2%` unlisted tool hallucinations), `49.5` avg tokens.
  - Official `Inkling-2-Mini` (`tml_v0`, default `effort=0.9`): `94.4%` (34/36) pass, `88.9%` abstain/clarify, `164.5` avg tokens.
  - Official `Inkling-2-Mini` (`tml_v0`, minimum `effort=0.0`): `94.4%` (34/36) pass, `88.9%` abstain/clarify, still `109.6` avg tokens.
  - Our LoRA SFT (`r=32`, `\$3.10`) + Verifiable RL (`stable_reinforce`, `\$0.85`) from `Inkling-2-Mini-Base`: **`97.2%` (35/36) pass, `0%` tool hallucinations, `100%` abstain/clarify, `34.9` avg tokens** (`3.14x` fewer tokens than `effort=0.0`, `4.72x` fewer than default) for **`$3.95` total Tinker spend**.

Reproducible repo + eval harness: `<YOUR_GITHUB_URL>`  
LoRA adapter: `https://huggingface.co/bikrambrar/Inkling-2-Mini-StrictMCP`

I would love to request research access to **`Inkling-2-Small-Base` (594B-A17B)** on Tinker. Specifically, I want to run the exact same controlled scaling study on `Inkling-2-Small-Base` — expanding to a harder 200+ case multi-turn MCP + stateful tool-recovery benchmark — to test:
1. How the base-vs-chat "post-training prior tax" scales from 26B to 594B active-sparse looped MoE, and
2. Where verifiable RL (`stable_reinforce` / GRPO) genuinely pulls ahead of Stage 1 LoRA SFT on multi-turn tool error recovery and strict abstention boundaries (since on single-turn Mini, SFT already saturated 35/36).

Happy to share all benchmark data, failure traces, and Tinker recipes back with the team and the open-source community.

Best,  
Bikram Brar  
(GitHub: `<your handle>` · Hugging Face: `bikrambrar` · Tinker account email: `<your Tinker email>`)
