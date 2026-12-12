# Inkling-2-Mini-StrictMCP

Post-training [`thinkingmachines/Inkling-2-Mini-Base`](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base) (Apache 2.0, 26.4B looped MoE / 5.4B active) via **Tinker serverless LoRA SFT + verifiable RL (`stable_reinforce`)** into a zero-hallucination, low-token MCP tool-calling specialist.

- **Model weights (staged privately):** [`bikrambrar/Inkling-2-Mini-StrictMCP`](https://huggingface.co/bikrambrar/Inkling-2-Mini-StrictMCP) (`private=True`, LoRA `r=32`)
- **Experiments notebook:** [`EXPERIMENTS.md`](./EXPERIMENTS.md)
- **Experimental design:** [`SPEC.md`](./SPEC.md)
- **Held-out deterministic benchmark:** [`evals/strict_mcp_bench.py`](./evals/strict_mcp_bench.py)

---

## Held-Out Benchmark Results (36 Cases / 6 Disjoint Domains)

All 6 evaluation MCP domains (`inbox`, `github`, `calendar`, `stripe`, `sql`, `fs`) are strictly held out and never appear in SFT or RL training data.

| Run ID | Model / Checkpoint | Stage | Strict Pass Rate | Unlisted Tool Hallucination | Clean Abstain / Clarify | Avg Output Tokens | Median API Latency |
|---|---|---|---:|---:|---:|---:|---:|
| `EXP-000` | `thinkingmachines/Inkling-2-Mini:peft:65536:free` | Official Chat (`tml_v0`, effort=0.9) | 94.44% (34/36) | 0.00% (0/36) | 88.89% (16/18) | 164.53 | 3272.3 ms |
| `EXP-000b` | `thinkingmachines/Inkling-2-Mini:peft:65536:free` | Official Chat (`tml_v0`, effort=0.0) | 94.44% (34/36) | 0.00% (0/36) | 88.89% (16/18) | 109.61 | 3558.8 ms |
| `EXP-001` | `thinkingmachines/Inkling-2-Mini-Base` | Raw Base (`inkling2_role_colon`) | 50.00% (18/36) | 22.22% (8/36) | 0.00% (0/18) | 49.53 | 2460.1 ms |
| `EXP-002` | `Inkling-2-Mini-StrictMCP-SFT-v1` | Tinker LoRA SFT (`r=32`, 2 epochs) | **97.22% (35/36)** | **0.00% (0/36)** | **100.00% (18/18)** | 34.94 | **2493.6 ms** |
| `EXP-003` | `Inkling-2-Mini-StrictMCP-RL-v1` | SFT + Verifiable RL (`stable_reinforce`) | **97.22% (35/36)** | **0.00% (0/36)** | **100.00% (18/18)** | **34.89** | 4534.4 ms* |

*\*All runs evaluated at `temperature=0.0`, `concurrency=1`, `max_tokens=1024`. Remote Tinker API latency includes server batch scheduling jitter (`EXP-003` per-case min `2403 ms`, max `6447 ms`); the **4.72x** output-token reduction (`164.53 -> 34.89` tokens) drives proportional decode speedups on local runtimes.*

### Key Takeaways
1. **Raw base (`EXP-001`) already knows `<tool_call>` syntax (`18/18` valid calls) but fails every trap (`0/18` abstain/clarify):** It invents nonexistent tools (`delete_spam`, `merge_pull_request`, `issue_refund`) on `22.22%` of cases and fabricates placeholder args (`user@example.com`, `config.yaml`).
2. **Official chat (`EXP-000` / `EXP-000b`) avoids invented tools (`0%`) but still fails missing-param clarification (`66.7%`) and carries heavy token overhead even at `effort=0.0`:** At default `effort=0.9` it averages `164.53` tokens/turn (peaking at `523`), and even dialed down to minimum `effort=0.0` it still averages `109.61` tokens/turn (**3.14x** our specialist) while firing the same unrequested `list_threads`/`list_dir` calls on `inbox_05` and `fs_05`.
3. **Focused SFT + Verifiable RL (`EXP-002` -> `EXP-003`) hits `97.22%` pass, `0.00%` hallucinations, `100%` abstain/clarify, and `34.89` avg tokens for `$3.95` total Tinker training spend** (`$3.10` SFT + `$0.85` RL — **4.72x** fewer tokens vs default chat, **3.14x** fewer even vs `effort=0.0`).

---

## Quickstart & Reproducibility

### 1. Setup & Tests
```zsh
uv sync
uv run pytest
uv run ruff check .
```

### 2. Evaluate Any Model or Tinker Checkpoint
```zsh
export TINKER_API_KEY="your-tinker-key"
uv run python -m evals.run_eval \
  --model thinkingmachines/Inkling-2-Mini-Base
```

### 3. Generate Zero-Contamination Datasets (20 Disjoint Domains)
```zsh
export OPENAI_API_KEY="your-openai-key"
uv run python -m data.generate_dataset \
  --sft-count 2800 --rl-count 640
```

### 4. Stage 1 LoRA SFT + Stage 2 Verifiable RL on Tinker
```zsh
# Stage 1: LoRA SFT (rank 32, inkling2_role_colon)
uv run python -m train.run_sft \
  --dataset data/train_sft.jsonl --log-path runs/sft_exp002

# Stage 2: Verifiable RL (stable_reinforce with mixed-reward group filtering)
uv run python -m train.run_rl \
  --rl-data data/train_rl.jsonl \
  --sft-checkpoint "<sft_weights_tinker_path>" \
  --log-path runs/rl_exp003
```

### 5. Export & Stage LoRA Adapter to Hugging Face (`private=True`)
```zsh
export HF_TOKEN="your-hf-token"
uv run python -m scripts.export_and_publish \
  --tinker-path "<rl_sampler_tinker_path>"
```
