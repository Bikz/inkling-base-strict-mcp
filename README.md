# Inkling-2-Mini-StrictMCP

Post-training [`thinkingmachines/Inkling-2-Mini-Base`](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base) (Apache 2.0, 26.4B looped MoE / 5.4B active) via **Tinker serverless LoRA SFT + verifiable GRPO RL** into a zero-hallucination, concise MCP tool-calling model.

See [`SPEC.md`](./SPEC.md) for the full experimental plan and [`EXPERIMENTS.md`](./EXPERIMENTS.md) for live benchmark results.

## Quickstart
```zsh
uv sync
uv run pytest
~/.local/bin/secret run TINKER_API_KEY -- uv run python scripts/preflight_tinker.py
```
