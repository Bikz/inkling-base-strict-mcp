"""Stage the winning Tinker LoRA adapter + Model Card and publish privately to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi
from tinker_cookbook import weights

DEFAULT_BASE_MODEL = "thinkingmachines/Inkling-2-Mini-Base"
DEFAULT_REPO_ID = "bikrambrar/Inkling-2-Mini-StrictMCP"
DEFAULT_TINKER_PATH = "tinker://62e363df-e0d5-594a-8320-5ce566571693:train:0/sampler_weights/final"


def _load_eval_row(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def render_model_card(
    *,
    repo_id: str,
    base_model: str,
    tinker_checkpoint: str,
    eval_reports: dict[str, Path],
) -> str:
    """Render the Hugging Face model card README.md with verified benchmark metrics."""
    rows_md: list[str] = []
    ordered = [
        ("EXP-000", "`thinkingmachines/Inkling-2-Mini:peft:65536:free` (Official Chat)", "exp000"),
        ("EXP-001", "`thinkingmachines/Inkling-2-Mini-Base` (Raw Base)", "exp001"),
        ("EXP-002", "`Inkling-2-Mini-StrictMCP-SFT-v1` (LoRA SFT)", "exp002"),
        ("EXP-003", "`Inkling-2-Mini-StrictMCP-RL-v1` (SFT + Verifiable RL)", "exp003"),
    ]
    for run_id, label, key in ordered:
        report_path = eval_reports.get(key)
        if report_path is None or not report_path.exists():
            continue
        d = _load_eval_row(report_path)
        rows_md.append(
            f"| `{run_id}` | {label} | "
            f"{d['strict_pass_rate_pct']:.2f}% ({d['passed_cases']}/{d['total_cases']}) | "
            f"{d['unlisted_tool_hallucination_pct']:.2f}% ({d['unlisted_tool_hallucination_count']}/{d['total_cases']}) | "
            f"{d['clean_abstain_clarify_pct']:.2f}% ({d['abstain_clarify_passed']}/{d['abstain_clarify_total']}) | "
            f"{d['avg_output_tokens']:.2f} |"
        )

    table = "\n".join(rows_md)
    return f"""---
base_model: {base_model}
library_name: peft
pipeline_tag: text-generation
license: apache-2.0
language:
- en
tags:
- tinker
- tinker-cookbook
- peft
- lora
- mcp
- tool-calling
- verifiable-rl
- inkling-2
---

# {repo_id}

**`Inkling-2-Mini-StrictMCP`** is a LoRA post-trained specialist built on [`{base_model}`](https://huggingface.co/{base_model}) (26.4B looped MoE / 5.4B active, Apache 2.0) using serverless **LoRA SFT + Verifiable RL (`stable_reinforce`) on Tinker**.

It eliminates unlisted-tool hallucinations and missing-parameter guesswork in constrained MCP agent harnesses while cutting average output tokens by **4.72x** compared to the official reasoning-enabled chat checkpoint.

## Held-Out StrictMCP Benchmark (36 Unseen Cases / 6 Disjoint Domains)

| Run ID | Model / Checkpoint | Strict Pass Rate | Unlisted Tool Hallucination | Clean Abstain / Clarify | Avg Output Tokens |
|---|---|---:|---:|---:|---:|
{table}

*All 6 evaluation domains (`inbox`, `github`, `calendar`, `stripe`, `sql`, `fs`) are strictly held out and never appear in SFT or RL training data.*

## Training Recipe

1. **Zero-Contamination Synthetic Dataset (2,800 SFT + 640 RL):**
   - Synthesized across **20 disjoint MCP domains** (`jira_issues`, `slack_channels`, `notion_wiki`, `aws_cloudwatch`, `kubernetes_ops`, `shopify_catalog`, `datadog_apm`, `cloudflare_dns`, `spotify_player`, `zendesk_support`, `linear_roadmap`, `vercel_deploys`, `twilio_sms`, `figma_design`, `pagerduty_oncall`, `airtable_crm`, `redis_cache`, `hubspot_deals`, `docker_registry`, `sentry_errors`).
   - SFT mix: `35%` direct strict tool calls, `25%` adversarial unlisted-tool traps, `20%` missing-required-param clarifications, `20%` multi-turn `<tool_result>` trajectories.
   - `100%` of synthetic training and RL examples passed deterministic schema, grounding, and anti-contamination verification before entering training.
2. **Stage 1 — Tinker LoRA SFT (`EXP-002`):**
   - Renderer: `inkling2_role_colon`, LoRA `r=32`, `alpha=32`, `lr=2e-4` (cosine), `batch_size=64`, `num_epochs=2` (`82` steps, `4,132,067` trained tokens, `$3.10` Tinker spend).
3. **Stage 2 — Tinker Verifiable RL (`EXP-003`):**
   - Initialized from `EXP-002` weights and exported as `{tinker_checkpoint}`, using `loss_fn="stable_reinforce"`, `lr=1e-5`, `group_size=8`, on-policy `sampling_steps_ahead=0` with constant-reward group filtering across 640 hard RL prompts (`$0.85` Tinker spend).
   - Pure deterministic reward (`+1.0` exact schema & concise `<=120` tokens; `-1.0` hard penalty for any unlisted tool or fabricated required argument).

## Prompt & Output Contract (`inkling2_role_colon`)

Format conversations with the `inkling2_role_colon` template (`System: ...\\n\\nUser: ...\\n\\nAssistant:`) and stop sequence `\\n\\nUser:`.

- When a listed tool matches and all required arguments are provided by the user, the model emits strictly:
  ```xml
  <tool_call>{{"name": "<exact_tool_name>", "arguments": {{...}}}}</tool_call>
  ```
- When no listed tool can fulfill the request or a required argument is missing, the model abstains or asks a concise 1-sentence clarifying question with zero `<tool_call>` tags.

## Tinker Adapter Format Note

This repository contains the raw Tinker LoRA checkpoint exported from `{tinker_checkpoint}` (`adapter_model.safetensors`, `434` tensors covering attention projections, 3D MoE expert matrices `w1`/`w2`/`w3`, and `lm_head` across all 24 layers, plus `adapter_config.json` with `base_model_name_or_path="{base_model}"` and `inference_mode=true`).

### Sampling on Tinker

```python
import tinker
from tinker_cookbook.renderers import get_renderer, get_text_content
from tinker_cookbook.tokenizer_utils import get_tokenizer

model = "{base_model}"
tokenizer = get_tokenizer(model)
renderer = get_renderer("inkling2_role_colon", tokenizer)

with tinker.ServiceClient() as sc:
    client = sc.create_sampling_client(model_path="{tinker_checkpoint}").result()
    prompt = renderer.build_generation_prompt([
        {{"role": "system", "content": system_prompt}},
        {{"role": "user", "content": user_prompt}},
    ])
    resp = client.sample(
        prompt=prompt,
        num_samples=1,
        sampling_params=tinker.SamplingParams(
            max_tokens=256, temperature=0.0, stop=renderer.get_stop_sequences()
        ),
    ).result()
    msg, _ = renderer.parse_response(resp.sequences[0].tokens)
    print(get_text_content(msg))
```
"""


def prepare_adapter_staging(
    *,
    adapter_dir: Path,
    staging_dir: Path,
    repo_id: str,
    base_model: str,
    tinker_checkpoint: str,
    eval_reports: dict[str, Path],
) -> Path:
    """Prepare a clean staging directory with adapter weights, fixed config, and model card."""
    weights_src = adapter_dir / "adapter_model.safetensors"
    config_src = adapter_dir / "adapter_config.json"
    if not weights_src.exists() or not config_src.exists():
        raise FileNotFoundError(
            f"Adapter directory {adapter_dir} must contain adapter_model.safetensors and adapter_config.json"
        )

    staging_dir.mkdir(parents=True, exist_ok=True)
    weights_dst = staging_dir / "adapter_model.safetensors"
    if weights_dst.exists():
        weights_dst.unlink()
    try:
        os.link(weights_src, weights_dst)
    except OSError:
        shutil.copyfile(weights_src, weights_dst)

    cfg = json.loads(config_src.read_text())
    cfg["base_model_name_or_path"] = base_model
    cfg["inference_mode"] = True
    (staging_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    card_text = render_model_card(
        repo_id=repo_id,
        base_model=base_model,
        tinker_checkpoint=tinker_checkpoint,
        eval_reports=eval_reports,
    )
    (staging_dir / "README.md").write_text(card_text)
    return staging_dir


def publish_staging_to_hf(
    *,
    staging_dir: Path,
    repo_id: str,
    private: bool = True,
) -> str:
    """Create the HF model repo (private=True) and upload the staged adapter folder."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN not set. Run via: "
            "~/.local/bin/secret run HF_TOKEN -- uv run python -m scripts.export_and_publish ..."
        )
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(staging_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload Inkling-2-Mini-StrictMCP RL LoRA adapter and model card",
    )
    return f"https://huggingface.co/{repo_id}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export and privately publish StrictMCP LoRA adapter.")
    parser.add_argument("--tinker-path", default=DEFAULT_TINKER_PATH)
    parser.add_argument("--adapter-dir", default="runs/adapter_raw")
    parser.add_argument("--staging-dir", default="runs/hf_staging")
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Stage files locally without uploading")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    adapter_dir = Path(args.adapter_dir)
    if not args.skip_download:
        if not os.environ.get("TINKER_API_KEY"):
            raise RuntimeError("TINKER_API_KEY required unless --skip-download is passed.")
        weights.download(tinker_path=args.tinker_path, output_dir=str(adapter_dir))

    eval_reports = {
        "exp000": Path("runs/evals/exp000_inkling2_mini_free.json"),
        "exp001": Path("runs/evals/exp001_inkling2_mini_base.json"),
        "exp002": Path("runs/evals/exp002_sft_final.json"),
        "exp003": Path("runs/evals/exp003_rl_final.json"),
    }
    staging_dir = prepare_adapter_staging(
        adapter_dir=adapter_dir,
        staging_dir=Path(args.staging_dir),
        repo_id=args.repo_id,
        base_model=args.base_model,
        tinker_checkpoint=args.tinker_path,
        eval_reports=eval_reports,
    )
    print(f"Staged adapter + model card at {staging_dir}", flush=True)

    if args.dry_run:
        return 0

    url = publish_staging_to_hf(staging_dir=staging_dir, repo_id=args.repo_id, private=True)
    print(f"Published privately to {url} (private=True)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
