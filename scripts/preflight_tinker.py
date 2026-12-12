"""Preflight check for Tinker API connectivity & Inkling-2-Mini-Base availability."""

from __future__ import annotations

import os
import sys

import tinker
from tinker_cookbook import model_info


def main() -> int:
    if not os.environ.get("TINKER_API_KEY"):
        print("ERROR: TINKER_API_KEY not set. Run via: ~/.local/bin/secret run TINKER_API_KEY -- uv run python scripts/preflight_tinker.py")
        return 1

    base_model = "thinkingmachines/Inkling-2-Mini-Base"
    chat_model = "thinkingmachines/Inkling-2-Mini"
    print(f"Recommended renderer ({base_model}): {model_info.get_recommended_renderer_name(base_model)}")
    print(f"Recommended renderer ({chat_model}): {model_info.get_recommended_renderer_name(chat_model)}")

    caps = tinker.RestClient().get_server_capabilities().result()
    inkling_models = [m.model_name for m in caps.supported_models if "Inkling" in m.model_name]
    print(f"\nLive Tinker Inkling models ({len(inkling_models)}):")
    for name in inkling_models:
        print(f"  - {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
