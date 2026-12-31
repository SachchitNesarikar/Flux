"""Load the pinned target and the tokenized public fixtures."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
TARGET = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def load_context(device="cuda"):
    from transformers import Qwen2ForCausalLM
    model = Qwen2ForCausalLM.from_pretrained(
        TARGET, revision=REVISION, dtype=torch.float16, attn_implementation="sdpa")
    model = model.to(device).eval()
    return SimpleNamespace(target=model, device=device,
                           eos_id=model.config.eos_token_id, max_active=8)


def load_inputs():
    return json.loads((ROOT / "public-inputs.json").read_text(encoding="utf-8"))
