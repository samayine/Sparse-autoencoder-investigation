"""Pinned public checkpoints and CPU-only forward passes."""

import os
import hashlib
import json
import time
from pathlib import Path
from contextlib import chdir

os.environ.update(
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    TOKENIZERS_PARALLELISM="false",
    WANDB_MODE="disabled",
)
import torch
from transformer_lens import HookedTransformer
from sae_lens import SAE
from transformers import GPT2TokenizerFast, GPT2LMHeadModel

HOOK = "blocks.8.hook_resid_pre"
RELEASE = "gpt2-small-res-jb"
ROOT = Path(__file__).resolve().parent
MODELS = Path(os.environ.get("SAE_MODELS", ROOT / "models")).absolute()
MANIFEST = json.loads((ROOT / "checkpoints.json").read_text())


def fetch():
    import requests

    for path, meta in MANIFEST.items():
        dest = MODELS / path
        if not dest.exists():
            print("Downloading", path, flush=True)
            dest.parent.mkdir(exist_ok=True, parents=True)
            part = dest.with_suffix(".part")
            for i in range(3):
                try:
                    with requests.get(meta["url"], stream=True, timeout=120) as r:
                        r.raise_for_status()
                        with part.open("wb") as f:
                            for chunk in r.iter_content(1024**2):
                                f.write(chunk)
                    assert (
                        hashlib.file_digest(part.open("rb"), "sha256").hexdigest()
                        == meta["sha256"]
                    )
                    part.replace(dest)
                    break
                except Exception:
                    if i == 2:
                        raise
                    time.sleep(3)
        with dest.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
                raise ValueError(f"Checkpoint hash mismatch in {path}")


def load():
    fetch()
    torch.manual_seed(17)
    torch.set_num_threads(4)
    # TransformerLens resolves its official name 'gpt2' against this local directory.
    with chdir(MODELS):
        tok = GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)
        hf = GPT2LMHeadModel.from_pretrained("gpt2", local_files_only=True).eval()
        model = HookedTransformer.from_pretrained_no_processing(
            "gpt2-small",
            hf_model=hf,
            tokenizer=tok,
            device="cpu",
            center_writing_weights=True,
            default_prepend_bos=True,
        )
        sae = SAE.load_from_disk("sae", device="cpu")
    for net in (model, sae):
        net.eval().requires_grad_(False)
    assert sae.cfg.hook_name == HOOK and sae.cfg.d_in == 768 and sae.cfg.d_sae == 24576
    with torch.inference_mode():
        x = model.to_tokens("The capital of France is")
        error = (model(x) - hf(x).logits).abs().max().item()
        print("Max logit difference from original GPT-2", error, flush=True)
        assert error < 0.003
    return model, sae


if __name__ == "__main__":
    m, a = load()
    with torch.inference_mode():
        x = m.to_tokens("The light is not off. It is")
        h = m(x, stop_at_layer=8)
        z = a.encode(h[0, -1:])
        print(f"Token IDs = {x[0].tolist()}")
        print(f"Residual shape = {tuple(h.shape)}, SAE output shape = {tuple(z.shape)}")
        print(f"Active latents = {(z > 0).sum().item()}, peak activation = {z.max().item():.4f}")
        print(f"Mean decoder norm = {a.W_dec.norm(dim=1).mean().item():.4f}")
