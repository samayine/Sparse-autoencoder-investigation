"""Record prompts, token IDs and intervention settings before model evaluation."""

from engine import HOOK, RELEASE, ROOT, MANIFEST, GPT2TokenizerFast, MODELS
from select_features import prepare
from dev import dev
from heldout import heldout
from wording import wording_plan
from hashlib import sha256
import json


class Tokenizer:
    def __init__(self):
        self.tokenizer = GPT2TokenizerFast.from_pretrained(str(MODELS / "gpt2"))

    def to_tokens(self, text):
        import torch

        return torch.tensor(
            [[50256] + self.tokenizer.encode(text, add_special_tokens=False)]
        )

    def to_single_token(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        assert len(ids) == 1, (text, ids)
        return ids[0]


def save_plan(name, raw):
    digest = sha256(raw).hexdigest()
    with (ROOT / f"{name}.json").open("xb") as f:
        f.write(raw)
    with (ROOT / f"{name}.sha256").open("x") as f:
        f.write(f"{digest}  {name}.json\n")
    print(f"{name}.json  {digest}")
    return digest


def freeze():
    settings = json.loads((ROOT / "selection.json").read_text())
    config = dict(
        model="gpt2-small",
        sae=RELEASE,
        hook=HOOK,
        settings=settings,
        bos=50256,
        center_writing_weights=True,
        threshold=0,
        random_seeds=[0, 1, 2],
        bootstrap_seed=8471,
        resamples=10000,
        atol=0.0001,
        steps=[1, 2],
        batch_size=1,
        threads=4,
        hypotheses={
            "negation": [
                "Scoped negation predicts stronger responses when the queried state is denied, even with not in both versions.",
                "A local wording feature responds to short negative restatements and weakens when not occurs in either clause.",
            ],
            "uncertainty": [
                "Uncertainty about the queried event predicts larger responses to chance and to might on that event.",
                "A surface or topic cue predicts little separation when might appears in both statements or neither.",
            ],
        },
        predictions="Higher D on positive prompts. If the feature promotes the target, ablation lowers D and steering increases D relative to random controls.",
        manifests=MANIFEST,
        prompts=[],
    )
    m = Tokenizer()
    rows = dev() + heldout()
    assert len(set(r["prompt"] for r in rows)) == 90
    for r in rows:
        s = settings[r["feature"]]
        prepare(r, m, s["rule"])
        assert r["position"] == r["length"] - 1
        config["prompts"].append(r)
    digest = save_plan("frozen", json.dumps(config, indent=2).encode())
    plan = wording_plan(digest)
    for row in plan["prompts"]:
        prepare(row, m, settings[row["feature"]]["rule"])
    save_plan("paraphrases", (json.dumps(plan, indent=2) + "\n").encode())


if __name__ == "__main__":
    freeze()
