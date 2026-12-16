"""Evaluate the two SAE latents using the frozen experimental configuration."""

import time

start = time.monotonic()
import sys
import platform
import hashlib
import resource
import csv
import json
import argparse
import importlib.metadata as md
from engine import ROOT, HOOK, MANIFEST, RELEASE, load, torch
from select_features import discover, prepare


def frozen():
    raw = (ROOT / "frozen.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == (ROOT / "frozen.sha256").read_text().split()[0]
    cf = json.loads(raw)
    assert cf["manifests"] == MANIFEST and cf["hook"] == HOOK and cf["sae"] == RELEASE
    assert cf["model"] == "gpt2-small" and cf["steps"] == [1, 2]
    return cf, digest


@torch.inference_mode()
def experiment(cf, model, sae, r):
    setting = cf["settings"][r["feature"]]
    j = setting["latent"]
    idx = r["position"]
    assert prepare(r.copy(), model, setting["rule"]) == r
    ids = torch.tensor([r["token_ids"]])
    assert idx == ids.size(1) - 1
    baseline = model(ids)[0, -1].clone()
    saved = []

    def capture(h, hook):
        saved.append(h[0, idx].clone())
        return h

    unchanged = model.run_with_hooks(ids, fwd_hooks=[(HOOK, capture)])[0, -1].clone()
    assert len(saved) == 1
    err = (baseline - unchanged).abs().max().item()
    assert err <= cf["atol"], err
    h = saved[0]
    code = sae.encode(h[None])[0]
    a = code[j].item()
    direction = sae.W_dec[j]
    assert abs(direction.norm().item() - 1) < 0.001
    # Direct edits on h leave the original reconstruction residual in place.
    lp = baseline.double().log_softmax(-1)
    top = int(lp.argmax())

    def score(logits):
        return float(logits[r["target_id"]]) - float(logits[r["contrast_id"]])

    def record(name, logits, strength, norm, seed=None):
        logq = logits.double().log_softmax(-1)
        arg = int(logq.argmax())
        kl = float((lp.exp() * (lp - logq)).sum())
        assert torch.isfinite(logits).all() and kl >= -1e-10
        return dict(
            **{k: v for k, v in r.items() if k != "token_ids"},
            latent=j,
            activation=a,
            condition=name,
            seed=seed,
            strength=strength,
            perturbation_norm=norm,
            target_logit=float(logits[r["target_id"]]),
            contrast_logit=float(logits[r["contrast_id"]]),
            score=score(logits),
            delta=score(logits) - score(baseline),
            top_id=arg,
            top_token=model.tokenizer.decode(arg),
            top_changed=int(arg != top),
            kl_nats=kl,
            max_no_change_error=err,
        )

    yield record("baseline", baseline, 0, 0)
    if r["split"] == "dev":
        return
    yield record("noop", unchanged, 0, 0)

    def intervene(delta):
        def edit(state, hook):
            assert torch.equal(state[0, idx], h)
            result = state.clone()
            result[0, idx] += delta
            return result

        return model.run_with_hooks(ids, fwd_hooks=[(HOOK, edit)])[0, -1].clone()

    for cond, coef in [
        ("ablate", -a),
        ("steer", setting["s"]),
        ("double", 2 * setting["s"]),
    ]:
        d = direction * coef
        norm = float(d.norm())
        yield record(cond, intervene(d), coef, norm)
        for seed in cf["random_seeds"]:
            rand = torch.randn(d.shape, generator=torch.Generator().manual_seed(seed))
            rand = rand / rand.norm() * norm
            matched = float(rand.norm())
            assert abs(norm - matched) < 1e-5
            yield record(cond + "_random", intervene(rand), norm, matched, seed)


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--out", type=str, default="replication")
    dest = ROOT / arg.parse_args().out
    dest.mkdir(exist_ok=False, parents=True)
    cf, digest = frozen()
    model, sae = load()
    assert torch.get_num_threads() == cf["threads"]
    # Validate the development search independently of the frozen test settings.
    found = discover(model, sae, dest)
    for feat, p in found.items():
        q = cf["settings"][feat]
        assert (
            p["latent"] == q["latent"]
            and p["rule"] == q["rule"]
            and abs(p["s"] - q["s"]) < 0.001
        )
    before = time.monotonic()
    n = 0
    with (dest / "combined.csv").open("w", newline="") as f:
        for i, r in enumerate(cf["prompts"], 1):
            for row in experiment(cf, model, sae, r):
                if not n:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                n += 1
            f.flush()
            if i % 10 == 0:
                print(
                    "Completed",
                    i,
                    "prompts in",
                    round(time.monotonic() - before, 1),
                    "seconds",
                    flush=True,
                )
    assert n == 880
    stats = dict(
        config_sha256=digest,
        python=sys.version,
        platform=platform.platform(),
        device="cpu",
        threads=torch.get_num_threads(),
        batch_size=1,
        rows=n,
        forward_loop_s=time.monotonic() - before,
        total_run_s=time.monotonic() - start,
        peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        versions={
            p: md.version(p)
            for p in [
                "torch",
                "transformers",
                "sae-lens",
                "transformer-lens",
                "numpy",
                "pandas",
                "matplotlib",
            ]
        },
    )
    (dest / "runtime.json").write_text(json.dumps(stats, indent=2))
    print(
        f"Recorded {n} rows in {stats['total_run_s']:.1f} s "
        f"with peak memory of {stats['peak_RSS_MiB']:.0f} MiB."
    )


if __name__ == "__main__":
    main()
