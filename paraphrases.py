"""Test wording sensitivity on matched triples using the original frozen latents."""

import argparse
import hashlib
import json
import resource
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EDITS = ("ablate", "steer", "double")


def read_plan(config, parent_sha):
    raw = (ROOT / "paraphrases.json").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != (ROOT / "paraphrases.sha256").read_text().split()[0]:
        raise ValueError("Paraphrase plan checksum mismatch")
    plan = json.loads(raw)
    if plan["parent_sha256"] != parent_sha:
        raise ValueError("Paraphrase plan requires the original frozen configuration")

    seen = {row["prompt"] for row in config["prompts"]}
    groups = defaultdict(list)
    for row in plan["prompts"]:
        if row["prompt"] in seen or row["split"] != "paraphrase":
            raise ValueError(f"Duplicate or mislabeled prompt in {row['pair_id']}")
        seen.add(row["prompt"])
        groups[row["feature"], row["pair_id"]].append(row)

    for feature in config["settings"]:
        if sum(f == feature for f, _ in groups) != 10:
            raise ValueError(f"Expected ten topics for {feature}")
    for (feature, topic), rows in groups.items():
        if (
            [r["family"] for r in rows] != plan["variants"][feature]
            or [r["label"] for r in rows] != ["positive", "positive", "negative"]
            or len({(r["target_id"], r["contrast_id"]) for r in rows}) != 1
        ):
            raise ValueError(f"Inconsistent wording or candidates for {topic}")
    return plan, sha


def summarize(rows, plan, config):
    """Use one bootstrap draw matrix per feature for every variant and edit."""
    import numpy as np
    import pandas as pd

    data = pd.DataFrame(rows)
    keys = ["feature", "pair_id", "family"]
    if len(data) != 840 or data.duplicated(keys + ["condition", "seed"]).any():
        raise ValueError("Expected 60 prompts with 14 distinct conditions each")
    if not data.groupby(keys).size().eq(14).all():
        raise ValueError("Incomplete intervention set")

    baseline = data[data.condition == "baseline"].set_index(keys)
    values = baseline[["activation", "score"]].copy()
    values["active"] = (values.activation > 0).astype(float)
    values["aligned"] = ((values.score > 0) & (baseline.label == "positive")) | (
        (values.score < 0) & (baseline.label == "negative")
    )
    values["aligned"] = values.aligned.astype(float)
    for edit in EDITS:
        values[edit] = data[data.condition == edit].set_index(keys).delta
        controls = data[data.condition == edit + "_random"].groupby(keys)
        values[edit + "_control"] = controls.delta.mean()
        values[edit + "_net"] = values[edit] - values[edit + "_control"]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Incomplete or nonfinite paraphrase measurements")

    rng = np.random.default_rng(config["bootstrap_seed"])
    stats = []
    for feature, (first, second, control) in plan["variants"].items():
        group = values.loc[feature]
        a, b, c = [group.xs(v, level="family").sort_index() for v in (first, second, control)]
        if len(a) != 10 or not a.index.equals(b.index) or not a.index.equals(c.index):
            raise ValueError(f"Unmatched topics for {feature}")
        draws = rng.integers(0, len(a), size=(config["resamples"], len(a)))
        difference = b - a
        difference["abs_activation_change"] = difference.activation.abs()
        difference["active_changed"] = difference.active.abs()
        for contrast, frame in [
            (first, a), (second, b), (control, c),
            (f"{second}_minus_{first}", difference),
            (f"{first}_minus_{control}", a - c),
            (f"{second}_minus_{control}", b - c),
        ]:
            matrix = frame.to_numpy()
            lo, hi = np.quantile(matrix[draws].mean(axis=1), [0.025, 0.975], axis=0)
            for name, mean, low, high in zip(frame.columns, matrix.mean(axis=0), lo, hi):
                stats.append(dict(feature=feature, contrast=contrast, topics=len(a),
                                  metric=name, mean=mean, lo=low, hi=high))
    return pd.DataFrame(stats)


def main(dest):
    start = time.monotonic()
    from run import experiment, frozen, load, torch
    from select_features import dump

    config, parent_sha = frozen()
    plan, sha = read_plan(config, parent_sha)
    dest.mkdir(parents=True, exist_ok=False)
    model, sae = load()
    before = time.monotonic()
    rows = []
    for i, prompt in enumerate(plan["prompts"], 1):
        rows.extend(experiment(config, model, sae, prompt))
        if i % 15 == 0:
            print(f"Evaluated {i}/{len(plan['prompts'])} paraphrase prompts", flush=True)
    elapsed = time.monotonic() - before
    summary = summarize(rows, plan, config)
    dump(dest / "combined.csv", rows)
    summary.to_csv(dest / "summary.csv", index=False)
    runtime = dict(
        config_sha256=parent_sha, plan_sha256=sha, device="cpu",
        threads=torch.get_num_threads(), batch_size=1, rows=len(rows),
        forward_loop_s=elapsed, total_run_s=time.monotonic() - start,
        peak_RSS_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    (dest / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
    print(f"Saved {len(rows)} paraphrase measurements in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    main(parser.parse_args().out)
