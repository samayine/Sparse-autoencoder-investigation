"""Offline checks for the frozen prompts, interventions and paired estimates."""

import csv
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from paraphrases import read_plan, summarize
from verify_run import REF, ROOT, check_reference

CONFIG, SHA, _ = check_reference()
PLAN, _ = read_plan(CONFIG, SHA)


def test_primary_splits():
    prompts = CONFIG["prompts"]
    assert len(set(p["latent"] for p in CONFIG["settings"].values())) == 2
    assert len({p["prompt"] for p in prompts}) == 90
    for feature in CONFIG["settings"]:
        rows = [p for p in prompts if p["feature"] == feature]
        assert len({r["prompt"] for r in rows}) == 50
        assert Counter(r["split"] for r in rows) == dict(dev=20, test=20, unrelated=10)
        families = {}
        for split in ("dev", "test"):
            subset = [r for r in rows if r["split"] == split]
            pairs = defaultdict(list)
            for r in subset:
                pairs[r["pair_id"]].append(r)
            assert len(pairs) == 10
            for pair in pairs.values():
                assert {r["label"] for r in pair} == {"positive", "negative"}
                assert len({(r["family"], r["target_id"], r["contrast_id"]) for r in pair}) == 1
            families[split] = Counter(r["family"] for r in subset)
        assert sorted(families["test"].values()) == [10, 10]
        assert families["test"].keys() - families["dev"].keys()


def test_paraphrases_hold_topic_and_targets_fixed():
    groups = defaultdict(list)
    for p in PLAN["prompts"]:
        groups[p["pair_id"]].append(p)
    assert len(groups) == 20
    for first, second, control in groups.values():
        base = control["prompt"]
        if first["feature"] == "negation":
            assert first["prompt"] == base.replace(" is ", " is not ", 1)
            assert second["prompt"] == base.replace(" is ", " isn't ", 1)
        else:
            assert first["prompt"] == base.replace(" will ", " might ", 1)
            assert second["prompt"] == "Perhaps " + base[0].lower() + base[1:]
        assert len({(p["target"], p["contrast"]) for p in (first, second, control)}) == 1


def test_tokenization():
    from tokenizers import Tokenizer

    path = Path(os.getenv("SAE_MODELS", ROOT / "models")) / "gpt2/tokenizer.json"
    if not path.is_file():
        pytest.skip("Run reproduce.sh to cache the pinned tokenizer")
    tokenizer = Tokenizer.from_file(str(path))
    for p in CONFIG["prompts"] + PLAN["prompts"]:
        ids = tokenizer.encode(p["prompt"]).ids
        assert [CONFIG["bos"]] + ids == p["token_ids"]
        assert p["position"] == len(ids) == p["length"] - 1 < 64
        assert p["position_token"] == tokenizer.decode([ids[-1]])
        assert p["target_id"] != p["contrast_id"]
        for k in ("target", "contrast"):
            assert tokenizer.encode(p[k]).ids == [p[k + "_id"]]
            assert tokenizer.encode(p["prompt"] + p[k]).ids == ids + [p[k + "_id"]]


@pytest.mark.parametrize("directory,plan,count", [(REF, CONFIG, 880), (REF / "paraphrases", PLAN, 840)])
def test_measured_conditions(directory, plan, count):
    with (directory / "combined.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == count
    groups = defaultdict(dict)
    for row in rows:
        key = row["feature"], row["prompt"]
        groups[key][row["condition"], row["seed"]] = row
    assert len(groups) == len(plan["prompts"])
    for p in plan["prompts"]:
        group = groups[p["feature"], p["prompt"]]
        base = group["baseline", ""]
        settings = CONFIG["settings"][p["feature"]]
        for r in group.values():
            assert all(str(v) == r[k] for k, v in p.items() if k != "token_ids")
            assert int(r["latent"]) == settings["latent"]
            assert r["activation"] == base["activation"]
            assert float(r["score"]) == float(r["target_logit"]) - float(r["contrast_logit"])
            assert float(r["delta"]) == float(r["score"]) - float(base["score"])
            assert float(r["max_no_change_error"]) <= CONFIG["atol"]
            assert int(r["top_changed"]) == (r["top_id"] != base["top_id"])
            assert float(r["kl_nats"]) >= -1e-10
        if p["split"] == "dev":
            assert len(group) == 1
            continue
        assert len(group) == 14
        assert float(group["noop", ""]["delta"]) == 0
        s = settings["s"]
        for cond, coef in [("ablate", -float(base["activation"])), ("steer", s), ("double", 2*s)]:
            edit = group[cond, ""]
            assert float(edit["strength"]) == coef
            norm = float(edit["perturbation_norm"])
            assert norm == pytest.approx(abs(coef), rel=0.001)
            for seed in range(3):
                control = group[cond + "_random", str(seed)]
                assert abs(float(control["perturbation_norm"]) - norm) < 1e-5
                if coef == 0:
                    assert norm == float(edit["delta"]) == float(control["delta"]) == 0


def test_paired_bootstrap():
    """Independently resample paired differences between the two positive wordings."""
    data = pd.read_csv(REF / "paraphrases/combined.csv", float_precision="round_trip")
    saved = pd.read_csv(REF / "paraphrases/summary.csv")
    pd.testing.assert_frame_equal(summarize(data, PLAN, CONFIG), saved)
    rng = np.random.default_rng(CONFIG["bootstrap_seed"])
    for feature, (first, second, _) in PLAN["variants"].items():
        base = data[(data.feature == feature) & (data.condition == "baseline")]
        wide = base.pivot(index="pair_id", columns="family", values="activation")
        diffs = (wide[second] - wide[first]).to_numpy()
        samples = rng.choice(diffs, size=(CONFIG["resamples"], 10)).mean(axis=1)
        row = saved[(saved.feature == feature) & (saved.metric == "activation") &
                    (saved.contrast == f"{second}_minus_{first}")].iloc[0]
        assert row["mean"] == pytest.approx(diffs.mean())
        np.testing.assert_allclose([row.lo, row.hi], np.quantile(samples, [0.025, 0.975]))


def test_primary_analysis_from_raw_measurements(tmp_path):
    """Regenerate the three primary tables in isolation, including paired intervals."""
    from shutil import copyfile
    from analyze import analyze

    copyfile(REF / "combined.csv", tmp_path / "combined.csv")
    analyze(tmp_path)
    for name in ("prompt_effects.csv", "paired_summary.csv", "unrelated.csv"):
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp_path / name, keep_default_na=False),
            pd.read_csv(REF / name, keep_default_na=False),
            check_exact=False, atol=1e-12, rtol=1e-12,
        )
