"""Check comparison behavior on temporary copies of the published data."""

import csv
import shutil

import pytest

from verify_run import REF, ROOT, verify


@pytest.fixture
def replica(tmp_path):
    return shutil.copytree(REF, tmp_path / "run")


def change(folder, filename, column, value, index=0):
    path = folder / filename
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    rows[index][column] = value
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def test_exact_match(replica):
    report = verify(replica, strict=True)
    assert report["result"] == "Exact CSV match"
    assert all(report["identical_figures"].values())
    assert "rebuilt_plans" not in report


def test_rebuilt_inputs_match_evaluation(replica):
    source = replica / "source"
    source.mkdir()
    for filename in ("frozen.json", "frozen.sha256", "paraphrases.json", "paraphrases.sha256",
                     "selection.json", "candidates.csv"):
        shutil.copyfile(ROOT / filename, source / filename)
    report = verify(replica, strict=True)
    assert report["rebuilt_plans"]["frozen"] == report["config_sha256"]
    assert report["rebuilt_plans"]["paraphrases"] == report["paraphrase_runtime"]["plan_sha256"]
    (source / "selection.json").write_text("{}")
    with pytest.raises(ValueError, match="Development search changed"):
        verify(replica)
    (source / "frozen.json").write_text("{}")
    with pytest.raises(ValueError, match="Rebuilt frozen.json differs"):
        verify(replica)


def test_small_difference_requires_numerical_mode(replica):
    with (replica / "combined.csv").open(newline="") as f:
        value = float(next(csv.DictReader(f))["target_logit"])
    change(replica, "combined.csv", "target_logit", str(value + 1e-5))
    assert verify(replica)["result"].startswith("Numerical match")
    with pytest.raises(ValueError, match="byte-identical"):
        verify(replica, strict=True)


@pytest.mark.parametrize("filename,column,value", [
    ("combined.csv", "delta", "0.01"),
    ("combined.csv", "seed", "3"),
    ("combined.csv", "top_id", "999"),
    ("combined.csv", "max_no_change_error", "0.00011"),
    ("combined.csv", "kl_nats", "nan"),
    ("prompt_effects.csv", "activation", "0.000001"),
    ("paired_summary.csv", "lo", "-0.01"),
    ("unrelated.csv", "top_flips", "3"),
    ("candidates.csv", "pos_values", "[0]"),
    ("paraphrases/combined.csv", "prompt", "Different prompt"),
    ("paraphrases/summary.csv", "mean", "1.5"),
])
def test_rejects_changed_results(replica, filename, column, value):
    change(replica, filename, column, value)
    with pytest.raises(ValueError):
        verify(replica)


def test_missing_follow_up_requires_explicit_primary_only(replica):
    (replica / "paraphrases/summary.csv").unlink()
    with pytest.raises(FileNotFoundError):
        verify(replica)
    assert len(verify(replica, primary_only=True)["files"]) == 5
