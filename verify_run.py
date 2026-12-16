"""Check the reference files or compare a CPU replication with the published data."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from dev import dev
from heldout import heldout
from paraphrases import read_plan
from wording import wording_plan

ROOT = Path(__file__).resolve().parent
REF = ROOT / "results"
PRIMARY = ("combined.csv", "candidates.csv", "paired_summary.csv", "prompt_effects.csv", "unrelated.csv")
SUPPLEMENT = ("paraphrases/combined.csv", "paraphrases/summary.csv")
KEYS = {
    "combined.csv": ("feature", "pair_id", "family", "label", "condition", "seed"),
    "candidates.csv": ("feature", "rule", "latent"),
    "paired_summary.csv": ("feature", "family", "label", "metric"),
    "prompt_effects.csv": ("feature", "pair_id", "label"),
    "unrelated.csv": ("feature", "condition"),
    "summary.csv": ("feature", "contrast", "metric"),
}
# Cross-machine reporting limits, independent of the experimental hook tolerance.
LIMITS = {
    "activation": 1e-4, "strength": 1e-4, "perturbation_norm": 1e-4,
    "gap": 1e-4, "s": 1e-4, "pos_values": 1e-4, "neg_values": 1e-4,
    "target_logit": 2.5e-4, "contrast_logit": 2.5e-4, "score": 2.5e-4,
    "delta": 2.5e-4, "mean_abs_delta": 2.5e-4, "max_no_change_error": 1e-4,
    "kl_nats": 5e-6, "kl_mean": 5e-6, "kl_max": 5e-6,
    "mean": 5e-4, "lo": 5e-4, "hi": 5e-4,
}
for edit in ("ablate", "steer", "double"):
    for suffix in ("", "_control", "_net", "_abs", "_control_abs"):
        LIMITS[edit + suffix] = 5e-4


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    keys = KEYS[path.name]
    indexed = {tuple(r[k] for k in keys): r for r in rows}
    require(len(indexed) == len(rows) > 0, f"Missing or duplicate rows in {path}")
    require(len(reader.fieldnames) == len(set(reader.fieldnames)), f"Duplicate columns in {path}")
    return indexed


def compare_csv(reference, actual, atol):
    expected, observed = read_rows(reference), read_rows(actual)
    name = reference.name
    require(expected.keys() == observed.keys(), f"{name} row identifiers differ")
    if name == "candidates.csv":
        require(list(expected) == list(observed), "Candidate ranking differs")
    maxima = {}
    for key, ref in expected.items():
        row = observed[key]
        require(row.keys() == ref.keys(), f"{name} columns differ")
        if "max_no_change_error" in row:
            require(0 <= float(row["max_no_change_error"]) <= atol, f"{key} no-change error")
        if "lo" in row:
            for item in (row, ref):
                require(float(item["lo"]) <= float(item["hi"]), f"{key} reversed interval")
            require((float(row["lo"]) > 0, float(row["hi"]) < 0)
                    == (float(ref["lo"]) > 0, float(ref["hi"]) < 0),
                    f"{key} interval changed relative to zero")
        for col, saved in ref.items():
            value = row[col]
            if col not in LIMITS:
                require(value == saved, f"{name} {key} differs in {col}")
                continue
            if col in ("pos_values", "neg_values"):
                pairs = zip(json.loads(saved), json.loads(value), strict=True)
            else:
                pairs = [(float(saved), float(value))]
            for x, y in pairs:
                error = abs(x - y)
                require(math.isfinite(error) and error <= LIMITS[col],
                        f"{name} {key} {col} difference {error:.8g} exceeds {LIMITS[col]}")
                if col in ("activation", "pos_values", "neg_values"):
                    require((x > 0) == (y > 0) and y >= 0, f"{key} changed activation status")
                if col == "score":
                    require((x > 0, x < 0) == (y > 0, y < 0), f"{key} preference changed")
                maxima[col] = max(maxima.get(col, 0), error)
    return {"rows": len(expected), "max_abs_diff": maxima}


def check_reference(primary_only=False):
    raw = (ROOT / "frozen.json").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    require(sha == (ROOT / "frozen.sha256").read_text().split()[0], "Frozen hash mismatch")
    config = json.loads(raw)
    require(config["manifests"] == json.loads((ROOT / "checkpoints.json").read_text()),
            "Checkpoint manifest differs from freeze")
    prompts = dev() + heldout()
    require(len(prompts) == len(config["prompts"]) == 100, "Prompt count mismatch")
    for prompt, saved in zip(prompts, config["prompts"]):
        require(prompt.items() <= saved.items(), f"Prompt source differs at {prompt['pair_id']}")
    require(json.loads((ROOT / "selection.json").read_text()) == config["settings"],
            "Development selection differs from the frozen settings")
    require(digest(ROOT / "candidates.csv") == digest(REF / "candidates.csv"),
            "Development candidate log differs from the reference")
    manifests = [(REF, PRIMARY)]
    plan_sha = None
    if not primary_only:
        plan, plan_sha = read_plan(config, sha)
        source = wording_plan(sha)
        prompts = source.pop("prompts")
        require(source.items() <= plan.items(), "Wording study design differs from the freeze")
        for prompt, saved in zip(prompts, plan["prompts"], strict=True):
            require(prompt.items() <= saved.items(), f"Wording source differs at {prompt['pair_id']}")
        manifests.append((REF / "paraphrases", ("combined.csv", "summary.csv")))
    for directory, files in manifests:
        checks = {}
        for line in (directory / "replicated.sha256").read_text().splitlines():
            checksum, name = line.split()
            checks[name] = checksum
        require(set(checks) == set(files), f"Incomplete checksum list in {directory}")
        for name, checksum in checks.items():
            require(digest(directory / name) == checksum, f"Reference file changed: {directory / name}")
    return config, sha, plan_sha


def check_runtime(folder, config, sha, plan_sha=None):
    runtime = json.loads((folder / "runtime.json").read_text())
    require(runtime["config_sha256"] == sha, "Run used a different configuration")
    if plan_sha is not None:
        require(runtime["plan_sha256"] == plan_sha, "Different paraphrase plan")
    require(runtime["rows"] == (840 if plan_sha else 880) and runtime["device"] == "cpu"
            and all(runtime[k] == config[k] for k in ("threads", "batch_size")),
            "Unexpected run size or CPU settings")
    return runtime


def verify(folder, strict=False, primary_only=False):
    config, sha, plan_sha = check_reference(primary_only)
    source = folder / "source"
    rebuilt = {}
    if source.is_dir():
        plans = ("frozen",) if primary_only else ("frozen", "paraphrases")
        for name in plans:
            for ext in ("json", "sha256"):
                path = f"{name}.{ext}"
                require(digest(source / path) == digest(ROOT / path),
                        f"Rebuilt {path} differs. Use the default reproduction command "
                        "to evaluate the published settings on a different CPU.")
            rebuilt[name] = digest(source / f"{name}.json")
        for name in ("selection.json", "candidates.csv"):
            require(digest(source / name) == digest(folder / name),
                    f"Development search changed after freezing: {name}")
        print("Rebuilt plans match the published settings and development selection is stable.")
    runtime = check_runtime(folder, config, sha)
    selection = json.loads((folder / "selection.json").read_text())
    require(selection.keys() == config["settings"].keys(), "Feature set differs")
    for feature, expected in config["settings"].items():
        found = selection[feature]
        require(found["latent"] == expected["latent"] and found["rule"] == expected["rule"]
                and abs(found["s"] - expected["s"]) <= LIMITS["s"],
                f"Selection changed for {feature}")
    files = PRIMARY
    if not primary_only:
        check_runtime(folder / "paraphrases", config, sha, plan_sha)
        files += SUPPLEMENT
    if folder.resolve() == REF:
        print("Reference checks passed for the frozen inputs and saved CSVs.")
        return
    comparison = {}
    for name in files:
        ref, current = REF / name, folder / name
        stats = compare_csv(ref, current, config["atol"])
        stats["byte_identical"] = digest(ref) == digest(current)
        comparison[name] = stats
        if name.endswith("combined.csv"):
            print(f"{name} — {stats['rows']} rows aligned, all top predictions match")
            for col, value in stats["max_abs_diff"].items():
                print(f"  {col:22} max absolute difference {value:.8g}")
    exact = all(stats["byte_identical"] for stats in comparison.values())
    require(exact or not strict, "Strict comparison requires byte-identical CSVs")
    result = "Exact CSV match" if exact else "Numerical match within documented limits"
    print(f"{result} ({len(files)} files)")
    report = dict(config_sha256=sha, result=result, files=comparison, runtime=runtime)
    if rebuilt:
        report["rebuilt_plans"] = rebuilt
    report["identical_figures"] = {
        name: (folder / name).is_file() and digest(folder / name) == digest(REF / name)
        for name in ("negation.png", "uncertainty.png")
    }
    if plan_sha:
        report["paraphrase_runtime"] = json.loads((folder / "paraphrases/runtime.json").read_text())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("folder", type=Path, nargs="?", help="specific replication directory")
    target.add_argument("--latest", action="store_true", help="check newest timestamped run")
    parser.add_argument("--strict", action="store_true", help="require byte-identical CSVs")
    parser.add_argument("--primary-only", action="store_true", help="compare the original experiment only")
    parser.add_argument("--report", type=Path, help="save comparison and runtime to a new JSON file")
    args = parser.parse_args()
    folder = args.folder or REF
    if args.latest:
        runs = [p for p in ROOT.glob("replication-????????-??????") if p.is_dir()]
        if not runs:
            parser.error("No timestamped run found. Run bash reproduce.sh first.")
        folder = max(runs)
    print(f"Checking {folder}")
    try:
        report = verify(folder, strict=args.strict, primary_only=args.primary_only)
        if args.report:
            require(report is not None, "Specify a replication directory for --report")
            with args.report.open("x") as f:
                json.dump(report, f, indent=2)
                f.write("\n")
    except (OSError, KeyError, ValueError, TypeError, csv.Error) as error:
        raise SystemExit(f"Verification failed: {error}") from error
