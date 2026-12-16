"""Read-only reference check or comparison of a completed CPU run. Standard library only."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from dev import dev
from heldout import heldout


ROOT = Path(__file__).resolve().parent
REF = ROOT / "results"
KEY = ("feature", "pair_id", "label", "condition", "seed")
NUMERIC = (
    "activation", "strength", "perturbation_norm", "target_logit", "contrast_logit",
    "score", "delta", "kl_nats", "max_no_change_error",
)


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    indexed = {tuple(r[k] for k in KEY): r for r in rows}
    require(len(indexed) == len(rows) == 880, f"{path} needs 880 unique rows")
    return indexed


def compare_rows(folder, config):
    expected = read_rows(REF / "combined.csv")
    actual = read_rows(folder / "combined.csv")
    require(expected.keys() == actual.keys(), "Prompt, condition or seed mismatch")
    maxima = dict.fromkeys(NUMERIC, 0.0)
    changed = 0
    top_fields = {"top_token", "top_id", "top_changed"}
    metadata = next(iter(expected.values())).keys() - set(NUMERIC) - top_fields
    for key, r in actual.items():
        ref = expected[key]
        require(ref.keys() == r.keys(), "Column mismatch in combined.csv")
        for name in metadata:
            require(ref[name] == r[name], f"{key} differs in {name}")
        changed += any(ref[n] != r[n] for n in top_fields)
        for name in NUMERIC:
            value = float(r[name])
            require(math.isfinite(value), f"{key} has nonfinite {name}")
            maxima[name] = max(maxima[name], abs(value - float(ref[name])))
        require(0 <= float(r["max_no_change_error"]) <= config["atol"], f"{key} noop error")
    print(f"880 rows aligned. Top prediction fields differ on {changed} rows.")
    print("Maximum absolute differences from the reference")
    for name, value in maxima.items():
        print(f"  {name:22} {value:.8g}")


def main(folder):
    frozen = ROOT / "frozen.json"
    sha = digest(frozen)
    require(sha == (ROOT / "frozen.sha256").read_text().split()[0], "Frozen hash mismatch")
    config = json.loads(frozen.read_text())
    require(config["manifests"] == json.loads((ROOT / "checkpoints.json").read_text()),
            "Checkpoint manifest differs from freeze")
    prompts = dev() + heldout()
    require(len(prompts) == len(config["prompts"]) == 100, "Prompt count mismatch")
    for p, saved in zip(prompts, config["prompts"]):
        require(p.items() <= saved.items(), f"Prompt source differs at {p['pair_id']}")
    hashes = {}
    for line in (REF / "replicated.sha256").read_text().splitlines():
        checksum, name = line.split()
        require(digest(REF / name) == checksum, f"Reference file changed: {name}")
        hashes[name] = checksum
    require(len(hashes) == 5, "Expected five reference checksums")
    print("Frozen configuration, prompt sources and five reference CSVs verified.")
    runtime = json.loads((folder / "runtime.json").read_text())
    require(runtime["config_sha256"] == sha, "Run used a different configuration")
    require(runtime["rows"] == 880 and runtime["device"] == "cpu"
            and all(runtime[k] == config[k] for k in ("threads", "batch_size")),
            "Unexpected run size or CPU settings")
    selection = json.loads((folder / "selection.json").read_text())
    for feature, expected in config["settings"].items():
        found = selection[feature]
        require(found["latent"] == expected["latent"] and found["rule"] == expected["rule"]
                and abs(found["s"] - expected["s"]) < 0.001, f"Selection changed for {feature}")
        print(f"{feature} latent {found['latent']}, development s = {found['s']:.6f}")
    if folder.resolve() == REF:
        print("Reference only. No new model run was checked.")
        return
    compare_rows(folder, config)
    different = [name for name, checksum in hashes.items() if digest(folder / name) != checksum]
    require(not different, "Not byte-identical. Review these files: " + ", ".join(different))
    print("All five CSVs match the supplied reference byte for byte.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("folder", type=Path, nargs="?", help="specific replication directory")
    target.add_argument("--latest", action="store_true", help="check newest timestamped run")
    args = parser.parse_args()
    folder = args.folder or REF
    if args.latest:
        runs = [p for p in ROOT.glob("replication-????????-??????") if p.is_dir()]
        require(runs, "No timestamped run found. Run bash reproduce.sh first.")
        folder = max(runs)
    print(f"Checking {folder}")
    try:
        main(folder)
    except (OSError, KeyError, ValueError) as error:
        raise SystemExit(f"Cannot verify run: {error}") from error
