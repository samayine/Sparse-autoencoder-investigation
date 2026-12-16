import csv
import json
import numpy as np
from engine import torch, load, ROOT
from dev import dev

RULES = ("last", "boundary", "before_boundary")


def positions(ids, m):
    dot = m.to_single_token(".")
    j = ids.index(dot)
    return dict(last=len(ids) - 1, boundary=j, before_boundary=j - 1)


def prepare(row, m, rule):
    ids = m.to_tokens(row["prompt"])[0].tolist()
    assert 1 < len(ids) <= 64
    pos = (
        positions(ids, m)[rule]
        if row["label"] != "unrelated" or rule != "last"
        else len(ids) - 1
    )
    for k in ("target", "contrast"):
        token = m.to_single_token(row[k])
        assert m.to_tokens(row["prompt"] + row[k])[0].tolist() == ids + [token]
        row[k + "_id"] = token
    assert row["target_id"] != row["contrast_id"]
    row.update(
        position=pos,
        position_token=m.tokenizer.decode(ids[pos]),
        length=len(ids),
        token_ids=ids,
    )
    return row


def dump(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@torch.inference_mode()
def discover(m, sae, folder):
    entries = []
    chosen = {}
    for feat in ("negation", "uncertainty"):
        prompts = [r for r in dev() if r["feature"] == feat]
        z = []
        for row in prompts:
            tokens = m.to_tokens(row["prompt"])
            idx = list(positions(tokens[0].tolist(), m).values())
            h = m(tokens, stop_at_layer=8)[0, idx]
            z.append(sae.encode(h).numpy())
        z = np.stack(z)
        for k, rule in enumerate(RULES):
            a = z[::2, k, :]
            b = z[1::2, k, :]
            # Require at least 3 active positives and 3 silent negatives.
            # Rank by net paired wins, then binary selectivity and mean gap.
            candidates = []
            for j in np.where(
                ((a > 0).sum(0) >= 3) & ((b == 0).sum(0) >= 3) & (a.mean(0) > b.mean(0))
            )[0]:
                x, y = a[:, j], b[:, j]
                win = int((x > y).sum())
                loss = int((x < y).sum())
                candidates.append(
                    dict(
                        feature=feat,
                        rule=rule,
                        latent=int(j),
                        wins=win,
                        losses=loss,
                        net=win - loss,
                        pos_active=int((x > 0).sum()),
                        neg_active=int((y > 0).sum()),
                        gap=float((x - y).mean()),
                        s=float(np.median(x[x > 0])),
                        pos_values=json.dumps(x.tolist()),
                        neg_values=json.dumps(y.tolist()),
                    )
                )
            candidates.sort(
                key=lambda r: (
                    -r["net"],
                    r["neg_active"] - r["pos_active"],
                    -r["gap"],
                    r["latent"],
                )
            )
            print(
                feat,
                rule,
                len(candidates),
                [
                    (
                        r["latent"],
                        r["net"],
                        r["pos_active"],
                        r["neg_active"],
                        round(r["gap"], 3),
                    )
                    for r in candidates[:6]
                ],
                flush=True,
            )
            for r in candidates:
                if (
                    feat not in chosen
                    and r["net"] >= 5
                    and r["latent"] not in [c["latent"] for c in chosen.values()]
                ):
                    chosen[feat] = {t: r[t] for t in ("rule", "latent", "s")}
                    print("selected", r, flush=True)
            entries.extend(candidates)
    dump(folder / "candidates.csv", entries)
    assert len(chosen) == 2, "No qualified candidates. Stay in development."
    (folder / "selection.json").write_text(json.dumps(chosen, indent=2))
    return chosen


if __name__ == "__main__":
    m, sae = load()
    chosen = discover(m, sae, ROOT)
    for r in dev():
        prepare(r, m, chosen[r["feature"]]["rule"])
