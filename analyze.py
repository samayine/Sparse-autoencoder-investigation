"""Compute intact-pair intervals and export figures from combined.csv."""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
TREAT = ["ablate", "steer", "double"]
COLORS = ["#00786d", "#a94224"]
NAMES = {"negation": "Negation", "uncertainty": "Uncertainty"}


def analyze(out):
    config = json.loads((ROOT / "frozen.json").read_text())
    data = pd.read_csv(out / "combined.csv", keep_default_na=False)
    assert len(data) == 880 and data.max_no_change_error.max() <= config["atol"]
    assert (
        np.isfinite(
            data[["score", "activation", "kl_nats", "delta", "perturbation_norm"]]
        )
        .all()
        .all()
    )
    assert not data.duplicated(
        ["feature", "pair_id", "label", "condition", "seed"]
    ).any()
    test = data[data.split == "test"]
    assert (
        data[data.split != "dev"].groupby(["feature", "pair_id", "label"]).size() == 14
    ).all()
    assert len(data[data.split == "dev"]) == 40
    for c in TREAT:
        keys = ["feature", "pair_id", "label"]
        norms = data[data.condition == c].set_index(keys).perturbation_norm
        ctl = data[data.condition == c + "_random"]
        assert ctl.groupby(keys).size().eq(3).all()
        assert np.allclose(
            ctl.perturbation_norm, norms.reindex(ctl.set_index(keys).index), atol=1e-5
        )
    unrelated = data[data.split == "unrelated"]
    u = unrelated.groupby(["feature", "condition"]).agg(
        n=("delta", "size"),
        top_flips=("top_changed", "sum"),
        flip_rate=("top_changed", "mean"),
        kl_mean=("kl_nats", "mean"),
        kl_max=("kl_nats", "max"),
        mean_abs_delta=("delta", lambda x: x.abs().mean()),
    )
    u.to_csv(out / "unrelated.csv")
    rng = np.random.default_rng(config["bootstrap_seed"])
    stats = []
    scored = []
    for feat, g in test.groupby("feature"):
        idx = ["pair_id", "family", "label"]
        wide = (
            g[g.condition == "baseline"]
            .set_index(idx)[["activation", "score", "prompt", "target", "contrast"]]
            .copy()
        )
        wide["active"] = (wide.activation > 0).astype(float)
        wide["prefers_target"] = (wide.score > 0).astype(float)
        wide["aligned"] = np.where(
            wide.index.get_level_values("label") == "positive",
            wide.score > 0,
            wide.score < 0,
        ).astype(float)
        for c in TREAT:
            wide[c] = g[g.condition == c].set_index(idx).delta
            wide[c + "_control"] = (
                g[g.condition == c + "_random"].groupby(idx).delta.mean()
            )
            wide[c + "_net"] = wide[c] - wide[c + "_control"]
            wide[c + "_abs"] = wide[c].abs()
            wide[c + "_control_abs"] = (
                g[g.condition == c + "_random"]
                .assign(mag=lambda t: t.delta.abs())
                .groupby(idx)
                .mag.mean()
            )
        wide = wide.reset_index().sort_values(["pair_id", "label"])
        wide["feature"] = feat
        scored.append(wide)
        fields = list(wide.select_dtypes("number").columns)
        for family in ["all"] + sorted(wide.family.unique()):
            t = wide if family == "all" else wide[wide.family == family]
            pos = t[t.label == "positive"].set_index("pair_id")[fields]
            neg = t[t.label == "negative"].set_index("pair_id")[fields]
            assert pos.index.equals(neg.index) and len(pos) in (5, 10)
            # One index matrix per stratum for both signs and all treatments.
            draw = rng.integers(0, len(pos), (config["resamples"], len(pos)))
            for label, arr in [
                ("positive", pos),
                ("negative", neg),
                ("pos_minus_neg", pos - neg),
            ]:
                v = arr.to_numpy()
                avg = v.mean(0)
                low, high = np.quantile(v[draw].mean(1), [0.025, 0.975], axis=0)
                for name, x, l, h in zip(fields, avg, low, high):
                    stats.append(
                        dict(
                            feature=feat,
                            family=family,
                            label=label,
                            pairs=len(pos),
                            metric=name,
                            mean=x,
                            lo=l,
                            hi=h,
                        )
                    )
    pairs = pd.concat(scored, ignore_index=True)
    pairs.to_csv(out / "prompt_effects.csv", index=False)
    table = pd.DataFrame(stats)
    table.to_csv(out / "paired_summary.csv", index=False)
    figures(pairs, table, config, out)


def figures(pairs, table, config, out):
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": "#15324a",
            "axes.edgecolor": "#c7d3db",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": "#3e5669",
            "ytick.color": "#3e5669",
        }
    )
    for feat, g in pairs.groupby("feature"):
        fig, axes = plt.subplots(
            1, 2, figsize=(10.8, 3.1), gridspec_kw={"width_ratios": [1, 1.2]}
        )
        ax = axes[0]
        for i, label in enumerate(["positive", "negative"]):
            t = g[g.label == label]
            ax.scatter(
                np.arange(1, 11) + (i - 0.5) * 0.18,
                t.activation,
                color=COLORS[i],
                label=label.title(),
                s=32,
                marker=["o", "s"][i],
                zorder=4,
            )
        ax.axvline(5.5, c="#92a5b3", lw=1, ls="--")
        ax.set_xticks(range(1, 11))
        ax.set_title(
            "Activation by held-out pair", loc="left", fontweight="bold", pad=12
        )
        ax.set_xlabel(
            "1–5   "
            + g.family.iloc[0]
            + "                 6–10   "
            + g.family.iloc[-1],
            labelpad=9,
        )
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(
            -0.07 * max(1, g.activation.max()), max(1, g.activation.max()) * 1.25
        )
        ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=9)
        ax = axes[1]
        ax.axvline(0, c="#93a5b1", lw=1)
        for i, label in enumerate(["positive", "negative"]):
            t = (
                table[
                    (table.feature == feat)
                    & (table.family == "all")
                    & (table.label == label)
                ]
                .set_index("metric")
                .loc[[c + "_net" for c in TREAT]]
            )
            y = np.array([2, 1, 0]) + 0.12 * (1 - 2 * i)
            x = t["mean"].to_numpy()
            ax.errorbar(
                x,
                y,
                xerr=[np.maximum(0, x - t.lo), np.maximum(0, t.hi - x)],
                color=COLORS[i],
                fmt=["o", "s"][i],
                capsize=3,
                lw=1.7,
            )
        ax.set_yticks([2, 1, 0], ["Ablate", "Steer s", "Steer 2s"])
        ax.set_ylim(-0.5, 2.55)
        ax.set_title(
            "Effect beyond random controls", loc="left", fontweight="bold", pad=12
        )
        ax.set_xlabel("Mean difference in logit shifts · 95% interval", labelpad=9)
        ax.grid(axis="x", alpha=0.2)
        fig.tight_layout(pad=0.8, w_pad=2)
        fig.savefig(out / (feat + ".png"), dpi=210)
        plt.close(fig)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--out", default="replication")
    analyze(ROOT / arg.parse_args().out)
