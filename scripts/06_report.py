"""Collect every results CSV into results/REPORT.md plus presentation-ready figures (results/fig_*.png).
Paired bootstrap CIs are computed per scene (seed-averaged), so small differences can be judged."""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from womd import config  # noqa: E402
from womd.data import MANEUVERS  # noqa: E402

args = config.parser(__doc__).parse_args()
cfg = config.from_args(args)
R = cfg["paths"]["results"]
KEY = "test_minFDE6@8s"
SHOW = ["test_minADE6", "test_minFDE6@3s", "test_minFDE6@8s", "test_MR6womd@8s", "test_MR6@2m", "test_FDE1@8s"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C_MAIN, C_LEAK, C_FIX, C_REF = "#257de0", "#f47230", "#00b894", "#9c9c9c"
out = ["# Results\n", "_Ego-only metrics on our WOMD-R test split (half of validation_interactive, by sid hash). "
       "Not leaderboard-comparable. mean ± std over seeds._\n"]


def fmt(g, cols):
    m, s = g[cols].mean(), g[cols].std().fillna(0)
    return {c.replace("test_", ""): f"{m[c]:.3f} ± {s[c]:.3f}" for c in cols}


def per_scene(pattern):
    """Seed-averaged per-scene minFDE@8s for runs matching a filename glob."""
    fs = sorted(glob.glob(os.path.join(R, "per_scene", pattern)))
    if not fs:
        return None, None
    arr = [np.load(f) for f in fs]
    return np.nanmean([a["minFDE6_at_8s"] for a in arr], 0), arr[0]["maneuver"]


def boot_diff(a, b, n=2000, seed=0):
    ok = ~np.isnan(a) & ~np.isnan(b)
    d = a[ok] - b[ok]
    rs = np.random.RandomState(seed)
    bs = d[rs.randint(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def dotplot(labels, means, stds, colors, title, xlabel, path, ref=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 0.48 * len(labels) + 1.3), dpi=200)
    y = np.arange(len(labels))[::-1]
    # dot + interval (not bars): the axis is zoomed to the data, which bars would exaggerate
    ax.errorbar(means, y, xerr=stds, fmt="none", ecolor=MUTED, elinewidth=1.2, capsize=3, zorder=2)
    ax.scatter(means, y, s=70, c=colors, edgecolors="white", linewidths=2, zorder=3)
    lo = min(m - s for m, s in zip(means, stds))
    hi = max(m + s for m, s in zip(means, stds))
    pad = (hi - lo) * 0.25 + 1e-3
    ax.set_xlim(max(0, lo - pad), hi + pad)
    for yi, m, s in zip(y, means, stds):
        ax.text(m + s + pad * 0.08, yi, f"{m:.3f}", va="center", fontsize=8, color=INK)
    if ref is not None:
        ax.axvline(ref, color=MUTED, lw=1, ls="--")
    ax.set_yticks(y, labels, fontsize=9, color=INK)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- audit
p = os.path.join(R, "audit_probes.csv")
if os.path.exists(p):
    df = pd.read_csv(p)
    out += ["\n## Audit 1 — what does each text category reveal about the future?\n",
            "Linear probes trained on `training`, scored on test. Lower position error / higher F1 = more future information.\n",
            df.round(3).to_markdown(index=False), "\n"]
p = os.path.join(R, "audit_derivability.csv")
if os.path.exists(p):
    out += ["\n## Audit 2 — how much of each text category is already implied by motion history?\n",
            "Cosine(ridge prediction from motion, gold embedding) vs a predict-the-mean baseline.\n",
            pd.read_csv(p).round(3).to_markdown(index=False), "\n"]
for p in sorted(glob.glob(os.path.join(R, "language_quality_*.csv"))):
    out += [f"\n## Train/test language mismatch (`{os.path.basename(p)}`)\n",
            "Mean cosine to gold text. A large train_insample − test gap is the stacking-leak signature; "
            "train_oof should sit close to test.\n", pd.read_csv(p).round(3).to_markdown(index=False), "\n"]

# ---------------------------------------------------------------- ladder
p = os.path.join(R, "ladder.csv")
if os.path.exists(p):
    df = pd.read_csv(p)
    order = ["motion_only", "gold_gold", "gold_gen", "insample_gen", "oof_gen", "shuffled"]
    colors = {"motion_only": C_REF, "gold_gold": C_MAIN, "gold_gen": C_MAIN, "insample_gen": C_LEAK,
              "oof_gen": C_FIX, "shuffled": C_REF}
    out.append("\n## Experiment A — language-source ladder (stacking leak)\n")
    for (cats, gen, arch), g in df.groupby(["cats", "generator", "arch"]):
        rows = []
        for c in order:
            gc = g[g.cond == c]
            if len(gc):
                rows.append(dict(condition=c, n_seeds=len(gc), **fmt(gc, [s for s in SHOW if s in gc])))
        out += [f"\n### {arch} | text={cats} | generator={gen}\n", pd.DataFrame(rows).to_markdown(index=False), "\n"]
        # paired per-scene CIs
        base, _ = per_scene(f"ladder_{cats}_{arch}_motion_only_s*.npz")
        suf = "" if gen == "mlp" else f"_{gen}"
        ins, _ = per_scene(f"ladder_{cats}_{arch}_insample_gen{suf}_s*.npz")
        oof, _ = per_scene(f"ladder_{cats}_{arch}_oof_gen{suf}_s*.npz")
        lines = []
        for name, a, b in [("insample_gen − oof_gen", ins, oof), ("oof_gen − motion_only", oof, base),
                           ("insample_gen − motion_only", ins, base)]:
            if a is not None and b is not None:
                m, lo, hi = boot_diff(a, b)
                lines.append(f"- {name}: Δ minFDE6@8s = {m:+.3f} m (95% CI {lo:+.3f} … {hi:+.3f})")
        if lines:
            out += ["Paired per-scene bootstrap (negative = first is better):\n"] + lines + ["\n"]
        present = [c for c in order if (g.cond == c).any()]
        ms = [g[g.cond == c][KEY].mean() for c in present]
        ss = [g[g.cond == c][KEY].std() if (g.cond == c).sum() > 1 else 0 for c in present]
        dotplot(present, ms, ss, [colors[c] for c in present],
             f"Training-time language source ({arch})", "test minFDE6 @ 8 s (m)  — lower is better",
             os.path.join(R, f"fig_ladder_{arch}_{gen}.png"),
             ref=g[g.cond == "motion_only"][KEY].mean() if "motion_only" in present else None)

# ---------------------------------------------------------------- category ablation (gold-text teacher)
p = os.path.join(R, "ladder.csv")
if os.path.exists(p):
    df = pd.read_csv(p)
    g = df[(df.cond == "gold_gold") & (df.arch == "mtr_lite")].drop_duplicates(["cats", "seed"])
    base = df[(df.cond == "motion_only") & (df.arch == "mtr_lite")][KEY].mean()
    if g.cats.nunique() > 1:
        rows = []
        for cats, gc in g.groupby("cats"):
            rows.append(dict(text_categories=cats, n_seeds=len(gc), minFDE6_8s=gc[KEY].mean(),
                             std=gc[KEY].std(), gain_vs_motion_only_m=base - gc[KEY].mean()))
        t = pd.DataFrame(rows).sort_values("minFDE6_8s")
        out += ["\n## Phase 4 — which Q&A category carries the signal? (gold-text teacher, mtr_lite)\n",
                f"_motion-only reference: {base:.3f} m. Larger gain = more useful (and, for future-derived categories, more privileged)._\n",
                t.round(3).to_markdown(index=False), "\n"]

# ---------------------------------------------------------------- distillation
p = os.path.join(R, "distill.csv")
if os.path.exists(p):
    df = pd.read_csv(p)
    out.append("\n## Experiment B — distilling language into a text-free student\n")
    for (cats, arch), g in df.groupby(["cats", "arch"]):
        t = g[g.variant == "teacher(gold text)"][KEY].mean()
        b = g[g.variant == "baseline"][KEY].mean()
        rows = []
        for v in ["teacher(gold text)", "baseline", "repr", "traj", "repr+traj"]:
            gv = g[g.variant == v]
            if not len(gv):
                continue
            r = dict(variant=v, n_seeds=len(gv), **fmt(gv, [s for s in SHOW if s in gv]))
            if v not in ("teacher(gold text)", "baseline") and b - t > 1e-9:
                r["gap_recovered_%"] = f"{100 * (b - gv[KEY].mean()) / (b - t):.1f}"
            rows.append(r)
        out += [f"\n### {arch} | teacher text={cats}\n",
                "_Teacher uses gold text that is partly derived from the future: an upper bound, not a deployable model._\n",
                pd.DataFrame(rows).to_markdown(index=False), "\n"]
        base, man = per_scene(f"distill_{cats}_{arch}_baseline_s*.npz")
        lines, mrows = [], []
        for v in ["repr", "traj", "repr+traj"]:
            a, _ = per_scene(f"distill_{cats}_{arch}_{v}_s*.npz")
            if a is not None and base is not None:
                m, lo, hi = boot_diff(a, base)
                lines.append(f"- {v} − baseline: Δ minFDE6@8s = {m:+.3f} m (95% CI {lo:+.3f} … {hi:+.3f})")
        if lines:
            out += ["Paired per-scene bootstrap (negative = distillation helps):\n"] + lines + ["\n"]
        for v in ["teacher", "baseline", "repr", "traj", "repr+traj"]:
            a, man = per_scene(f"distill_{cats}_{arch}_{v}_s*.npz" if v != "teacher" else f"distill_{cats}_{arch}_teacher.npz")
            if a is None:
                continue
            row = {"variant": v}
            for k, name in enumerate(MANEUVERS):
                sel = man == k
                row[f"{name} (n={sel.sum()})"] = f"{np.nanmean(a[sel]):.2f}" if sel.any() else "–"
            mrows.append(row)
        if mrows:
            out += ["Per-maneuver minFDE6@8s:\n", pd.DataFrame(mrows).to_markdown(index=False), "\n"]
        vs = [v for v in ["teacher(gold text)", "baseline", "repr", "traj", "repr+traj"] if (g.variant == v).any()]
        cmap = {"teacher(gold text)": C_REF, "baseline": C_REF, "repr": C_MAIN, "traj": C_MAIN, "repr+traj": C_FIX}
        dotplot(vs, [g[g.variant == v][KEY].mean() for v in vs],
             [g[g.variant == v][KEY].std() if (g.variant == v).sum() > 1 else 0 for v in vs],
             [cmap[v] for v in vs], f"Text-free students vs language teacher ({arch})",
             "test minFDE6 @ 8 s (m)  — lower is better", os.path.join(R, f"fig_distill_{arch}.png"), ref=b)

with open(os.path.join(R, "REPORT.md"), "w") as f:
    f.write("\n".join(out))
print("\n".join(out))
print("figures:", sorted(glob.glob(os.path.join(R, "fig_*.png"))))
