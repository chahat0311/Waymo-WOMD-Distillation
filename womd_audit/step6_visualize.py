"""Step 6: figures + summary for the Phase 1 audit.
  results/fig_embedding_map.png     UMAP (t-SNE if umap-learn is missing) of intention and all-text
                                    embeddings, coloured by the ego's actual future maneuver
  results/fig_probe_f1.png          macro-F1 per input with 95% CIs (step 4)
  results/fig_complementarity.png   F1(joint) - F1(motion) per text source with 95% CIs (step 5)
  results/PHASE1_SUMMARY.md         all tables in one file
"""
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config as C  # noqa: E402

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
CLASS_COLORS = ["#257de0", "#f47230", "#00b894", "#8e5cd9"]          # straight, left, right, stop


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def embed_2d(x):
    try:
        import umap
        return umap.UMAP(n_neighbors=30, min_dist=0.2, random_state=C.SEED).fit_transform(x), "UMAP"
    except ImportError:
        from sklearn.manifold import TSNE
        return TSNE(perplexity=30, init="pca", random_state=C.SEED).fit_transform(x), "t-SNE"


# ---------------------------------------------------------------- embedding map
e = np.load(os.path.join(C.EMBEDDINGS, "validation_interactive.npz"))
f = np.load(os.path.join(C.FEATURES, "validation_interactive.npz"))
y = f["maneuver"]
rng = np.random.RandomState(C.SEED)
keep = rng.permutation(len(y))[:5000]
ii = C.CATEGORIES.index("intention")
panels = [("intention answer", e["emb"][keep, ii].astype(np.float32), e["mask"][keep, ii]),
          ("all Q&A text", e["all_text"][keep].astype(np.float32), np.ones(len(keep), bool))]
fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=180)
for ax, (title, x, m) in zip(axes, panels):
    xy, method = embed_2d(x[m])
    lab = y[keep][m]
    for k, name in enumerate(C.MANEUVERS):
        s = lab == k
        ax.scatter(xy[s, 0], xy[s, 1], s=5, color=CLASS_COLORS[k], alpha=0.6, linewidths=0,
                   label=f"{name} (n={s.sum()})")
    ax.set_title(f"{method} of {title} embeddings", fontsize=10, color=INK, loc="left")
    ax.set_xticks([]); ax.set_yticks([]); style(ax)
axes[1].legend(frameon=False, fontsize=8, markerscale=3, loc="best", title="actual future maneuver", title_fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(C.RESULTS, "fig_embedding_map.png"), bbox_inches="tight")
plt.close(fig)


# ---------------------------------------------------------------- probe F1
def dotplot(df, label, val, lo, hi, color_fn, title, xlabel, path, ref=None):
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(df) + 1.2), dpi=180)
    yy = np.arange(len(df))[::-1]
    err = np.vstack([df[val] - df[lo], df[hi] - df[val]]) if lo in df else None
    ax.errorbar(df[val], yy, xerr=err, fmt="none", ecolor=MUTED, elinewidth=1.2, capsize=3, zorder=2)
    ax.scatter(df[val], yy, s=60, c=[color_fn(n) for n in df[label]], edgecolors="white", linewidths=2, zorder=3)
    for yi, v in zip(yy, df[val]):
        ax.text(v, yi + 0.28, f"{v:.3f}", fontsize=7.5, color=INK, ha="center")
    if ref is not None:
        ax.axvline(ref, color=MUTED, lw=1, ls="--")
    ax.set_ylim(-0.6, len(df) - 0.2)                     # headroom for the top value label
    ax.set_yticks(yy, df[label], fontsize=8.5, color=INK)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=10)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True); style(ax)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


summary = ["# Phase 1 — representation audit\n",
           "_Train: WOMD-R `training`; test: WOMD-R `validation_interactive`. Label: ego maneuver over the "
           "observed future (straight / left / right / stop)._\n"]
p = os.path.join(C.RESULTS, "probe_results.csv")
if os.path.exists(p):
    pr = pd.read_csv(p)
    base = pr[pr.input == "baseline: majority class"]["macro_F1"].iloc[0]
    d = pr[pr.input != "baseline: majority class"]
    col = lambda n: "#9c9c9c" if n.startswith("control") else ("#1f1f1f" if n.startswith("history") else "#257de0")  # noqa: E731
    dotplot(d, "input", "macro_F1", "F1_lo", "F1_hi", col, "Which inputs predict the ego's future maneuver?",
            "macro-F1 on test (95% bootstrap CI); dashed = majority class", os.path.join(C.RESULTS, "fig_probe_f1.png"), ref=base)
    summary += ["\n## Step 4 — probing classifiers\n", pr.round(3).to_markdown(index=False), "\n"]
p = os.path.join(C.RESULTS, "complementarity.csv")
if os.path.exists(p):
    cp = pd.read_csv(p)
    lin = cp[cp.model == "linear"].reset_index(drop=True)
    col = lambda n: "#9c9c9c" if n.startswith("control") else "#00b894"  # noqa: E731
    dotplot(lin, "text", "gap_joint_minus_motion", "gap_lo", "gap_hi", col,
            "Does language add information beyond motion history?",
            "F1(motion + text) − F1(motion), linear probe (95% paired bootstrap CI)",
            os.path.join(C.RESULTS, "fig_complementarity.png"), ref=0.0)
    summary += ["\n## Step 5 — complementarity\n", cp.round(3).to_markdown(index=False), "\n"]
    pc = os.path.join(C.RESULTS, "complementarity_per_class.csv")
    if os.path.exists(pc):
        summary += ["\nPer-class F1:\n", pd.read_csv(pc).round(3).to_markdown(index=False), "\n"]
with open(os.path.join(C.RESULTS, "PHASE1_SUMMARY.md"), "w") as fh:
    fh.write("\n".join(summary))
print("\n".join(summary))
print("figures:", sorted(x for x in os.listdir(C.RESULTS) if x.startswith("fig_")))
