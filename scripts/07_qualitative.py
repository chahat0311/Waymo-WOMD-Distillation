"""Qualitative figure: test scenes where distillation helped most / hurt most.
Shows map, agents, ego history, ground truth, and baseline vs distilled student predictions.
    python scripts/07_qualitative.py --arch mtr_lite --variant repr+traj
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from womd import config, metrics, model as Mdl  # noqa: E402
from womd.experiment import Bundle, ckpt_path  # noqa: E402

p = config.parser(__doc__)
p.add_argument("--arch", default="mtr_lite")
p.add_argument("--variant", default="repr+traj")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--n", type=int, default=6)
args = p.parse_args()
cfg = config.from_args(args)
B = Bundle(cfg)
catset = "+".join(B.used_cats)


def load(var):
    m = Mdl.build(cfg, len(B.used_cats), use_text=False, arch=args.arch, anchors=B.anchors() if args.arch == "mtr" else None)
    m.load_state_dict(torch.load(ckpt_path(cfg, "distill", catset, f"{args.arch}_{var}_s{args.seed}"), map_location="cpu"))
    return m.to(B.dev)


tb, lb = metrics.predict(load("baseline"), B.test)
td, ld = metrics.predict(load(args.variant), B.test)
a = B.arr_test
gt, fv = a["fut"][..., :2], a["fut_valid"]
last = np.array([np.where(v)[0][-1] for v in fv])
fde = lambda t: np.linalg.norm(t[np.arange(len(t)), :, last] - gt[np.arange(len(t)), last][:, None], axis=-1).min(1)  # noqa: E731
delta = fde(tb) - fde(td)                                     # >0: distillation helped
pick = list(np.argsort(-delta)[: args.n - 2]) + list(np.argsort(delta)[:2])

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, axes = plt.subplots(2, (len(pick) + 1) // 2, figsize=(4.2 * ((len(pick) + 1) // 2), 8.4), dpi=170)
for ax, i in zip(axes.flat, pick):
    pf, pm = a["poly_feat"][i], a["poly_mask"][i]
    for k in range(len(pf)):
        if pm[k].any():
            ax.plot(pf[k, pm[k], 0], pf[k, pm[k], 1], color="#d9d9d9", lw=0.8, zorder=1)
    for j in range(1, a["agents"].shape[1]):
        if a["agent_mask"][i, j]:
            h = a["agents"][i, j]; v = h[:, 8] > 0
            ax.plot(h[v, 0], h[v, 1], color="#9c9c9c", lw=1, zorder=2)
            ax.scatter(h[-1, 0], h[-1, 1], s=8, color="#9c9c9c", zorder=2)
    eh = a["agents"][i, 0]
    ax.plot(eh[:, 0], eh[:, 1], color="#1f1f1f", lw=2, zorder=3)
    for k in range(tb.shape[1]):
        ax.plot(tb[i, k, :last[i] + 1, 0], tb[i, k, :last[i] + 1, 1], color="#f47230", lw=1, alpha=0.35 + 0.6 * np.exp(lb[i, k]), zorder=4)
        ax.plot(td[i, k, :last[i] + 1, 0], td[i, k, :last[i] + 1, 1], color="#257de0", lw=1.3, alpha=0.35 + 0.6 * np.exp(ld[i, k]), zorder=5)
    ax.plot(gt[i, fv[i], 0], gt[i, fv[i], 1], color="#1f1f1f", lw=2, ls="--", zorder=6)
    allp = np.concatenate([gt[i, fv[i]], tb[i, :, last[i]], td[i, :, last[i]], eh[:, :2]])
    c, r = allp.mean(0), max(np.ptp(allp, 0).max() / 2 + 8, 20)
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{'helped' if delta[i] > 0 else 'hurt'}: ΔminFDE {delta[i]:+.2f} m", fontsize=9, loc="left")
from matplotlib.lines import Line2D  # noqa: E402
fig.legend([Line2D([], [], color="#1f1f1f", lw=2), Line2D([], [], color="#1f1f1f", lw=2, ls="--"),
            Line2D([], [], color="#f47230"), Line2D([], [], color="#257de0")],
           ["ego history", "ground truth", "baseline student", f"distilled student ({args.variant})"],
           loc="lower center", ncol=4, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.04, 1, 1))
out = os.path.join(cfg["paths"]["results"], f"fig_qualitative_{args.arch}_{args.variant}.png")
fig.savefig(out, bbox_inches="tight")
print("saved", out)
