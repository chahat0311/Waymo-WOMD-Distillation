"""Export the demo scenes for the presentation video (run where the checkpoints live).

Loads the language-aware teacher, the motion-only baseline student and the best distilled student,
predicts on the TEST split, ranks scenes by how clearly the distilled student beats the baseline
(while staying close to the teacher), and writes everything the renderer needs to one JSON file:
map polylines, nearby agents, ego history, ground truth, 6 modes + probabilities per model,
per-scene errors, the scene's WOMD-R Q&A text, and the aggregate test metrics from distill.csv.

    python scripts/08_export_demo.py                       # arch/variant picked from results/distill.csv
    python scripts/08_export_demo.py --arch mtr_lite --variant repr+traj --n 8
Then:  python demo/render_video.py results/demo/demo_scenes.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from womd import config, metrics, model as Mdl  # noqa: E402
from womd.data import MANEUVERS, maneuver_labels  # noqa: E402
from womd.experiment import Bundle, ckpt_path  # noqa: E402
from womd.text import split_categories  # noqa: E402

p = config.parser(__doc__)
p.add_argument("--arch", default="auto", help="auto = arch whose best student has the lowest test minFDE6@8s")
p.add_argument("--variant", default="auto", help="auto = best distilled variant for that arch")
p.add_argument("--seed", type=int, default=0, help="checkpoint seed used for the trajectories")
p.add_argument("--n", type=int, default=6, help="number of ranked candidate scenes to export")
p.add_argument("--out", default=None)
args = p.parse_args()
cfg = config.from_args(args)
R = cfg["paths"]["results"]

# ------------------------------------------------------------------ pick arch / variant from results
df = pd.read_csv(os.path.join(R, "distill.csv"))
M8 = "test_minFDE6@8s"
studs = df[~df["variant"].isin(["baseline", "teacher(gold text)"])]
means = studs.groupby(["arch", "variant"])[M8].mean().reset_index()
arch = args.arch if args.arch != "auto" else means.sort_values(M8).iloc[0]["arch"]
variant = args.variant if args.variant != "auto" else means[means.arch == arch].sort_values(M8).iloc[0]["variant"]
print(f"arch={arch} variant={variant} seed={args.seed}")

B = Bundle(cfg)
catset = "+".join(B.used_cats)
anch = B.anchors() if arch == "mtr" else None


def load(use_text, path):
    m = Mdl.build(cfg, len(B.used_cats), use_text=use_text, arch=arch, anchors=anch)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.to(B.dev)


t_path = ckpt_path(cfg, "ladder", catset, f"{arch}_gold_gold_s0")
if not os.path.exists(t_path):
    t_path = ckpt_path(cfg, "distill", catset, f"{arch}_teacher")
models = {
    "baseline": load(False, ckpt_path(cfg, "distill", catset, f"{arch}_baseline_s{args.seed}")),
    "teacher": load(True, t_path),
    "student": load(False, ckpt_path(cfg, "distill", catset, f"{arch}_{variant}_s{args.seed}")),
}
pred = {k: metrics.predict(m, B.test) for k, m in models.items()}

a = B.arr_test
fut, fv = a["fut"], a["fut_valid"]
speed = np.linalg.norm(a["agents"][:, 0, -1, 4:6], axis=-1)
ps = {k: metrics.per_scene(t, lp, fut, fv, speed) for k, (t, lp) in pred.items()}
fde = {k: ps[k]["minFDE6@8s"] for k in ps}
lab = maneuver_labels(fut, fv)

# ------------------------------------------------------------------ rank scenes
qa_rows = {}
with open(os.path.join(cfg["paths"]["processed"], "validation_interactive_qa.jsonl")) as f:
    for line in f:
        r = json.loads(line)
        qa_rows[r["sid"]] = r
sids = B.meta_test["sid"].tolist()

ok = fv.all(1) & (speed > 2.0) & np.isfinite(fde["student"]) & (fde["student"] < fde["baseline"]) \
    & (fde["teacher"] <= fde["baseline"] + 0.25)
gain = fde["baseline"] - fde["student"]
score = gain - 0.5 * np.abs(fde["student"] - fde["teacher"]) - 0.15 * fde["student"] \
    + 1.0 * (lab != 0) + 0.5 * (fde["student"] < 2.0)
score = np.where(ok, score, -np.inf)
pick = [i for i in np.argsort(-score) if np.isfinite(score[i])][: args.n]
if not pick:                                                        # fall back: any scene where student helps
    pick = list(np.argsort(-np.nan_to_num(gain, nan=-1e9))[: args.n])
print("picked:", [(sids[i], round(float(gain[i]), 2)) for i in pick])

r2 = lambda x: np.round(np.asarray(x, float), 2).tolist()  # noqa: E731


def scene(i):
    pf, pm, pt = a["poly_feat"][i], a["poly_mask"][i], a["poly_type"][i]
    polys = [{"type": int(pt[k]), "xy": r2(pf[k, pm[k], :2])} for k in range(len(pf)) if pm[k].sum() >= 2]
    agents = []
    for j in range(1, a["agents"].shape[1]):
        if not a["agent_mask"][i, j]:
            continue
        h = a["agents"][i, j]
        v = h[:, 8] > 0
        agents.append({"type": int(a["agent_type"][i, j]), "hist": r2(h[v, :2]),
                       "yaw": float(np.arctan2(h[-1, 3], h[-1, 2])), "len": float(h[-1, 6]), "wid": float(h[-1, 7])})
    eh = a["agents"][i, 0]
    out = {
        "sid": sids[i], "maneuver": MANEUVERS[lab[i]], "speed": round(float(speed[i]), 2),
        "map": polys, "agents": agents,
        "ego": {"hist": r2(eh[eh[:, 8] > 0, :2]), "len": float(eh[-1, 6]), "wid": float(eh[-1, 7])},
        "gt": r2(fut[i, :, :2]), "gt_yaw": r2(fut[i, :, 2]),
        "models": {},
        "text": {k: v for k, v in split_categories(qa_rows.get(sids[i], {})).items() if v},
    }
    for k, (t, lp) in pred.items():
        out["models"][k] = {"traj": r2(t[i]), "prob": r2(np.exp(lp[i])),
                            "minFDE8": round(float(fde[k][i]), 2), "minADE": round(float(ps[k]["minADE6"][i]), 2)}
    return out


# ------------------------------------------------------------------ aggregate (mean over seeds)
def agg(var):
    d = df[(df.arch == arch) & (df.variant == var)]
    cols = ["test_minADE6", M8, "test_MR6@2m", "test_FDE1@8s"]
    return {c.replace("test_", ""): float(d[c].mean()) for c in cols if c in d} | {"n_seeds": int(len(d))}


summary = {"baseline": agg("baseline"), "teacher": agg("teacher(gold text)"), "student": agg(variant)}
b, t, s = (summary[k][M8.replace("test_", "")] for k in ("baseline", "teacher", "student"))
summary["gap_recovered"] = float((b - s) / (b - t)) if b - t > 1e-6 else None

out = {"arch": arch, "variant": variant, "seed": args.seed, "n_test": int(B.test.n),
       "summary": summary, "scenes": [scene(i) for i in pick]}
path = args.out or os.path.join(R, "demo", "demo_scenes.json")
os.makedirs(os.path.dirname(path), exist_ok=True)
with open(path, "w") as f:
    json.dump(out, f)
print(f"wrote {len(pick)} scenes -> {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
