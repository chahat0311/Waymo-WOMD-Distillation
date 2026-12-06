"""Experiment B: language as privileged information -> distill into a text-free student.

Teacher : language-aware predictor trained with gold WOMD-R text (reuses the ladder's gold_gold
          seed-0 checkpoint when it exists).
Students: identical motion-only architecture, no text and no LLM at inference.
  baseline   WTA loss only
  repr       + representation distillation (ego token + mode summary, FitNets-style)
  traj       + alignment-free trajectory distillation (teacher modes -> nearest student modes)
  repr+traj  both
Reported: test metrics, and the fraction of the teacher-vs-baseline gap each student recovers.

    python scripts/05_distill.py --archs mtr_lite
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from womd import config, metrics, model as Mdl, train as T  # noqa: E402
from womd.experiment import Bundle, append_rows, ckpt_path, done, save_model, save_per_scene  # noqa: E402

p = config.parser(__doc__)
p.add_argument("--archs", nargs="+", default=["mtr_lite"])
p.add_argument("--variants", nargs="+", default=["baseline", "repr", "traj", "repr+traj"])
p.add_argument("--cats", nargs="+", default=None)
args = p.parse_args()
cfg = config.from_args(args)
B = Bundle(cfg, args.cats)
catset = "+".join(B.used_cats)
res_csv = os.path.join(cfg["paths"]["results"], "distill.csv")
dc = cfg["distill"]
W = {"baseline": (0, 0), "repr": (dc["w_repr"], 0), "traj": (0, dc["w_traj"]), "repr+traj": (dc["w_repr"], dc["w_traj"])}

for arch in args.archs:
    # ------------------------------------------------------------ teacher
    teacher = Mdl.build(cfg, len(B.used_cats), use_text=True, arch=arch, anchors=B.anchors() if arch == "mtr" else None)
    reuse = ckpt_path(cfg, "ladder", catset, f"{arch}_gold_gold_s0")
    own = ckpt_path(cfg, "distill", catset, f"{arch}_teacher")
    if os.path.exists(reuse):
        teacher.load_state_dict(torch.load(reuse, map_location="cpu")); print("teacher <-", reuse)
    elif os.path.exists(own):
        teacher.load_state_dict(torch.load(own, map_location="cpu")); print("teacher <-", own)
    else:
        teacher, _, _ = T.fit(cfg, teacher, B.train, B.val, 0, tag=f"[{arch}|teacher]")
        save_model(teacher, own)
    teacher = teacher.to(B.dev)
    if not done(res_csv, arch=arch, variant="teacher(gold text)", cats=catset):
        tm, ps = metrics.evaluate(teacher, B.test)
        save_per_scene(cfg, f"distill_{catset}_{arch}_teacher", ps, B.labels("test"))
        append_rows(res_csv, [dict(arch=arch, variant="teacher(gold text)", seed=0, cats=catset,
                                   **{f"test_{k}": v for k, v in tm.items()})])

    # ------------------------------------------------------------ students
    for var in args.variants:
        for seed in cfg["train"]["seeds"]:
            key = dict(arch=arch, variant=var, seed=seed, cats=catset)
            if done(res_csv, **key):
                print("done:", key); continue
            wr, wt = W[var]
            student = Mdl.build(cfg, len(B.used_cats), use_text=False, arch=arch, anchors=B.anchors() if arch == "mtr" else None)
            tag = f"[{arch}|{var}|s{seed}]"
            student, val_m, _ = T.fit(cfg, student, B.train, B.val, seed,
                                      teacher=teacher if (wr or wt) else None, w_repr=wr, w_traj=wt, tag=tag,
                                      log_path=os.path.join(cfg["paths"]["runs"], "distill", catset, f"{arch}_{var}_s{seed}.json"))
            tm, ps = metrics.evaluate(student, B.test)
            save_model(student, ckpt_path(cfg, "distill", catset, f"{arch}_{var}_s{seed}"))
            save_per_scene(cfg, f"distill_{catset}_{arch}_{var}_s{seed}", ps, B.labels("test"))
            append_rows(res_csv, [dict(**key, **{f"test_{k}": v for k, v in tm.items()},
                                       **{f"val_{k}": v for k, v in val_m.items()})])
            print(tag, {k: round(v, 3) for k, v in tm.items()}, flush=True)
