"""Step 2: motion-history features and future labels for the probes.

Per scene (data/features/<split>.npz):
  kin       kinematic summary of the ego (speed, acceleration, yaw rate, heading change, curvature,
            lateral/longitudinal velocity) - the notebook's "history-only" baseline
  motion    full hand-crafted history vector (ego track, nearest agents, nearby map polylines)
  maneuver  ego maneuver over the observed future: straight / left / right / stop
  disp      ego (x, y) at 3 s and 8 s (NaN if unobserved)
"""
import json
import os

import numpy as np
import pandas as pd

import config as C
from womd import data as D


def kinematics(agents):
    ego = agents[:, 0]                                   # (N, T, 9): x, y, cos, sin, vx, vy, len, wid, valid
    v = np.linalg.norm(ego[..., 4:6], axis=-1)
    valid = ego[..., 8] > 0
    h = np.arctan2(ego[..., 3], ego[..., 2])
    first = valid.argmax(1)                              # first observed history step
    idx = np.arange(len(ego))
    dur = np.maximum(0.1 * (ego.shape[1] - 1 - first), 0.1)   # seconds observed
    speed = v[:, -1]
    accel = (v[:, -1] - v[idx, first]) / dur
    dh = np.angle(np.exp(1j * (h[:, -1] - h[idx, first])))
    yaw_rate = dh / dur
    curv = yaw_rate / np.maximum(speed, 0.5)
    return np.stack([speed, accel, yaw_rate, dh, curv, ego[:, -1, 4], ego[:, -1, 5],
                     v.mean(1), v.std(1)], 1).astype(np.float32)


def four_class(fut, fut_valid):
    lab5 = D.maneuver_labels(fut, fut_valid)                       # straight,left,right,stationary,lane_change
    return np.array([0, 1, 2, 3, 0])[lab5]                         # lane change -> straight


for split in C.SPLITS:
    p = os.path.join(C.PROCESSED, f"{split}.npz")
    if not os.path.exists(p):
        print("missing", p, "- run step 1 first"); continue
    z = np.load(p)
    arr = {k: z[k] for k in D.KEYS}
    sid = pd.read_csv(os.path.join(C.PROCESSED, f"{split}_meta.csv"), dtype={"sid": str})["sid"].to_numpy()
    lab = four_class(arr["fut"], arr["fut_valid"])
    out = dict(sid=sid.astype(str), kin=kinematics(arr["agents"]), motion=D.motion_vector(arr), maneuver=lab,
               disp=D.displacement_targets(arr["fut"], arr["fut_valid"]))
    np.savez(os.path.join(C.FEATURES, f"{split}.npz"), **out)
    counts = {C.MANEUVERS[k]: int((lab == k).sum()) for k in range(len(C.MANEUVERS))}
    print(f"[{split}] {len(sid)} scenes | kin {out['kin'].shape} motion {out['motion'].shape} | maneuvers {counts}")
    with open(os.path.join(C.RESULTS, f"label_counts_{split}.json"), "w") as f:
        json.dump(counts, f, indent=1)
