"""Write synthetic WOMD Scenario TFRecords + WOMD-R-style JSON for an offline end-to-end test.
The ego's 'intention' text is (noisily) derived from its future, mimicking WOMD-R.
    python tests/make_synthetic.py --out data_synth --train 600 --val 300
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from womd.tfrecord import write_records  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data_synth")
ap.add_argument("--train", type=int, default=600)
ap.add_argument("--val", type=int, default=300)
ap.add_argument("--shards", type=int, default=3)
a = ap.parse_args()

from waymo_open_dataset.protos import scenario_pb2  # noqa: E402

MAN = ["go straight", "turn left", "turn right", "stop"]


def scene(sid, rng):
    sc = scenario_pb2.Scenario(scenario_id=sid, current_time_index=10)
    sc.timestamps_seconds.extend([0.1 * i for i in range(91)])
    man = rng.randint(4)
    v0 = rng.uniform(3, 15)
    x, y, h, v = rng.uniform(-50, 50), rng.uniform(-50, 50), rng.uniform(-np.pi, np.pi), v0
    states = []
    for t in range(91):
        if t > 10:
            if man == 1: h += 0.012 * (1 + v0 / 15)
            if man == 2: h -= 0.012 * (1 + v0 / 15)
            if man == 3: v = max(0.0, v - 0.25)
        vx, vy = v * np.cos(h), v * np.sin(h)
        states.append((x, y, h, vx, vy))
        x += vx * 0.1; y += vy * 0.1
    # shift so step 10 is the anchor and history is consistent
    tr = sc.tracks.add(id=1000, object_type=1)
    for (sx, sy, sh, svx, svy) in states:
        tr.states.add(center_x=sx, center_y=sy, heading=sh, velocity_x=svx, velocity_y=svy,
                      length=4.5, width=2.0, height=1.5, valid=True)
    sc.sdc_track_index = 0
    n_oth = rng.randint(3, 12)
    for k in range(n_oth):
        ox, oy, oh, ov = x + rng.uniform(-40, 40), y + rng.uniform(-40, 40), rng.uniform(-np.pi, np.pi), rng.uniform(0, 12)
        t2 = sc.tracks.add(id=2000 + k, object_type=int(rng.choice([1, 1, 1, 2, 3])))
        for t in range(91):
            t2.states.add(center_x=ox + ov * np.cos(oh) * 0.1 * t, center_y=oy + ov * np.sin(oh) * 0.1 * t,
                          heading=oh, velocity_x=ov * np.cos(oh), velocity_y=ov * np.sin(oh),
                          length=4.0, width=1.8, height=1.5, valid=bool(rng.rand() > 0.05))
    sx, sy, sh = states[10][:3]
    for k in range(6):                                                    # lanes around the ego
        mf = sc.map_features.add(id=k)
        off = (k - 3) * 3.7
        for s in np.linspace(-30, 80, 60):
            mf.lane.polyline.add(x=sx + s * np.cos(sh) - off * np.sin(sh), y=sy + s * np.sin(sh) + off * np.cos(sh), z=0)
        mf.lane.type = 2
    ce = sc.map_features.add(id=99)
    for s in np.linspace(-30, 80, 40):
        ce.road_edge.polyline.add(x=sx + s * np.cos(sh) + 12 * np.sin(sh), y=sy + s * np.sin(sh) - 12 * np.cos(sh), z=0)
    said = man if rng.rand() < 0.85 else rng.randint(4)                   # 85% faithful "future" text
    rec = dict(sid=sid, ego=1000, cur_time=1.0, future_time=3.0, rel_id=[2000], rel_qa_id=[0],
               env_q=["How many lanes are there?"], env_a=["There are 6 lanes near the ego agent."],
               ego_q=["What is the ego agent's speed?"], ego_a=[f"The ego agent is moving at {v0:.0f} m/s."],
               sur_q=["How many agents are nearby?"], sur_a=[f"There are {n_oth} surrounding agents."],
               int_q=["What is the interaction between the ego agent and vehicle 0?",
                      "What will the ego agent intend to do?"],
               int_a=[f"The ego agent will {'yield to' if man == 3 else 'pass'} vehicle 0.",
                      f"The ego agent intends to {MAN[said]}."])
    return sc.SerializeToString(), rec


def write(split, n, rng):
    rd = os.path.join(a.out, "womd", split); jd = os.path.join(a.out, "womdr_json", split)
    os.makedirs(rd, exist_ok=True); os.makedirs(jd, exist_ok=True)
    recs, raws = [], []
    for i in range(n):
        raw, rec = scene(f"{split[:2]}{i:06d}", rng)
        raws.append(raw)
        if rng.rand() < 0.8:                                             # WOMD-R covers a subset
            recs.append(rec)
    per = int(np.ceil(n / a.shards))
    for s in range(a.shards):
        write_records(os.path.join(rd, f"{split}.tfrecord-{s:05d}-of-{a.shards:05d}"), raws[s * per:(s + 1) * per])
    with open(os.path.join(jd, f"{split}.json"), "w") as f:
        json.dump(recs, f)
    print(split, n, "scenes,", len(recs), "with WOMD-R")


rng = np.random.RandomState(0)
write("training", a.train, rng)
write("validation_interactive", a.val, rng)
