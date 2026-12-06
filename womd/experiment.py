"""Shared plumbing for the experiment scripts: data loading, splits, checkpoints, result logging."""
import json
import os

import numpy as np
import pandas as pd
import torch

from womd import data as D
from womd.train import device_of

TRAIN, VAL = "training", "validation_interactive"


class Bundle:
    """Training split + WOMD-R validation split divided into val (selection) / test (reporting)."""

    def __init__(self, cfg, cats=None):
        self.cfg = cfg
        self.dev = device_of(cfg)
        tr, self.meta_tr, allcats = D.load_split(cfg, TRAIN)
        va, meta_va, _ = D.load_split(cfg, VAL)
        self.cats = allcats
        sel = [allcats.index(c) for c in (cats or allcats)]
        for a in (tr, va):
            if "text" in a:
                a["text"], a["text_mask"] = a["text"][:, sel], a["text_mask"][:, sel]
        self.used_cats = [allcats[i] for i in sel]
        vi, ti = D.sid_split(meta_va["sid"].tolist(), cfg["split"]["test_frac"])
        self.arr_tr = tr
        self.arr_val = {k: v[vi] for k, v in va.items()}
        self.arr_test = {k: v[ti] for k, v in va.items()}
        self.meta_val, self.meta_test = meta_va.iloc[vi].reset_index(drop=True), meta_va.iloc[ti].reset_index(drop=True)
        self.train = D.TensorData(self.arr_tr, self.dev)
        self.val = D.TensorData(self.arr_val, self.dev)
        self.test = D.TensorData(self.arr_test, self.dev)
        print(f"train={self.train.n} val={self.val.n} test={self.test.n} text cats={self.used_cats} device={self.dev}")

    def anchors(self, k=None):
        """MTR intention points: k-means of training ego endpoints (ego frame), cached."""
        if getattr(self, "_anchors", None) is None:
            from sklearn.cluster import KMeans
            k = k or self.cfg["model"].get("n_anchors", 64)
            fv = self.arr_tr["fut_valid"]
            last = fv.shape[1] - 1 - np.argmax(fv[:, ::-1], 1)
            ends = self.arr_tr["fut"][np.arange(len(fv)), last, :2]
            self._anchors = KMeans(n_clusters=min(k, len(ends)), n_init=4, random_state=0).fit(ends).cluster_centers_
        return self._anchors

    def labels(self, split):
        a = getattr(self, f"arr_{split}")
        return D.maneuver_labels(a["fut"], a["fut_valid"])


def ckpt_path(cfg, *parts):
    p = os.path.join(cfg["paths"]["runs"], *parts) + ".pt"
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def save_model(model, path):
    torch.save(model.state_dict(), path)


def append_rows(path, rows):
    """Append rows, unioning columns with any existing file."""
    df = pd.DataFrame(rows)
    if os.path.exists(path):
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)


def save_per_scene(cfg, name, ps, labels):
    out = os.path.join(cfg["paths"]["results"], "per_scene")
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, name + ".npz"), maneuver=labels, **{k.replace("@", "_at_"): v for k, v in ps.items()})


def done(path, **match):
    """True if a results CSV already has a row matching all key=value pairs (resume support)."""
    if not os.path.exists(path):
        return False
    df = pd.read_csv(path)
    for k, v in match.items():
        if k not in df:
            return False
        df = df[df[k].astype(str) == str(v)]
    return len(df) > 0


def dump_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
