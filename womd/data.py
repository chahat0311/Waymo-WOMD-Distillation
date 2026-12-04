"""In-memory dataset (fits easily on one GPU for ~10-20k scenes), splits, labels, probe features."""
import hashlib
import os

import numpy as np
import pandas as pd
import torch

MANEUVERS = ["straight", "left", "right", "stationary", "lane_change"]
KEYS = ["agents", "agent_type", "agent_mask", "poly_feat", "poly_mask", "poly_type", "fut", "fut_valid"]


def load_split(cfg, split):
    p = cfg["paths"]
    z = np.load(os.path.join(p["processed"], f"{split}.npz"))
    arr = {k: z[k] for k in KEYS}
    meta = pd.read_csv(os.path.join(p["processed"], f"{split}_meta.csv"), dtype={"sid": str})
    ep = os.path.join(p["embeddings"], f"{split}.npz")
    if os.path.exists(ep):
        e = np.load(ep)
        assert list(e["sid"]) == list(meta["sid"]), "embedding order != processed order"
        arr["text"] = e["emb"].astype(np.float32)
        arr["text_mask"] = e["mask"]
        cats = [str(c) for c in e["categories"]]
    else:
        cats = []
    return arr, meta, cats


def sid_split(sids, test_frac):
    """Deterministic val/test split by hash of scenario id."""
    h = np.array([int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF for s in sids])
    return np.where(h >= test_frac)[0], np.where(h < test_frac)[0]


def maneuver_labels(fut, fut_valid):
    """Coarse ego maneuver over the whole valid future (ego frame: +x forward, +y left)."""
    lab = np.zeros(len(fut), np.int64)
    for i in range(len(fut)):
        v = np.where(fut_valid[i])[0]
        x, y, dh = fut[i, v[-1]]
        if np.hypot(x, y) < 3.0:
            lab[i] = 3
        elif dh > 0.52:
            lab[i] = 1
        elif dh < -0.52:
            lab[i] = 2
        elif abs(y) > 3.0:
            lab[i] = 4
        else:
            lab[i] = 0
    return lab


def displacement_targets(fut, fut_valid, steps=(29, 79)):
    """(x, y) of the ego at 3 s and 8 s (NaN if invalid)."""
    out = []
    for s in steps:
        s = min(s, fut.shape[1] - 1)
        xy = fut[:, s, :2].copy()
        xy[~fut_valid[:, s]] = np.nan
        out.append(xy)
    return np.concatenate(out, 1)


def motion_vector(arr, n_agents=8, n_polys=24):
    """Flat hand-crafted history features for linear probes and the language generator."""
    ego = arr["agents"][:, 0].reshape(len(arr["agents"]), -1)                         # 11*9
    oth = arr["agents"][:, 1:n_agents, -1, :7].reshape(len(ego), -1)                  # current state
    otype = np.eye(5)[arr["agent_type"][:, 1:n_agents]].reshape(len(ego), -1)
    pf, pm = arr["poly_feat"][:, :n_polys], arr["poly_mask"][:, :n_polys]
    cnt = pm.sum(-1, keepdims=True).clip(1)
    cen = (pf * pm[..., None]).sum(2) / cnt                                           # (N,P,4)
    ptype = np.eye(8)[arr["poly_type"][:, :n_polys]]
    pol = np.concatenate([cen, ptype], -1).reshape(len(ego), -1)
    return np.concatenate([ego, oth, otype, pol], 1).astype(np.float32)


class TensorData:
    """All arrays as tensors on one device; cheap random batches without a DataLoader."""

    def __init__(self, arr, device, text=None, text_mask=None):
        self.t = {k: torch.as_tensor(arr[k]).to(device) for k in KEYS}
        tx = arr.get("text") if text is None else text
        tm = arr.get("text_mask") if text_mask is None else text_mask
        if tx is not None:
            self.t["text"] = torch.as_tensor(tx, dtype=torch.float32).to(device)
            self.t["text_mask"] = torch.as_tensor(tm).to(device)
        self.n = len(arr["fut"])
        self.device = device

    def with_text(self, text, text_mask):
        new = object.__new__(TensorData)
        new.t = dict(self.t)
        new.t["text"] = torch.as_tensor(text, dtype=torch.float32).to(self.device)
        new.t["text_mask"] = torch.as_tensor(text_mask).to(self.device)
        new.n, new.device = self.n, self.device
        return new

    def subset(self, idx):
        new = object.__new__(TensorData)
        idx_t = torch.as_tensor(idx, device=self.device)
        new.t = {k: v[idx_t] for k, v in self.t.items()}
        new.n, new.device = len(idx), self.device
        return new

    def batches(self, bs, shuffle=False, gen=None):
        order = torch.randperm(self.n, generator=gen).to(self.device) if shuffle else \
            torch.arange(self.n, device=self.device)
        for i in range(0, self.n, bs):
            j = order[i:i + bs]
            if shuffle and len(j) < 2:
                continue
            yield {k: v[j] for k, v in self.t.items()}
