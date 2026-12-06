"""One generic training loop for predictors, teachers and distilled students."""
import copy
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from womd import losses, metrics

SELECT = "minFDE6@8s"


def device_of(cfg):
    d = cfg["train"]["device"]
    return torch.device(("cuda" if torch.cuda.is_available() else "cpu") if d == "auto" else d)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def fit(cfg, model, train, val, seed=0, teacher=None, w_repr=0.0, w_traj=0.0, log_path=None, tag=""):
    """Train with WTA loss (+ optional distillation from a frozen teacher). Selects the epoch with the
    best validation minFDE6@8s and returns (best_model, best_val_metrics, history)."""
    tc = cfg["train"]
    dev = device_of(cfg)
    seed_all(seed)
    model = model.to(dev)
    proj = None
    params = list(model.parameters())
    if teacher is not None:
        teacher = teacher.to(dev).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        if w_repr > 0:
            d = model.d * 2
            proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, teacher.d * 2)).to(dev)
            params += list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc["wd"])
    steps = tc["epochs"] * math.ceil(train.n / tc["batch_size"])
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, steps) / steps)))
    amp = dev.type == "cuda"
    gen = torch.Generator().manual_seed(seed)
    warmup_ep = cfg["distill"]["traj_warmup"]

    best, best_m, hist = None, None, []
    for ep in range(1, tc["epochs"] + 1):
        model.train()
        t0, agg, nb = time.time(), {}, 0
        for b in train.batches(tc["batch_size"], shuffle=True, gen=gen):
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                out = model(b, text_dropout=tc["text_dropout"])
                loss, parts = model.loss(out, b) if hasattr(model, "loss") else losses.wta_loss(out, b)
                if teacher is not None and ep > warmup_ep:
                    with torch.no_grad():
                        t_out = teacher(b)
                    if w_repr > 0:
                        lr_ = losses.repr_distill(out["rep"].float(), t_out["rep"].float(), proj)
                        loss = loss + w_repr * lr_; parts["repr"] = lr_.item()
                    if w_traj > 0:
                        lt = losses.traj_distill({k: v.float() for k, v in out.items() if torch.is_tensor(v)},
                                                 {k: v.float() for k, v in t_out.items() if torch.is_tensor(v)}, b["fut_valid"])
                        loss = loss + w_traj * lt; parts["traj_kd"] = lt.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, tc["grad_clip"])
            opt.step(); sched.step()
            for k, v in parts.items():
                agg[k] = agg.get(k, 0) + v
            nb += 1
        m, _ = metrics.evaluate(model, val)
        rec = dict(epoch=ep, sec=round(time.time() - t0, 1), **{k: round(v / nb, 4) for k, v in agg.items()},
                   **{f"val_{k}": round(v, 4) for k, v in m.items()})
        hist.append(rec)
        if best_m is None or m[SELECT] < best_m[SELECT]:
            best_m, best = m, copy.deepcopy(model.state_dict())
        print(f"  {tag} ep{ep:03d} " + " ".join(f"{k}={v}" for k, v in rec.items()
                                                    if k in ("reg", "cls", "repr", "traj_kd", "sec")
                                                    or k == f"val_{SELECT}"), flush=True)
    model.load_state_dict(best)
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w") as f:
            json.dump(hist, f, indent=1)
    return model, best_m, hist
