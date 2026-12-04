"""Ego-only motion-forecasting metrics.

minADE6 / minFDE6 at 3, 5, 8 s; MR6@2m at 8 s; WOMD-style miss rate at 8 s (lateral/longitudinal
thresholds in the ground-truth heading frame, scaled by initial speed, following the WOMD
challenge definition); top-1 FDE at 8 s (uses the predicted mode scores).
NOTE: ego-only and computed on our own WOMD-R test split, so not comparable to the leaderboard."""
import numpy as np
import torch

STEPS = {"3s": 29, "5s": 49, "8s": 79}
WOMD_THR = {"3s": (1.0, 2.0), "5s": (1.8, 3.6), "8s": (3.0, 6.0)}     # (lateral, longitudinal) metres


def _speed_scale(v):
    return np.clip(0.5 + 0.5 * (v - 1.4) / (11.0 - 1.4), 0.5, 1.0)


@torch.no_grad()
def predict(model, data, bs=512):
    model.eval()
    trajs, logps = [], []
    for b in data.batches(bs):
        o = model(b)
        trajs.append(o["traj"].float().cpu()); logps.append(o["logp"].float().cpu())
    return torch.cat(trajs).numpy(), torch.cat(logps).numpy()


def per_scene(traj, logp, fut, fut_valid, speed):
    """Returns dict of per-scene arrays (NaN where the horizon is not observed)."""
    N, K, T, _ = traj.shape
    gt = fut[..., :2]
    err = np.linalg.norm(traj - gt[:, None], axis=-1)                     # (N,K,T)
    out = {}
    vm = fut_valid[:, None, :].astype(float)
    ade = (err * vm).sum(-1) / np.clip(vm.sum(-1), 1, None)
    out["minADE6"] = ade.min(1)
    top = logp.argmax(1)
    scale = _speed_scale(speed)
    for name, s in STEPS.items():
        s = min(s, T - 1)
        ok = fut_valid[:, s]
        fde = err[:, :, s]
        out[f"minFDE6@{name}"] = np.where(ok, fde.min(1), np.nan)
        if name == "8s":
            out["MR6@2m"] = np.where(ok, (fde.min(1) > 2.0).astype(float), np.nan)
            out["FDE1@8s"] = np.where(ok, fde[np.arange(N), top], np.nan)
        # WOMD-style miss: rotate errors into the GT heading frame at step s
        h = fut[:, s, 2]
        c, sn = np.cos(h)[:, None], np.sin(h)[:, None]
        dx, dy = traj[:, :, s, 0] - gt[:, None, s, 0], traj[:, :, s, 1] - gt[:, None, s, 1]
        lon, lat = np.abs(c * dx + sn * dy), np.abs(-sn * dx + c * dy)
        lat_t, lon_t = WOMD_THR[name]
        hit = (lat <= lat_t * scale[:, None]) & (lon <= lon_t * scale[:, None])
        out[f"MR6womd@{name}"] = np.where(ok, (~hit.any(1)).astype(float), np.nan)
    return out


def summarize(ps):
    return {k: float(np.nanmean(v)) for k, v in ps.items()}


def evaluate(model, data):
    traj, logp = predict(model, data)
    fut = data.t["fut"].cpu().numpy()
    fv = data.t["fut_valid"].cpu().numpy()
    speed = data.t["agents"][:, 0, -1, 4:6].norm(dim=-1).cpu().numpy()
    ps = per_scene(traj, logp, fut, fv, speed)
    return summarize(ps), ps
