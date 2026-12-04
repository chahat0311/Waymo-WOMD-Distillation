"""Language generator G: motion history -> per-category language embedding.

A light stand-in for Motion-LLaVA. What matters for the stacking-leak test is the protocol, not
the generator's size:
  in-sample : G is fit on all training scenes, then asked to describe those same scenes
              (what WOMD-R did: Motion-LLaVA was fine-tuned on the training split).
  OOF       : K-fold cross-fitting; each training scene is described by a G that never saw it.
  test      : G fit on all training scenes describes val/test scenes (same for every condition).
kind=mlp  regresses embeddings (cosine loss); kind=knn retrieves real gold descriptions of the
k nearest training scenes (k=1 in-sample returns the scene's own gold text = maximal leak).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _MLP(nn.Module):
    def __init__(self, i, h, C, D):
        super().__init__()
        self.C, self.D = C, D
        self.net = nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, C * D))

    def forward(self, x):
        return F.normalize(self.net(x).view(len(x), self.C, self.D), dim=-1)


def _standardize(Xtr, *others):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    return [(Xtr - mu) / sd] + [(o - mu) / sd for o in others]


def fit_predict(Xtr, Ytr, Mtr, Xpred_list, g, device, seed=0):
    """Fit on (Xtr -> Ytr masked by Mtr) and predict each X in Xpred_list. Returns list of (N,C,D)."""
    Xs = _standardize(Xtr, *Xpred_list)
    Xtr_s, preds = Xs[0], Xs[1:]
    if g["kind"] == "knn":
        k = g["knn_k"]
        tr = torch.as_tensor(Xtr_s, device=device)
        Y = torch.as_tensor(Ytr, device=device)
        outs = []
        for Xp in preds:
            xp = torch.as_tensor(Xp, device=device)
            res = []
            for i in range(0, len(xp), 2048):
                d = torch.cdist(xp[i:i + 2048], tr)
                idx = d.topk(k, largest=False).indices                      # (n,k)
                res.append(F.normalize(Y[idx].mean(1), dim=-1).cpu())
            outs.append(torch.cat(res).numpy())
        return outs
    torch.manual_seed(seed)
    C, D = Ytr.shape[1:]
    net = _MLP(Xtr.shape[1], g["hidden"], C, D).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    X = torch.as_tensor(Xtr_s, device=device)
    Y = torch.as_tensor(Ytr, device=device, dtype=torch.float32)
    M = torch.as_tensor(Mtr, device=device).float()
    bs = 256
    for _ in range(g["epochs"]):
        perm = torch.randperm(len(X), device=device)
        for i in range(0, len(X), bs):
            j = perm[i:i + bs]
            cos = (net(X[j]) * F.normalize(Y[j], dim=-1)).sum(-1)              # (b,C)
            loss = ((1 - cos) * M[j]).sum() / M[j].sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return [torch.cat([net(torch.as_tensor(p[i:i + 4096], device=device)).cpu()
                           for i in range(0, len(p), 4096)]).numpy() for p in preds]


def cross_fit(Xtr, Ytr, Mtr, Xtest_list, g, device, seed=0):
    """Returns in-sample train predictions, OOF train predictions, and test predictions."""
    full = fit_predict(Xtr, Ytr, Mtr, [Xtr] + list(Xtest_list), g, device, seed)
    insample, tests = full[0], full[1:]
    oof = np.zeros_like(insample)
    folds = np.random.RandomState(seed).permutation(len(Xtr)) % g["folds"]
    for f in range(g["folds"]):
        tr, ho = folds != f, folds == f
        oof[ho] = fit_predict(Xtr[tr], Ytr[tr], Mtr[tr], [Xtr[ho]], g, device, seed + 1 + f)[0]
    return insample, oof, tests


def cosine_to_gold(pred, gold, mask):
    """Mean cosine(pred, gold) per category over scenes where gold text exists."""
    g = gold / (np.linalg.norm(gold, axis=-1, keepdims=True) + 1e-6)
    cos = (pred * g).sum(-1)
    return np.array([cos[mask[:, c], c].mean() if mask[:, c].any() else np.nan for c in range(gold.shape[1])])
