"""Step 4: probing classifiers. Which inputs predict the ego's future maneuver (8 s)?

Trained on `training`, scored on `validation_interactive` (all WOMD-R scenes there).
Inputs: kinematics only, full motion history, each text category, all text joined, and shuffled-text
controls. Also reports how well each input predicts the ego position at 3 s / 8 s (ridge).
Output: results/probe_results.csv (macro-F1 with 95% bootstrap CI, accuracy, position errors)
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

import config as C

rng = np.random.RandomState(C.SEED)


def load(split):
    f = np.load(os.path.join(C.FEATURES, f"{split}.npz"), allow_pickle=False)
    e = np.load(os.path.join(C.EMBEDDINGS, f"{split}.npz"))
    assert list(f["sid"]) == list(e["sid"]), "feature/embedding order mismatch - rerun steps 2 and 3"
    text = e["emb"].astype(np.float32) * e["mask"][..., None]
    X = {"history: kinematics": f["kin"], "history: full motion": f["motion"]}
    for i, c in enumerate(C.CATEGORIES):
        X[f"text: {c}"] = text[:, i]
    X["text: all (joined)"] = e["all_text"].astype(np.float32)
    X["control: shuffled intention"] = X["text: intention"][rng.permutation(len(text))]
    X["control: shuffled all text"] = X["text: all (joined)"][rng.permutation(len(text))]
    return X, f["maneuver"], f["disp"]


def boot_f1(y, p, n=C.BOOTSTRAP):
    r = np.random.RandomState(C.SEED)
    idx = r.randint(0, len(y), (n, len(y)))
    s = [f1_score(y[i], p[i], average="macro") for i in idx]
    return np.percentile(s, 2.5), np.percentile(s, 97.5)


Xtr, ytr, dtr = load("training")
Xte, yte, dte = load("validation_interactive")
print(f"train {len(ytr)} / test {len(yte)} scenes | test class balance:",
      {m: int((yte == k).sum()) for k, m in enumerate(C.MANEUVERS)})
majority = np.bincount(ytr).argmax()
rows = [dict(input="baseline: majority class", macro_F1=f1_score(yte, np.full_like(yte, majority), average="macro"),
             accuracy=(yte == majority).mean())]
for name in Xtr:
    sc = StandardScaler().fit(Xtr[name])
    a, b = sc.transform(Xtr[name]), sc.transform(Xte[name])
    clf = LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced").fit(a, ytr)
    p = clf.predict(b)
    lo, hi = boot_f1(yte, p)
    row = dict(input=name, dims=a.shape[1], macro_F1=f1_score(yte, p, average="macro"), F1_lo=lo, F1_hi=hi,
               accuracy=accuracy_score(yte, p))
    for j, h in enumerate(("3s", "8s")):
        mtr, mte = ~np.isnan(dtr[:, 2 * j]), ~np.isnan(dte[:, 2 * j])
        reg = Ridge(alpha=10.0).fit(a[mtr], dtr[mtr, 2 * j:2 * j + 2])
        row[f"pos_err_{h}_m"] = np.linalg.norm(reg.predict(b[mte]) - dte[mte, 2 * j:2 * j + 2], axis=1).mean()
    rows.append(row)
    print(f"{name:32s} F1 {row['macro_F1']:.3f} [{lo:.3f}, {hi:.3f}]  acc {row['accuracy']:.3f}  "
          f"pos@3s {row['pos_err_3s_m']:.2f} m  pos@8s {row['pos_err_8s_m']:.2f} m", flush=True)

out = os.path.join(C.RESULTS, "probe_results.csv")
pd.DataFrame(rows).to_csv(out, index=False)
print("saved", out)
