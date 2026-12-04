"""Audit 1 (shortcut check): how much of the FUTURE does each kind of WOMD-R text encode?
Linear probes, trained on the training split and scored on our test split:
    targets : ego maneuver over 8 s (macro-F1) and ego position at 3 s / 8 s (mean error, m)
    inputs  : motion history, each text category, history-derivable vs future-derived text,
              motion+text, and shuffled text (control).
Audit 2 (derivability): how well can motion history alone predict each text category's embedding?
Text that is already implied by motion cannot be privileged information.
"""
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from womd import config, data as D  # noqa: E402
from womd.experiment import Bundle  # noqa: E402

args = config.parser(__doc__).parse_args()
cfg = config.from_args(args)
B = Bundle(cfg)
cats, fut_cats = B.used_cats, cfg["text"]["future_derived"]
hist_cats = [c for c in cats if c not in fut_cats]
rng = np.random.RandomState(0)


def feats(a):
    t = a["text"] * a["text_mask"][..., None]
    f = {"motion": D.motion_vector(a)}
    for i, c in enumerate(cats):
        f[f"text:{c}"] = t[:, i]
    f["text:history-derivable"] = t[:, [cats.index(c) for c in hist_cats]].reshape(len(t), -1)
    f["text:future-derived"] = t[:, [cats.index(c) for c in fut_cats]].reshape(len(t), -1)
    f["text:all"] = t.reshape(len(t), -1)
    f["motion+text:history"] = np.concatenate([f["motion"], f["text:history-derivable"]], 1)
    f["motion+text:all"] = np.concatenate([f["motion"], f["text:all"]], 1)
    f["control: shuffled text:all"] = f["text:all"][rng.permutation(len(t))]
    return f


Ftr, Fte = feats(B.arr_tr), feats(B.arr_test)
ytr, yte = B.labels("tr"), B.labels("test")
dtr = D.displacement_targets(B.arr_tr["fut"], B.arr_tr["fut_valid"])
dte = D.displacement_targets(B.arr_test["fut"], B.arr_test["fut_valid"])

rows = []
for name in Ftr:
    sc = StandardScaler().fit(Ftr[name])
    Xtr, Xte = sc.transform(Ftr[name]), sc.transform(Fte[name])
    clf = LogisticRegression(max_iter=2000, C=0.5).fit(Xtr, ytr)
    pred = clf.predict(Xte)
    row = dict(input=name, dims=Xtr.shape[1], maneuver_macroF1=f1_score(yte, pred, average="macro"),
               maneuver_acc=accuracy_score(yte, pred))
    for j, h in enumerate(("3s", "8s")):
        ok_tr = ~np.isnan(dtr[:, 2 * j]); ok_te = ~np.isnan(dte[:, 2 * j])
        reg = Ridge(alpha=10.0).fit(Xtr[ok_tr], dtr[ok_tr, 2 * j:2 * j + 2])
        err = np.linalg.norm(reg.predict(Xte[ok_te]) - dte[ok_te, 2 * j:2 * j + 2], axis=1)
        row[f"pos_err@{h}_m"] = err.mean()
    rows.append(row)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

import pandas as pd  # noqa: E402
out = os.path.join(cfg["paths"]["results"], "audit_probes.csv")
pd.DataFrame(rows).to_csv(out, index=False)

# --- derivability: motion -> text embedding (ridge), cosine on test
sc = StandardScaler().fit(Ftr["motion"])
Xtr, Xte = sc.transform(Ftr["motion"]), sc.transform(Fte["motion"])
der = []
for i, c in enumerate(cats):
    mtr, mte = B.arr_tr["text_mask"][:, i], B.arr_test["text_mask"][:, i]
    if mtr.sum() < 10 or mte.sum() < 10:
        continue
    reg = Ridge(alpha=10.0).fit(Xtr[mtr], B.arr_tr["text"][mtr, i])
    p = reg.predict(Xte[mte]); g = B.arr_test["text"][mte, i]
    cos = (p * g).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(g, axis=1) + 1e-6)
    mean_vec = B.arr_tr["text"][mtr, i].mean(0)                      # "always say the average" baseline
    base = (g @ mean_vec) / (np.linalg.norm(g, axis=1) * np.linalg.norm(mean_vec) + 1e-6)
    der.append(dict(category=c, future_derived=c in fut_cats, cos_from_motion=cos.mean(),
                    cos_mean_baseline=base.mean(), coverage_test=mte.mean()))
pd.DataFrame(der).to_csv(os.path.join(cfg["paths"]["results"], "audit_derivability.csv"), index=False)
print(pd.DataFrame(der).round(3).to_string(index=False))
print("saved", out)
