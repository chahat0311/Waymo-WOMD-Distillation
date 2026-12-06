"""Step 5: complementarity. Does language add information that motion history does not have?

For each text source (intention, interaction, all text, history-derivable text), compare
motion-only vs text-only vs joint (motion + text), with a linear and a small MLP classifier.
The complementarity gap = F1(joint) - F1(motion), with a paired bootstrap 95% CI over test scenes.
A gap clearly above 0 means language is privileged (useful and non-redundant) - the motivation for
the teacher/distillation experiments. Shuffled text gives the gap you should expect by chance.
Output: results/complementarity.csv, results/complementarity_per_class.csv
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import config as C

rng = np.random.RandomState(C.SEED)


def load(split):
    f = np.load(os.path.join(C.FEATURES, f"{split}.npz"))
    e = np.load(os.path.join(C.EMBEDDINGS, f"{split}.npz"))
    assert list(f["sid"]) == list(e["sid"])
    t = e["emb"].astype(np.float32) * e["mask"][..., None]
    ci = {c: i for i, c in enumerate(C.CATEGORIES)}
    hist_cats = [c for c in C.CATEGORIES if c not in C.FUTURE_DERIVED]
    texts = {"intention": t[:, ci["intention"]], "interaction": t[:, ci["interaction"]],
             "history-derivable text (env+ego+sur)": t[:, [ci[c] for c in hist_cats]].reshape(len(t), -1),
             "all text (joined)": e["all_text"].astype(np.float32)}
    texts["control: shuffled all text"] = texts["all text (joined)"][rng.permutation(len(t))]
    return f["motion"], texts, f["maneuver"]


def fit_predict(kind, a, y, b):
    sc = StandardScaler().fit(a)
    a, b = sc.transform(a), sc.transform(b)
    if kind == "linear":
        m = LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced")
    else:
        m = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, early_stopping=True, max_iter=300, random_state=C.SEED)
    return m.fit(a, y).predict(b)


def paired_gap(y, p_joint, p_base, n=C.BOOTSTRAP):
    r = np.random.RandomState(C.SEED)
    idx = r.randint(0, len(y), (n, len(y)))
    g = [f1_score(y[i], p_joint[i], average="macro") - f1_score(y[i], p_base[i], average="macro") for i in idx]
    return np.percentile(g, 2.5), np.percentile(g, 97.5)


Mtr, Ttr, ytr = load("training")
Mte, Tte, yte = load("validation_interactive")
rows, per_class = [], []
for kind in ("linear", "mlp"):
    pm = fit_predict(kind, Mtr, ytr, Mte)
    f_m = f1_score(yte, pm, average="macro")
    per_class.append(dict(model=kind, input="motion", **dict(zip(C.MANEUVERS, f1_score(yte, pm, average=None, labels=range(len(C.MANEUVERS)))))))
    for name in Ttr:
        pt = fit_predict(kind, Ttr[name], ytr, Tte[name])
        pj = fit_predict(kind, np.concatenate([Mtr, Ttr[name]], 1), ytr, np.concatenate([Mte, Tte[name]], 1))
        f_t, f_j = f1_score(yte, pt, average="macro"), f1_score(yte, pj, average="macro")
        lo, hi = paired_gap(yte, pj, pm)
        rows.append(dict(model=kind, text=name, F1_motion=f_m, F1_text=f_t, F1_joint=f_j,
                         gap_joint_minus_motion=f_j - f_m, gap_lo=lo, gap_hi=hi))
        per_class.append(dict(model=kind, input=f"motion + {name}",
                              **dict(zip(C.MANEUVERS, f1_score(yte, pj, average=None, labels=range(len(C.MANEUVERS)))))))
        print(f"[{kind:6s}] {name:38s} motion {f_m:.3f} | text {f_t:.3f} | joint {f_j:.3f} | "
              f"gap {f_j - f_m:+.3f} [{lo:+.3f}, {hi:+.3f}]", flush=True)

pd.DataFrame(rows).to_csv(os.path.join(C.RESULTS, "complementarity.csv"), index=False)
pd.DataFrame(per_class).to_csv(os.path.join(C.RESULTS, "complementarity_per_class.csv"), index=False)
print("saved results/complementarity.csv and results/complementarity_per_class.csv")
