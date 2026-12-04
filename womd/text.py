"""WOMD-R Q&A -> per-category text -> frozen sentence embeddings.

Categories
  env          map / environment                        (history-derivable: static map)
  ego          ego motion status at the current moment  (history-derivable)
  sur          surrounding agents' motion status        (history-derivable)
  interaction  ego-agent interactions over the future   (FUTURE-derived)
  intention    ego intention summary                    (FUTURE-derived)
"""
import json
import re

import numpy as np

_INTENT = re.compile(r"intent|intend|plan to|going to do", re.I)


def split_categories(qa):
    """qa: {'env':[qs,as], 'ego':..., 'sur':..., 'int':...} -> {category: text}"""
    out = {}
    for k in ("env", "ego", "sur"):
        qs, ans = qa.get(k, [[], []])
        out[k] = " ".join(f"Q: {q} A: {a}" for q, a in zip(qs, ans))
    qs, ans = qa.get("int", [[], []])
    inter, intent = [], []
    for q, a in zip(qs, ans):
        (intent if _INTENT.search(q) else inter).append(f"Q: {q} A: {a}")
    out["interaction"] = " ".join(inter)
    out["intention"] = " ".join(intent)
    return out


def load_texts(qa_jsonl, categories):
    rows = [json.loads(l) for l in open(qa_jsonl)]
    texts = {c: [] for c in categories}
    for r in rows:
        cats = split_categories(r)
        for c in categories:
            texts[c].append(cats.get(c, ""))
    return [r["sid"] for r in rows], texts


def embed(texts_by_cat, model_name, batch_size=256, device=None):
    """Returns emb (N, C, D) float16 and mask (N, C) bool (False where category text is empty)."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device=device)
    cats = list(texts_by_cat)
    N = len(texts_by_cat[cats[0]])
    D = model.get_sentence_embedding_dimension()
    emb = np.zeros((N, len(cats), D), np.float16)
    mask = np.zeros((N, len(cats)), bool)
    for j, c in enumerate(cats):
        t = texts_by_cat[c]
        idx = [i for i, s in enumerate(t) if s.strip()]
        if idx:
            e = model.encode([t[i] for i in idx], batch_size=batch_size, show_progress_bar=True,
                             normalize_embeddings=True, convert_to_numpy=True)
            emb[idx, j] = e.astype(np.float16)
            mask[idx, j] = True
    return emb, mask


def hash_embed(texts_by_cat, dim=384):
    """Deterministic bag-of-words hashing embedding: used only for offline tests (no model download)."""
    import hashlib
    cats = list(texts_by_cat)
    N = len(texts_by_cat[cats[0]])
    emb = np.zeros((N, len(cats), dim), np.float16)
    mask = np.zeros((N, len(cats)), bool)
    for j, c in enumerate(cats):
        for i, s in enumerate(texts_by_cat[c]):
            toks = re.findall(r"\w+", s.lower())
            if not toks:
                continue
            v = np.zeros(dim, np.float32)
            for t in toks:
                h = int(hashlib.md5(t.encode()).hexdigest(), 16)
                v[h % dim] += 1 if (h >> 20) & 1 else -1
            emb[i, j] = (v / (np.linalg.norm(v) + 1e-6)).astype(np.float16)
            mask[i, j] = True
    return emb, mask
