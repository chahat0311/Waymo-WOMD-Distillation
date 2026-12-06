"""Step 3: embed WOMD-R Q&A with a frozen sentence transformer (all-MiniLM-L6-v2, 384-d).

One embedding per category (env, ego, sur, interaction, intention) plus one for all text joined.
Output: embeddings/<split>.npz   sid, emb (N,C,384), mask (N,C), categories, all_text (N,384)
(same format the main pipeline reads).

    python step3_embed_text.py            # downloads the model once (~90 MB)
    python step3_embed_text.py --hash     # offline hashing embedding, for tests only
"""
import argparse
import os

import numpy as np

import config as C
from womd import text

ap = argparse.ArgumentParser()
ap.add_argument("--hash", action="store_true")
args = ap.parse_args()

for split in C.SPLITS:
    qa = os.path.join(C.PROCESSED, f"{split}_qa.jsonl")
    if not os.path.exists(qa):
        print("missing", qa, "- run step 1 first"); continue
    sids, texts = text.load_texts(qa, C.CATEGORIES)
    joined = {"all_text": [" ".join(t[i] for t in texts.values()) for i in range(len(sids))]}
    if args.hash:
        emb, mask = text.hash_embed(texts)
        allt, _ = text.hash_embed(joined)
    else:
        emb, mask = text.embed(texts, C.TEXT_MODEL, C.TEXT_BATCH)
        allt, _ = text.embed(joined, C.TEXT_MODEL, C.TEXT_BATCH)
    np.savez(os.path.join(C.EMBEDDINGS, f"{split}.npz"), sid=np.array(sids), emb=emb, mask=mask,
             categories=np.array(C.CATEGORIES), all_text=allt[:, 0])
    cover = ", ".join(f"{c} {m:.0%}" for c, m in zip(C.CATEGORIES, mask.mean(0)))
    print(f"[{split}] {len(sids)} scenes embedded | coverage: {cover}")
