"""Embed WOMD-R Q&A per category with a frozen sentence encoder.
    python scripts/02_embed_text.py            # sentence-transformers (downloads the model once)
    python scripts/02_embed_text.py --hash     # offline hashing embedding (tests only)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from womd import config, text  # noqa: E402

p = config.parser(__doc__)
p.add_argument("--hash", action="store_true")
args = p.parse_args()
cfg = config.from_args(args)
cats = cfg["text"]["categories"]

for split in ("training", "validation_interactive"):
    qa = os.path.join(cfg["paths"]["processed"], f"{split}_qa.jsonl")
    if not os.path.exists(qa):
        print("skip", split); continue
    sids, texts = text.load_texts(qa, cats)
    if args.hash:
        emb, mask = text.hash_embed(texts)
    else:
        emb, mask = text.embed(texts, cfg["text"]["model"], cfg["text"]["batch_size"])
    out = os.path.join(cfg["paths"]["embeddings"], f"{split}.npz")
    np.savez(out, sid=np.array(sids), emb=emb, mask=mask, categories=np.array(cats))
    cover = {c: f"{m:.2f}" for c, m in zip(cats, mask.mean(0))}
    print(f"[{split}] {emb.shape} saved -> {out}; category coverage {cover}")
