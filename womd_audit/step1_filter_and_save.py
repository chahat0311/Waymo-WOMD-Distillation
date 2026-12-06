"""Step 1: stream WOMD shards, keep only scenes that have a WOMD-R record, save compact arrays.

Source per split: data/womd_shards/<split>/ if it holds TFRecords, otherwise Waymo's GCS bucket
(each shard is downloaded, parsed and deleted, so the full dataset never sits on disk).
Output: data/processed/<split>.npz, <split>_meta.csv, <split>_qa.jsonl

    python step1_filter_and_save.py                       # both splits, shard counts from config.py
    python step1_filter_and_save.py --split training --shards 50
    python step1_filter_and_save.py --shards 0            # 0 = all shards
"""
import argparse
import glob
import os

import config as C
from womd import preprocess


def womdr_dir(split):
    """Accept womdr_json/<split>/ or any sub-folder whose name contains train/val."""
    exact = os.path.join(C.WOMDR_DIR, split)
    if os.path.isdir(exact):
        return exact
    key = "train" if split == "training" else "val"
    cands = [d for d in glob.glob(os.path.join(C.WOMDR_DIR, "*")) if os.path.isdir(d) and key in os.path.basename(d).lower()]
    if not cands:
        raise SystemExit(f"WOMD-R annotations for '{split}' not found under {C.WOMDR_DIR}/")
    return sorted(cands)[0]


def source(split):
    local = os.path.join(C.SHARDS_DIR, split)
    if glob.glob(os.path.join(local, "*tfrecord*")):
        return local
    return C.GCS[split]


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--split", choices=["all"] + C.SPLITS, default="all")
ap.add_argument("--shards", type=int, default=None, help="shards per split (0 = all); default from config.py")
ap.add_argument("--workers", type=int, default=None)
args = ap.parse_args()

cfg = C.main_cfg()
if args.workers:
    cfg["preprocess"]["workers"] = args.workers
for split in (C.SPLITS if args.split == "all" else [args.split]):
    n = C.N_SHARDS[split] if args.shards is None else (args.shards or None)
    src = source(split)
    print(f"\n=== {split}: {n or 'all'} shards from {src}")
    preprocess.run(cfg, split, src, n, womdr_dir(split))
