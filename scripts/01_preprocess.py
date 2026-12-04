"""Stream WOMD shards, keep WOMD-R scenes, write compact arrays.
    python scripts/01_preprocess.py                      # both splits, shard counts from config
    python scripts/01_preprocess.py --split training --set preprocess.train_shards=50
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from womd import config, preprocess  # noqa: E402

p = config.parser(__doc__)
p.add_argument("--split", default="all", choices=["all", "training", "validation_interactive"])
args = p.parse_args()
cfg = config.from_args(args)
P, paths = cfg["preprocess"], cfg["paths"]

if args.split in ("all", "validation_interactive"):
    preprocess.run(cfg, "validation_interactive", paths["womd_val"], P["val_shards"],
                   os.path.join(paths["womdr_dir"], "validation_interactive"))
if args.split in ("all", "training"):
    preprocess.run(cfg, "training", paths["womd_train"], P["train_shards"],
                   os.path.join(paths["womdr_dir"], "training"))
