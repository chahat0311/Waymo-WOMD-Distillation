#!/usr/bin/env bash
# Full pipeline. Resumable: re-run after an interruption. Extra args are passed as config overrides,
# e.g.  bash scripts/run_all.sh preprocess.train_shards=100
set -e
cd "$(dirname "$0")/.."
S=("$@")
python scripts/01_preprocess.py --set "${S[@]}"
python scripts/02_embed_text.py --set "${S[@]}"
python scripts/03_audit.py --set "${S[@]}"
python scripts/04_ladder.py --set "${S[@]}"                                       # all text, mlp generator
python scripts/04_ladder.py --cats interaction intention --archs mtr_lite --set "${S[@]}"   # future-derived text only
python scripts/04_ladder.py --archs mtr_lite --conds gold_gen insample_gen oof_gen --set generator.kind=knn "${S[@]}"   # retrieval generator
python scripts/05_distill.py --archs mtr_lite simple --set "${S[@]}"
python scripts/06_report.py --set "${S[@]}"
python scripts/07_qualitative.py --arch mtr_lite --variant repr+traj --set "${S[@]}"
