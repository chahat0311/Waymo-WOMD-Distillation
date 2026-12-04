#!/usr/bin/env bash
# Offline end-to-end smoke test on synthetic WOMD-format data (CPU, a few minutes). Needs the Waymo protos (00_setup.sh).
set -e
cd "$(dirname "$0")/.."
D=${1:-/tmp/womd_synth}
rm -rf "$D"
python tests/make_synthetic.py --out "$D" --train 400 --val 200
S=(paths.womd_train=$D/womd/training paths.womd_val=$D/womd/validation_interactive paths.womdr_dir=$D/womdr_json
   paths.processed=$D/processed paths.embeddings=$D/emb paths.runs=$D/runs paths.results=$D/results
   preprocess.workers=2 preprocess.max_polylines=48 train.epochs=2 train.seeds=[0] generator.epochs=3 generator.folds=2)
python scripts/01_preprocess.py --set "${S[@]}"
python scripts/02_embed_text.py --hash --set "${S[@]}"
python scripts/03_audit.py --set "${S[@]}"
python scripts/04_ladder.py --set "${S[@]}"
python scripts/04_ladder.py --archs simple --conds insample_gen oof_gen --set generator.kind=knn "${S[@]}"
python scripts/05_distill.py --archs mtr_lite simple --set "${S[@]}"
python scripts/06_report.py --set "${S[@]}"
python scripts/07_qualitative.py --arch mtr_lite --variant repr --set "${S[@]}"
echo "SMOKE TEST PASSED -> $D/results/REPORT.md"
