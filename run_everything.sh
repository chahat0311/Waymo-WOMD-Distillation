#!/usr/bin/env bash
# Whole project, in order: Phase 1 audit -> Phase 2 teacher + stacking-leak test -> Phase 3 distillation
# -> Phase 4 ablations, report and figures. Resumable: re-run after any interruption and finished
# runs are skipped.
#   bash run_everything.sh                        # full run, shard counts from womd_audit/config.py
#   bash run_everything.sh --shards 50            # quicker first pass (args go to Phase 1 step 1)
#   QUICK=1 bash run_everything.sh --shards 50    # 1 seed, 15 epochs: a fast end-to-end check
#   SOTA=0 bash run_everything.sh                 # skip the MTR / Wayformer runs
#   PHASE1=1 bash run_everything.sh               # redo Phase 1 even if it already finished
# Phase 1 is skipped when womd_audit/results/PHASE1_SUMMARY.md exists, so an earlier Phase 1 run
# (and the shards it used) is kept as is. results/REPORT.md is refreshed after every phase.
set -e
cd "$(dirname "$0")"

# Phase 1 writes here; every later stage reads the same files.
S=(paths.processed=womd_audit/data/processed paths.embeddings=womd_audit/embeddings)
if [ -n "$QUICK" ]; then S+=(train.seeds=[0] train.epochs=15 generator.epochs=20 generator.folds=3); fi

report() { python scripts/06_report.py --set "${S[@]}" > /dev/null && echo ">>> results so far: results/REPORT.md"; }

echo "===== PHASE 1: representation audit ====="
if [ -f womd_audit/results/PHASE1_SUMMARY.md ] && [ -z "$PHASE1" ]; then
  echo "Phase 1 already done -> skipping (womd_audit/results/PHASE1_SUMMARY.md). Set PHASE1=1 to redo it."
else
  bash womd_audit/run_phase1.sh "$@"
fi

echo "===== PHASE 2: teacher + stacking-leak ladder ====="
python scripts/03_audit.py --set "${S[@]}"
python scripts/04_ladder.py --set "${S[@]}"                                              # all text, both archs
python scripts/04_ladder.py --archs mtr_lite --conds gold_gen insample_gen oof_gen --set generator.kind=knn "${S[@]}"   # retrieval generator
if [ "${SOTA:-1}" != "0" ]; then   # state-of-the-art re-implementations on the core conditions
  python scripts/04_ladder.py --archs mtr wayformer --conds motion_only gold_gold insample_gen oof_gen --set "${S[@]}"
fi

report
echo "===== PHASE 3: distillation into text-free students ====="
python scripts/05_distill.py --archs mtr_lite simple --set "${S[@]}"
if [ "${SOTA:-1}" != "0" ]; then python scripts/05_distill.py --archs mtr wayformer --set "${S[@]}"; fi

report
echo "===== PHASE 4: ablations ====="
# which Q&A category carries the signal? teacher (gold text) with one category at a time
for c in intention interaction env ego sur; do
  python scripts/04_ladder.py --archs mtr_lite --conds gold_gold --cats "$c" --set "${S[@]}"
done
# future-derived text only: full ladder + distillation
python scripts/04_ladder.py --archs mtr_lite --cats interaction intention --set "${S[@]}"
python scripts/05_distill.py --archs mtr_lite --cats interaction intention --set "${S[@]}"

echo "===== REPORT ====="
python scripts/06_report.py --set "${S[@]}"
python scripts/07_qualitative.py --arch mtr_lite --variant repr+traj --set "${S[@]}"
if [ "${SOTA:-1}" != "0" ]; then python scripts/07_qualitative.py --arch mtr --variant repr+traj --set "${S[@]}"; fi
echo "Done -> womd_audit/results/PHASE1_SUMMARY.md and results/REPORT.md (+ figures in both folders)"
