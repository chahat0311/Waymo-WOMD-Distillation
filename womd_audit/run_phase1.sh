#!/usr/bin/env bash
# Phase 1 end to end. Run from anywhere:  bash womd_audit/run_phase1.sh
# Extra args go to step 1, e.g.  bash womd_audit/run_phase1.sh --shards 50
set -e
cd "$(dirname "$0")"
python step1_filter_and_save.py "$@"
python step2_extract_features.py
python step3_embed_text.py
python step4_probe.py
python step5_complementarity.py
python step6_visualize.py
echo "Phase 1 done -> womd_audit/results/PHASE1_SUMMARY.md"
