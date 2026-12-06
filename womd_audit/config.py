"""Phase 1 (representation audit) configuration. Run every step from inside womd_audit/:
    cd womd_audit && bash run_phase1.sh

Outputs are written in the same formats the main pipeline (scripts/03-07) reads, so after Phase 1
you can continue with:
    python scripts/04_ladder.py --set paths.processed=womd_audit/data/processed paths.embeddings=womd_audit/embeddings
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(ROOT)
sys.path.insert(0, REPO)                       # import the shared `womd` library

# ----------------------------------------------------------------------------- paths
DATA = os.path.join(ROOT, "data")
SHARDS_DIR = os.path.join(DATA, "womd_shards")     # optional local TFRecords: womd_shards/<split>/*.tfrecord-*
WOMDR_DIR = os.path.join(DATA, "womdr_json")       # extracted WOMD-R: womdr_json/<training|validation_interactive>/
PROCESSED = os.path.join(DATA, "processed")        # step 1
FEATURES = os.path.join(DATA, "features")          # step 2
EMBEDDINGS = os.path.join(ROOT, "embeddings")      # step 3
RESULTS = os.path.join(ROOT, "results")            # steps 4-6

# Streamed straight from Waymo's bucket when no local shards exist (needs `gcloud auth login`).
# Check these against the bucket used in the exploration notebook.
GCS = {
    "training": "gs://waymo_open_dataset_motion_v_1_3_0/uncompressed/scenario/training",
    "validation_interactive": "gs://waymo_open_dataset_motion_v_1_3_0/uncompressed/scenario/validation_interactive",
}
SPLITS = ["training", "validation_interactive"]

# ----------------------------------------------------------------------------- step 1
N_SHARDS = {"training": 250, "validation_interactive": 150}   # None = all (1000 training shards, ~3 h)
WORKERS = 8
HIST_STEPS, FUT_STEPS = 11, 80                    # 1.1 s history, 8 s future @ 10 Hz
MAX_AGENTS, MAX_POLYLINES, POLY_POINTS, MAP_RADIUS = 32, 128, 10, 80.0
DELETE_RAW = True                                 # delete each streamed shard after parsing

# ----------------------------------------------------------------------------- step 3
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TEXT_BATCH = 256
CATEGORIES = ["env", "ego", "sur", "interaction", "intention"]
FUTURE_DERIVED = ["interaction", "intention"]

# ----------------------------------------------------------------------------- steps 4-6
MANEUVERS = ["straight", "left", "right", "stop"]  # 4-class label as in notebook C5 (lane change -> straight)
SEED = 0
BOOTSTRAP = 1000


def main_cfg():
    """The same settings in the format the shared library expects."""
    return {
        "paths": {"processed": PROCESSED, "embeddings": EMBEDDINGS, "results": RESULTS, "runs": os.path.join(ROOT, "runs")},
        "preprocess": {"hist_steps": HIST_STEPS, "fut_steps": FUT_STEPS, "max_agents": MAX_AGENTS,
                       "max_polylines": MAX_POLYLINES, "poly_points": POLY_POINTS, "map_radius": MAP_RADIUS,
                       "workers": WORKERS, "delete_raw": DELETE_RAW},
        "text": {"model": TEXT_MODEL, "batch_size": TEXT_BATCH, "categories": CATEGORIES},
    }


for _d in (PROCESSED, FEATURES, EMBEDDINGS, RESULTS):
    os.makedirs(_d, exist_ok=True)
