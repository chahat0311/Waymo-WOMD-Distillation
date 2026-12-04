#!/usr/bin/env bash
# Install dependencies. TensorFlow is NOT needed: we read TFRecords ourselves and only use Waymo's protobuf modules.
set -e
pip install -r requirements.txt
pip install --no-deps waymo-open-dataset-tf-2-12-0==1.6.7
python - <<'PY'
import torch
from waymo_open_dataset.protos import scenario_pb2  # noqa
print("waymo protos OK | torch", torch.__version__, "| CUDA:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY
command -v gsutil >/dev/null || command -v gcloud >/dev/null || echo "WARNING: install the Google Cloud CLI (gsutil/gcloud) to stream WOMD shards"
