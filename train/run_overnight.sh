#!/usr/bin/env bash
set -euo pipefail

FP_EPOCHS="${FP_EPOCHS:-65}"
QAT_EPOCHS="${QAT_EPOCHS:-15}"
BATCH_SIZE="${BATCH_SIZE:-64}"
WORKERS="${WORKERS:-8}"

echo "[overnight] Starting XDNA-VFI overnight pipeline at $(date -Iseconds)"
echo "[overnight] Config: batch_size=${BATCH_SIZE}, workers=${WORKERS}, fp_epochs=${FP_EPOCHS}, qat_epochs=${QAT_EPOCHS}"

# 1. Finish downloading danjacobellis/vimeo1080p (resumes cleanly via CloudFront; bounded 20m wait)
if [ ! -f /workspace/data/packed/seq7_train.idx.npy ]; then
  echo "[overnight] Ensuring danjacobellis/vimeo1080p download completes (up to 20 min)..."
  HF_HUB_DISABLE_XET=1 timeout 1200 python3 -u -c '
import time
from huggingface_hub import snapshot_download
t0 = time.time()
p = snapshot_download(
    repo_id="danjacobellis/vimeo1080p",
    repo_type="dataset",
    local_dir="/workspace/data/raw/vimeo1080p",
    max_workers=8,
)
print(f"[overnight] vimeo1080p downloaded in {time.time()-t0:.1f}s -> {p}", flush=True)
' || echo "[overnight] WARNING: vimeo1080p download timed out or partial; packing whatever shards are present."

  N_PARQ=$(ls /workspace/data/raw/vimeo1080p/data/*.parquet 2>/dev/null | wc -l || echo 0)
  echo "[overnight] Found ${N_PARQ} vimeo1080p parquet shards; packing..."
  if [ "${N_PARQ}" -gt 0 ]; then
    python3 -u /workspace/src/pack_data.py --only 1080p --workers 6 || true
    if [ -f /workspace/data/packed/seq7_train.idx.npy ]; then
      rm -rf /workspace/data/raw/vimeo1080p
      echo "[overnight] Cleaned up raw vimeo1080p parquets."
    fi
  fi
fi

ls -lh /workspace/data/packed/

# 2. Launch full 2-phase training (eager channels_last BF16 @ ~328 samp/s -> Power-of-Two XINT8 QAT -> ONNX export!)
python3 -u /workspace/src/train.py \
  --data-dir /workspace/data/packed \
  --out-dir /workspace/runs/xdna_vfi_v1 \
  --batch-size "${BATCH_SIZE}" \
  --workers "${WORKERS}" \
  --fp-epochs "${FP_EPOCHS}" \
  --qat-epochs "${QAT_EPOCHS}" \
  --no-compile

echo "[overnight] Finished cleanly at $(date -Iseconds)"
ls -lh /workspace/runs/xdna_vfi_v1/
