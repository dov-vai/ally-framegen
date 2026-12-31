#!/usr/bin/env bash
set -euo pipefail

FP_EPOCHS="${FP_EPOCHS:-45}"
QAT_EPOCHS="${QAT_EPOCHS:-12}"
POLISH_EPOCHS="${POLISH_EPOCHS:-0}"
BATCH_SIZE="${BATCH_SIZE:-24}"
WORKERS="${WORKERS:-10}"
EPOCH_SAMPLES="${EPOCH_SAMPLES:-24000}"
LR="${LR:-5e-4}"

echo "[sr-train] Starting XDNA-TSR-1.5x (720p->1080p) pipeline at $(date -Iseconds)"
echo "[sr-train] Config: bs=${BATCH_SIZE} workers=${WORKERS} ep=${FP_EPOCHS}+${QAT_EPOCHS}+${POLISH_EPOCHS} samples/ep=${EPOCH_SAMPLES}"

# 1. Download & pack lossless PNG datasets (REDS + PC Video Game SR + LSDIR 2K)
python3 -u /workspace/src_sr/pack_sr_data.py \
  --raw-dir /workspace/data_sr/raw \
  --out-dir /workspace/data_sr/packed \
  --workers 12 \
  --lsdir-shards 24

ls -lh /workspace/data_sr/packed/

# 2. Run 3-phase training (FP BF16 -> Power-of-Two XINT8 QAT -> Frozen-Scale Polish -> ONNX Export)
python3 -u /workspace/src_sr/train_sr.py \
  --data-dir /workspace/data_sr/packed \
  --out-dir /workspace/runs/xdna_tsr_15x_v1 \
  --batch-size "${BATCH_SIZE}" \
  --workers "${WORKERS}" \
  --epoch-samples "${EPOCH_SAMPLES}" \
  --fp-epochs "${FP_EPOCHS}" \
  --qat-epochs "${QAT_EPOCHS}" \
  --polish-epochs "${POLISH_EPOCHS}" \
  --lr "${LR}" \
  --qat-lr "${QAT_LR:-3.5e-5}"

echo "[sr-train] Finished cleanly at $(date -Iseconds)"
ls -lh /workspace/runs/xdna_tsr_15x_v1/
