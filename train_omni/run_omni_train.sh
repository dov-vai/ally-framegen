#!/usr/bin/env bash
set -euo pipefail

FP_EPOCHS="${FP_EPOCHS:-42}"
QAT_EPOCHS="${QAT_EPOCHS:-14}"
BATCH_SIZE="${BATCH_SIZE:-24}"
WORKERS="${WORKERS:-10}"
EPOCH_SAMPLES="${EPOCH_SAMPLES:-24000}"
LR="${LR:-5e-4}"
QAT_LR="${QAT_LR:-4e-5}"

echo "[omni-train] Starting XDNA-Omni v1 (Fused 720p->1080p SR + 2x/3x/4x VFI) at $(date -Iseconds)"
echo "[omni-train] Config: bs=${BATCH_SIZE} workers=${WORKERS} ep=${FP_EPOCHS}+${QAT_EPOCHS} samples/ep=${EPOCH_SAMPLES}"

ls -lh /workspace/data_sr/packed/ /workspace/data/packed/

RESUME_ARGS=()
if [ -n "${RESUME:-}" ]; then
  RESUME_ARGS=(--resume "${RESUME}")
fi

python3 -u /workspace/src_omni/train_omni.py \
  --sr-data-dir /workspace/data_sr/packed \
  --vfi-data-dir /workspace/data/packed \
  --out-dir /workspace/runs/xdna_omni_v1 \
  --batch-size "${BATCH_SIZE}" \
  --workers "${WORKERS}" \
  --epoch-samples "${EPOCH_SAMPLES}" \
  --fp-epochs "${FP_EPOCHS}" \
  --qat-epochs "${QAT_EPOCHS}" \
  --lr "${LR}" \
  --qat-lr "${QAT_LR}" \
  "${RESUME_ARGS[@]}"

echo "[omni-train] Finished cleanly at $(date -Iseconds)"
ls -lh /workspace/runs/xdna_omni_v1/
