#!/bin/bash
set -euo pipefail

GCS_BUCKET="${GCS_BUCKET:-gs://fairface-training-data}"
CONFIG_ID="${CONFIG_ID:-D}"
SEED="${SEED:-42}"
MARGIN="${MARGIN:-025}"
USE_FILM="${USE_FILM:-0}"
USE_GROUPDRO="${USE_GROUPDRO:-0}"

echo "[wrapper] CONFIG_ID=$CONFIG_ID SEED=$SEED MARGIN=$MARGIN USE_FILM=$USE_FILM USE_GROUPDRO=$USE_GROUPDRO"
python -c "import pyarrow; print('[wrapper] pyarrow OK:', pyarrow.__version__)" 2>&1 || \
python -c "import fastparquet; print('[wrapper] fastparquet OK (pyarrow unavailable)')" 2>&1 || \
echo "[wrapper] WARN: neither pyarrow nor fastparquet importable"

# ── Download data from GCS ─────────────────────────────────────────────────────
DATA_DIR="/tmp/data"
mkdir -p "$DATA_DIR"

echo "[wrapper] Downloading labels..."
gsutil -m cp -r "${GCS_BUCKET}/datasets/fairface_labels" "$DATA_DIR/"

echo "[wrapper] Downloading fairface_margin${MARGIN}..."
gsutil -m cp -r "${GCS_BUCKET}/datasets/fairface_margin${MARGIN}" "$DATA_DIR/"

if [ "$USE_FILM" = "1" ] || [ "$USE_GROUPDRO" = "1" ]; then
  echo "[wrapper] Downloading MST precomputed files..."
  gsutil -m cp -r "${GCS_BUCKET}/precomputed" "$DATA_DIR/"
  echo "[wrapper] precomputed dir contents:"
  ls -lh "$DATA_DIR/precomputed/" 2>&1 || echo "[wrapper] WARN: precomputed dir not found!"
  if [ ! -f "$DATA_DIR/precomputed/fairface_train_mst.parquet" ]; then
    echo "[wrapper] FATAL: MST parquet not found, trying flat copy..."
    gsutil cp "${GCS_BUCKET}/precomputed/fairface_train_mst.parquet" "$DATA_DIR/precomputed/fairface_train_mst.parquet"
  fi
fi

# ── Build command ──────────────────────────────────────────────────────────────
# Always use /tmp/outputs — AIP_MODEL_DIR is a GCS path that Python cannot write to directly
OUTPUT_DIR="/tmp/outputs"
mkdir -p "$OUTPUT_DIR"

CMD=(
  python pipelines/05_train_ablation.py
  --config-id "$CONFIG_ID" --seed "$SEED"
  --max-epochs 40 --patience 8
  --batch-size 16 --num-workers 4
  --lr-backbone 2e-6 --lr-head 5e-5
  --weight-decay 1e-8 --head-dropout 0.2 --label-smoothing 0.1
  --train-labels "$DATA_DIR/fairface_labels/train_labels.csv"
  --val-labels   "$DATA_DIR/fairface_labels/val_labels.csv"
  --siglip-model-id google/siglip-so400m-patch14-224
  --siglip-film-block 26
  --dataset-root "$DATA_DIR/fairface_margin${MARGIN}"
  --output "$OUTPUT_DIR"
  --amp
)

if [ "$USE_FILM" = "1" ]; then
  CMD+=(
    --mst-predictions "$DATA_DIR/precomputed/fairface_train_mst.parquet"
    --use-siglip-film --use-quantile-norm --quantile-bins 10
  )
elif [ "$USE_GROUPDRO" = "1" ]; then
  CMD+=(
    --mst-predictions "$DATA_DIR/precomputed/fairface_train_mst.parquet"
    --use-quantile-norm --quantile-bins 10
    --use-groupdro --groupdro-eta 0.01 --groupdro-bins 10
  )
else
  CMD+=(--zero-z)
fi

echo "[wrapper] Running: ${CMD[*]}"
"${CMD[@]}"

# ── Upload outputs to GCS ──────────────────────────────────────────────────────
GCS_OUTPUT="${AIP_MODEL_DIR:-${GCS_BUCKET}/outputs/ablation_D${CONFIG_ID}_seed${SEED}}"
echo "[wrapper] Uploading outputs to $GCS_OUTPUT..."
gsutil -m cp -r "$OUTPUT_DIR/" "$GCS_OUTPUT/"
echo "[wrapper] Upload complete."
