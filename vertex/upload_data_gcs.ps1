# Upload FairFace datasets and precomputed files to GCS
# Run once before submitting Vertex AI jobs
#
# Usage: .\vertex\upload_data_gcs.ps1

$gcloud = "C:\Users\KABUM\AppData\Local\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"
$gsutil = "C:\Users\KABUM\AppData\Local\Google\Cloud SDK\google-cloud-sdk\bin\gsutil.cmd"
$bucket = "gs://fairface-training-data"
$root   = $PSScriptRoot | Split-Path -Parent  # repo root

Write-Host "=== Upload FairFace data to GCS ===" -ForegroundColor Cyan

# 1. Labels CSV
Write-Host "`n[1/4] Uploading labels..." -ForegroundColor Yellow
& $gsutil cp "$root\data\raw\fairface\train_labels.csv" "$bucket/datasets/fairface_labels/train_labels.csv"
& $gsutil cp "$root\data\raw\fairface\val_labels.csv"   "$bucket/datasets/fairface_labels/val_labels.csv"

# 2. FairFace margin025 images
Write-Host "`n[2/4] Uploading fairface_margin025 (~548MB)..." -ForegroundColor Yellow
& $gsutil -m cp -r "$root\data\raw\bucket\fairface-img-margin025" "$bucket/datasets/fairface_margin025"

# 3. FairFace margin125 images
Write-Host "`n[3/4] Uploading fairface_margin125 (~548MB)..." -ForegroundColor Yellow
& $gsutil -m cp -r "$root\data\raw\bucket\fairface-img-margin125" "$bucket/datasets/fairface_margin125"

# 4. Precomputed MST files
Write-Host "`n[4/4] Uploading precomputed MST files..." -ForegroundColor Yellow
& $gsutil cp "$root\outputs\etapa1\fairface_train_mst.parquet"              "$bucket/precomputed/fairface_train_mst.parquet"
& $gsutil cp "$root\outputs\etapa1\mst_extractor_v2\mst_vit_b16_seed42.pt" "$bucket/precomputed/mst_vit_b16_seed42.pt"

Write-Host "`n=== Upload complete ===" -ForegroundColor Green
Write-Host "Bucket contents:" -ForegroundColor Cyan
& $gsutil ls -l "$bucket/"
