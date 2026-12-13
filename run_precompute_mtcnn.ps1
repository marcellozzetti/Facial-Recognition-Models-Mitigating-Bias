# run_precompute_mtcnn.ps1
# Pré-computa bounding boxes MTCNN para todas as imagens FairFace (treino + val)
# Pré-requisito para Model Guidance (--model-guidance flag no pipeline)
# Dependência: pip install facenet-pytorch

$ErrorActionPreference = "Continue"
$REPO = $PSScriptRoot
$LOG  = Join-Path $REPO "outputs\etapa2\logs\precompute_mtcnn.log"
New-Item -ItemType Directory -Force -Path (Split-Path $LOG) | Out-Null

$ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "[$ts] Pré-computando MTCNN bboxes..." -ForegroundColor Cyan

$params = @(
    "pipelines/09_precompute_mtcnn.py",
    "--dataset-root", "data/raw/bucket/fairface-img-margin125",
    "--train-labels", "data/raw/fairface/train_labels.csv",
    "--val-labels",   "data/raw/fairface/val_labels.csv",
    "--output",       "outputs/etapa2/mtcnn_bboxes.parquet",
    "--batch-size",   "64",
    "--device",       "cuda"
)

python -I @params 2>&1 | Tee-Object -FilePath $LOG

$ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "[$ts2] Concluído → outputs/etapa2/mtcnn_bboxes.parquet" -ForegroundColor Green
