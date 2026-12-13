# run_ablation_C1_baseline.ps1
# C1: CLIP ViT-B/16 + FiLM baseline (bloco 11, padrao)
# Dataset: fairface-img-margin125 (crop 125% — mais contexto facial)

$ErrorActionPreference = "Continue"
$REPO  = $PSScriptRoot
$OUT   = Join-Path $REPO "outputs\etapa2\ablation_C1_baseline"
$LOGS  = Join-Path $OUT "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$SEED = 42
$TAG  = "C1_seed${SEED}"
$LOG  = Join-Path $LOGS "$TAG.log"

$ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "[$ts] INICIANDO $TAG" -ForegroundColor Cyan
Write-Host "Config: CLIP + FiLM bloco 11 (baseline), 15 epochs, seed=$SEED, dataset=margin125" -ForegroundColor Cyan

$params = @(
    "pipelines/05_train_ablation.py",
    "--config-id",        "C",
    "--seed",             "$SEED",
    "--max-epochs",       "15",
    "--patience",         "7",
    "--batch-size",       "64",
    "--num-workers",      "4",
    "--lr-backbone",      "5e-6",
    "--lr-head",          "5e-5",
    "--weight-decay",     "1e-8",
    "--head-dropout",     "0.2",
    "--label-smoothing",  "0.1",
    "--dataset-root",     "data/raw/bucket/fairface-img-margin125",
    "--train-labels",     "data/raw/fairface/train_labels.csv",
    "--val-labels",       "data/raw/fairface/val_labels.csv",
    "--mst-predictions",  "outputs/etapa1/fairface_train_mst.parquet",
    "--output",           $OUT,
    "--use-quantile-norm",
    "--quantile-bins",    "10"
)

python -I @params 2>&1 | Tee-Object -FilePath $LOG

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERRO $TAG (exit $LASTEXITCODE)" -ForegroundColor Red
    exit $LASTEXITCODE
}

$ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "[$ts2] CONCLUIDO $TAG" -ForegroundColor Green
Write-Host "Checkpoint: $OUT"
Write-Host "Log:        $LOG"
