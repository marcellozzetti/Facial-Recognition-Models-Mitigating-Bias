# run_ablation_B13_higherlr.ps1
# B13: lr-backbone=2e-4 (vs 5e-5 padrao) -- testa se backbone esta underfitting
# Base: mesma config que B5-q10 mas com learning rate maior no backbone
# Hipotese: audit mostrou Stage4 sep=0.9990 no A finetuned; backbone pode estar saturando
# antes do FiLM ter chance de modular corretamente.

$ErrorActionPreference = "Continue"
$REPO  = $PSScriptRoot
$OUT   = Join-Path $REPO "outputs\etapa2\ablation_B13_higherlr"
$LOGS  = Join-Path $OUT "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$SEED = 42
$TAG  = "B13_seed${SEED}"
$LOG  = Join-Path $LOGS "$TAG.log"

$ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "[$ts] INICIANDO $TAG" -ForegroundColor Cyan
Write-Host "Config: lr-backbone=2e-4 (vs 5e-5), 10 epochs, seed=$SEED" -ForegroundColor Cyan

$params = @(
    "pipelines/05_train_ablation.py",
    "--config-id",       "B",
    "--seed",            "$SEED",
    "--max-epochs",      "15",
    "--patience",        "7",
    "--batch-size",      "64",
    "--num-workers",     "4",
    "--lr-backbone",     "2e-4",
    "--lr-head",         "5e-5",
    "--weight-decay",    "1e-8",
    "--head-dropout",    "0.2",
    "--label-smoothing", "0.1",
    "--dataset-root",    "data/raw/bucket/fairface-img-margin025",
    "--train-labels",    "data/raw/fairface/train_labels.csv",
    "--val-labels",      "data/raw/fairface/val_labels.csv",
    "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
    "--output",          $OUT,
    "--use-quantile-norm",
    "--quantile-bins",   "10"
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
