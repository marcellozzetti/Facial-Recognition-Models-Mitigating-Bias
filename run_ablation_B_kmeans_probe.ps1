# run_ablation_B_kmeans_probe.ps1 - Config B kmeans-norm, seed 42, 10 epocas (sonda)
$ErrorActionPreference = "Stop"
$REPO = $PSScriptRoot
$OUT   = Join-Path $REPO "outputs\etapa2\ablation_B_kmeans_probe"
$LOGS  = Join-Path $OUT "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

Write-Host "=== Config B KMEANS NORM (sonda 10 epocas, seed 42) ===" -ForegroundColor Cyan
Write-Host "Saida: $OUT" -ForegroundColor Cyan

$tag = "cfgB_seed42_probe"
$log = Join-Path $LOGS "$tag.log"
$ts  = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "INICIANDO $tag | $ts" -ForegroundColor Cyan

$params = @(
    "pipelines/05_train_ablation.py",
    "--config-id", "B",
    "--seed", "42",
    "--max-epochs", "10",
    "--patience", "999",
    "--batch-size", "64",
    "--num-workers", "4",
    "--lr-backbone", "5e-5",
    "--lr-head", "5e-5",
    "--weight-decay", "1e-8",
    "--head-dropout", "0.2",
    "--label-smoothing", "0.1",
    "--use-kmeans-norm",
    "--kmeans-k", "7",
    "--dataset-root", "data/raw/bucket/fairface-img-margin025",
    "--train-labels", "data/raw/fairface/train_labels.csv",
    "--val-labels",   "data/raw/fairface/val_labels.csv",
    "--output", $OUT,
    "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet"
)

$prevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& python -I @params 2>&1 | Tee-Object -FilePath $log
$ErrorActionPreference = $prevEAP

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERRO (exit $LASTEXITCODE)" -ForegroundColor Red
    exit $LASTEXITCODE
}
$ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "CONCLUIDO $tag | $ts2" -ForegroundColor Green
