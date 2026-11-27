# Config C (CLIP ViT-B/16 + FiLM) — 3 seeds × 50 épocas
# CLIP ViT-B/16 (~86M params) como backbone; FiLM condicionado em z_mst (10-dim).
# Config C original da metodologia (Radford et al. 2021 + Perez et al. AAAI 2018).
$ErrorActionPreference = "Stop"
$REPO = $PSScriptRoot
$OUT   = Join-Path $REPO "outputs\etapa2\ablation_C_full"
$LOGS  = Join-Path $OUT "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$SEEDS = @(42, 1, 2)
$total = $SEEDS.Count
$i = 0

Write-Host "=== Config C (CLIP ViT-B/16 + FiLM) — 3 seeds x 50 epocas ===" -ForegroundColor Cyan
Write-Host "Saida: $OUT" -ForegroundColor Cyan

foreach ($seed in $SEEDS) {
    $i++
    $tag = "C_seed$seed"
    $log = Join-Path $LOGS "$tag.log"
    $ts  = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$i/$total] INICIANDO $tag | $ts" -ForegroundColor Cyan

    $params = @(
        "pipelines/05_train_ablation.py",
        "--config-id",        "C",
        "--seed",             "$seed",
        "--max-epochs",       "50",
        "--patience",         "999",
        "--batch-size",       "64",
        "--num-workers",      "4",
        "--lr-backbone",      "5e-5",
        "--lr-head",          "5e-5",
        "--weight-decay",     "1e-8",
        "--head-dropout",     "0.2",
        "--label-smoothing",  "0.1",
        "--dataset-root",     "data/raw/bucket/fairface-img-margin025",
        "--train-labels",     "data/raw/fairface/train_labels.csv",
        "--val-labels",       "data/raw/fairface/val_labels.csv",
        "--mst-predictions",  "outputs/etapa1/fairface_train_mst.parquet",
        "--output",           $OUT
    )

    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & python -I @params 2>&1 | Tee-Object -FilePath $log
    $ErrorActionPreference = $prevEAP

    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERRO em $tag (exit $LASTEXITCODE) - abortando." -ForegroundColor Red
        exit $LASTEXITCODE
    }
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$i/$total] CONCLUIDO $tag  $ts2" -ForegroundColor Green
    Write-Host ""
}

Write-Host "=== ABLATION C COMPLETO ===" -ForegroundColor Green
Write-Host "Checkpoints: $OUT"
Write-Host "Logs:        $LOGS"
