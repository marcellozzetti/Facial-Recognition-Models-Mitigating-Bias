# run_ablation_C1.ps1
# Config C1: CLIP ViT-B/16 + FiLM bloco 11 (ultimo transformer block)
# Papel: contribuicao principal — CLIP com conditioning MST no bloco mais profundo
# seed=42: pilot F1=0.7700 @ep=6 (15ep) — reaproveitavel (pico <ep10, early stop ~ep14)
# Seeds: 1, 2 novos + 42 referenciavel do pilot; aqui rodamos todos 3 padronizado
# 40ep / patience=8 | lr_backbone=5e-6 (fine-tuning conservador CLIP)

$ErrorActionPreference = "Stop"
$REPO  = $PSScriptRoot
$BASE  = Join-Path $REPO "outputs\etapa2\ablation_C1_clip_film11"
$LOGS  = Join-Path $BASE "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$SEEDS = @(42, 1, 2)

Write-Host "=== Config C1: CLIP + FiLM bloco 11 ===" -ForegroundColor Cyan
Write-Host "Seeds: $SEEDS | 40ep / patience=8 | margin125 | lr_bb=5e-6" -ForegroundColor Cyan
Write-Host "Saida: $BASE" -ForegroundColor Cyan

foreach ($seed in $SEEDS) {
    $jobTag = "C1_film11_seed${seed}"
    $log    = Join-Path $LOGS "${jobTag}.log"
    $ts     = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts] INICIANDO $jobTag" -ForegroundColor Cyan

    $params = @(
        "pipelines/05_train_ablation.py",
        "--config-id",      "C",
        "--seed",           "$seed",
        "--max-epochs",     "40",
        "--patience",       "8",
        "--batch-size",     "64",
        "--num-workers",    "4",
        "--lr-backbone",    "5e-6",
        "--lr-head",        "5e-5",
        "--weight-decay",   "1e-8",
        "--head-dropout",   "0.2",
        "--label-smoothing","0.1",
        "--dataset-root",   "data/raw/bucket/fairface-img-margin125",
        "--train-labels",   "data/raw/fairface/train_labels.csv",
        "--val-labels",     "data/raw/fairface/val_labels.csv",
        "--mst-predictions","outputs/etapa1/fairface_train_mst.parquet",
        "--output",         $BASE,
        "--use-quantile-norm",
        "--quantile-bins",  "10",
        "--clip-film-block","11"
    )

    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & python -I @params 2>&1 | Tee-Object -FilePath $log
    $ErrorActionPreference = $prevEAP

    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERRO em $jobTag (exit $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts2] CONCLUIDO $jobTag" -ForegroundColor Green
}

Write-Host "`n=== C1 COMPLETO (3 seeds) ===" -ForegroundColor Green
