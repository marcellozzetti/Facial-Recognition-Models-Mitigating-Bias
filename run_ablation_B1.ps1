# run_ablation_B1.ps1
# Config B1: ResNet + FiLM com z=0 (ablacao arquitetural)
# Papel: FiLM presente na arquitetura mas SEM sinal real de entrada
# Separa efeito da arquitetura FiLM do efeito do sinal z_mst
# Hipotese: B1 ~ A2 (baseline) → ganho de B2 vem do sinal, nao da arquitetura
# Seeds: 42, 1, 2 | margin125 | 40ep / patience=8

$ErrorActionPreference = "Stop"
$REPO  = $PSScriptRoot
$BASE  = Join-Path $REPO "outputs\etapa2\ablation_B1_film_zero"
$LOGS  = Join-Path $BASE "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$SEEDS = @(42, 1, 2)

Write-Host "=== Config B1: FiLM + z=0 (ablacao arquitetural) ===" -ForegroundColor Cyan
Write-Host "Seeds: $SEEDS | 40ep / patience=8 | margin125" -ForegroundColor Cyan
Write-Host "Saida: $BASE" -ForegroundColor Cyan

foreach ($seed in $SEEDS) {
    $jobTag = "B1_zero_seed${seed}"
    $log    = Join-Path $LOGS "${jobTag}.log"
    $ts     = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts] INICIANDO $jobTag" -ForegroundColor Cyan

    $params = @(
        "pipelines/05_train_ablation.py",
        "--config-id",      "B",
        "--seed",           "$seed",
        "--max-epochs",     "40",
        "--patience",       "8",
        "--batch-size",     "64",
        "--num-workers",    "4",
        "--lr-backbone",    "5e-5",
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
        "--zero-z"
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

Write-Host "`n=== B1 COMPLETO (3 seeds) ===" -ForegroundColor Green
