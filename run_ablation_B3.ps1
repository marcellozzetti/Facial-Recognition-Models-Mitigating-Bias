# run_ablation_B3.ps1
# Config B3: ResNet + FiLM + z_mst whitening por grupo racial (μ_r)
# ATENCAO: usa labels raciais para centralizar z! Nao é a contribuicao real.
# Papel: referencia teorica (upper bound) — valida que a arquitetura FiLM funciona
#        quando o sinal é otimamente alinhado por grupo racial
# Interpretacao na tese: B3 >> B2 → potencial existente; B3 nao é deployavel
# Seeds: 42, 1, 2 | margin125 | 40ep / patience=8

$ErrorActionPreference = "Stop"
$REPO  = $PSScriptRoot
$BASE  = Join-Path $REPO "outputs\etapa2\ablation_B3_whitening_upper"
$LOGS  = Join-Path $BASE "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$SEEDS = @(42, 1, 2)

Write-Host "=== Config B3: whitening por raca (upper bound teorico) ===" -ForegroundColor Yellow
Write-Host "AVISO: usa labels raciais — nao eh a contribuicao principal" -ForegroundColor Yellow
Write-Host "Seeds: $SEEDS | 40ep / patience=8 | margin125" -ForegroundColor Cyan
Write-Host "Saida: $BASE" -ForegroundColor Cyan

foreach ($seed in $SEEDS) {
    $jobTag = "B3_white_seed${seed}"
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
        "--use-whitening",
        "--use-quantile-norm",
        "--quantile-bins",  "10"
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

Write-Host "`n=== B3 COMPLETO (3 seeds) ===" -ForegroundColor Green
