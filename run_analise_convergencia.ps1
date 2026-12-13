# run_analise_convergencia.ps1
# Analise de Convergencia: justifica empiricamente max_epochs=40 e patience=8
# Rodamos 50ep com patience=50 (sem early stop) para observar convergencia real
# Prechelt (1996): patience = 20% de max_epochs -> patience=8 para 40ep
#
# Runs: Baseline (A, sem FiLM) + B2 (z_mst quantile) x margin025 + margin125
# seed=42 apenas (calibracao de hiperparametros, nao ablacao principal)

$ErrorActionPreference = "Stop"
$REPO  = $PSScriptRoot
$BASE  = Join-Path $REPO "outputs\etapa2\analise_convergencia"
$LOGS  = Join-Path $BASE "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$DATA_025 = "data/raw/bucket/fairface-img-margin025"
$DATA_125 = "data/raw/bucket/fairface-img-margin125"
$TRAIN_CSV = "data/raw/fairface/train_labels.csv"
$VAL_CSV   = "data/raw/fairface/val_labels.csv"
$MST_PREDS = "outputs/etapa1/fairface_train_mst.parquet"

Write-Host "=== Analise de Convergencia ===" -ForegroundColor Cyan
Write-Host "50 epocas, sem early stop (patience=50)" -ForegroundColor Cyan
Write-Host "Objetivo: justificar empiricamente max_epochs=40 e patience=8" -ForegroundColor Cyan
Write-Host "Saida: $BASE" -ForegroundColor Cyan

$RUNS = @(
    @{ Tag="conv_A1_m025"; ConfigId="A"; DataRoot=$DATA_025; ExtraFlags=@() },
    @{ Tag="conv_A2_m125"; ConfigId="A"; DataRoot=$DATA_125; ExtraFlags=@() },
    @{ Tag="conv_B2_m025"; ConfigId="B"; DataRoot=$DATA_025; ExtraFlags=@("--use-quantile-norm","--quantile-bins","10") },
    @{ Tag="conv_B2_m125"; ConfigId="B"; DataRoot=$DATA_125; ExtraFlags=@("--use-quantile-norm","--quantile-bins","10") }
)

foreach ($run in $RUNS) {
    $tag    = $run.Tag
    $vOut   = Join-Path $BASE $tag
    $log    = Join-Path $LOGS "${tag}_seed42.log"
    New-Item -ItemType Directory -Force -Path $vOut | Out-Null
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts] INICIANDO $tag" -ForegroundColor Cyan

    $params = @(
        "pipelines/05_train_ablation.py",
        "--config-id",      $run.ConfigId,
        "--seed",           "42",
        "--max-epochs",     "50",
        "--patience",       "50",
        "--batch-size",     "64",
        "--num-workers",    "4",
        "--lr-backbone",    "5e-5",
        "--lr-head",        "5e-5",
        "--weight-decay",   "1e-8",
        "--head-dropout",   "0.2",
        "--label-smoothing","0.1",
        "--dataset-root",   $run.DataRoot,
        "--train-labels",   $TRAIN_CSV,
        "--val-labels",     $VAL_CSV,
        "--mst-predictions",$MST_PREDS,
        "--output",         $vOut
    ) + $run.ExtraFlags

    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & python -I @params 2>&1 | Tee-Object -FilePath $log
    $ErrorActionPreference = $prevEAP

    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERRO em $tag (exit $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts2] CONCLUIDO $tag" -ForegroundColor Green
}

Write-Host "`n=== ANALISE DE CONVERGENCIA COMPLETA ===" -ForegroundColor Green
Write-Host "Analise as curvas de val_f1_macro por epoca para justificar 40ep/patience=8"
Write-Host "Logs: $LOGS"
