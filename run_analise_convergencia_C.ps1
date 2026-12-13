# run_analise_convergencia_C.ps1
# Analise de Convergencia — Config C (CLIP ViT-B/16 + FiLM)
# Mesmo objetivo: justificar empiricamente max_epochs=40 e patience=8 para backbone CLIP
# Config C usa lr_backbone=5e-6 (10x menor que A/B) — curva de convergencia pode diferir
#
# Runs: C1 (FiLM bloco 11) x margin025 + margin125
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

Write-Host "=== Analise de Convergencia - Config C (CLIP + FiLM) ===" -ForegroundColor Cyan
Write-Host "50 epocas, sem early stop (patience=50)" -ForegroundColor Cyan
Write-Host "Objetivo: justificar 40ep/patience=8 para backbone CLIP ViT-B/16" -ForegroundColor Cyan
Write-Host "Saida: $BASE" -ForegroundColor Cyan

$RUNS = @(
    @{ Tag="conv_C1_m025"; DataRoot=$DATA_025 },
    @{ Tag="conv_C1_m125"; DataRoot=$DATA_125 }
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
        "--config-id",      "C",
        "--seed",           "42",
        "--max-epochs",     "50",
        "--patience",       "50",
        "--batch-size",     "64",
        "--num-workers",    "4",
        "--lr-backbone",    "5e-6",
        "--lr-head",        "5e-5",
        "--weight-decay",   "1e-8",
        "--head-dropout",   "0.2",
        "--label-smoothing","0.1",
        "--dataset-root",   $run.DataRoot,
        "--train-labels",   $TRAIN_CSV,
        "--val-labels",     $VAL_CSV,
        "--mst-predictions",$MST_PREDS,
        "--use-quantile-norm",
        "--quantile-bins",  "10",
        "--clip-film-block","11",
        "--output",         $vOut
    )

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

Write-Host "`n=== ANALISE DE CONVERGENCIA C COMPLETA ===" -ForegroundColor Green
Write-Host "Analise as curvas de val_f1_macro por epoca para confirmar 40ep/patience=8 para CLIP"
Write-Host "Logs: $LOGS"
