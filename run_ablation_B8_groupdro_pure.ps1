# run_ablation_B8_groupdro_pure.ps1
# B8 (correto): ConvNeXt-T baseline (Config A) + GroupDRO (Sagawa ICLR 2020)
# SEM FiLM — comparacao limpa de paradigmas de equidade:
#   A2 (baseline) vs B2 (FiLM) vs B8 (GroupDRO) no mesmo backbone
# Grupos: 10 bins de quantil MST (skin tone fotometrico, label-free)
# 1 seed (seed=42) — escopo B8 conforme decisao de escopo

$ErrorActionPreference = "Stop"
$REPO  = $PSScriptRoot
$BASE  = Join-Path $REPO "outputs\etapa2\ablation_B8_groupdro_pure"
$LOGS  = Join-Path $BASE "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$SEED    = 42
$JOBTAG  = "A_q10_dro_seed${SEED}"
$LOG     = Join-Path $LOGS "${JOBTAG}.log"

Write-Host "=== B8 GroupDRO PURO: ConvNeXt-T (Config A) + GroupDRO ===" -ForegroundColor Cyan
Write-Host "Config A (sem FiLM) | GroupDRO eta=0.01 | 10 bins MST | margin125 | seed=$SEED" -ForegroundColor Cyan
Write-Host "Saida: $BASE" -ForegroundColor Cyan

$ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "[$ts] INICIANDO $JOBTAG" -ForegroundColor Cyan

$params = @(
    "pipelines/05_train_ablation.py",
    "--config-id",       "A",
    "--seed",            "$SEED",
    "--max-epochs",      "40",
    "--patience",        "8",
    "--batch-size",      "64",
    "--num-workers",     "4",
    "--lr-backbone",     "5e-5",
    "--lr-head",         "5e-5",
    "--weight-decay",    "1e-8",
    "--head-dropout",    "0.2",
    "--label-smoothing", "0.1",
    "--dataset-root",    "data/raw/bucket/fairface-img-margin125",
    "--train-labels",    "data/raw/fairface/train_labels.csv",
    "--val-labels",      "data/raw/fairface/val_labels.csv",
    "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
    "--output",          $BASE,
    "--use-quantile-norm",
    "--quantile-bins",   "10",
    "--use-groupdro",
    "--groupdro-eta",    "0.01",
    "--groupdro-bins",   "10"
)

$prevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& python -I @params 2>&1 | Tee-Object -FilePath $LOG
$ErrorActionPreference = $prevEAP

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERRO em $JOBTAG (exit $LASTEXITCODE)" -ForegroundColor Red
    exit $LASTEXITCODE
}

$ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "[$ts2] CONCLUIDO $JOBTAG" -ForegroundColor Green
Write-Host "`n=== B8 GroupDRO PURO COMPLETO ===" -ForegroundColor Green
Write-Host "Resultado em: $BASE" -ForegroundColor Green
