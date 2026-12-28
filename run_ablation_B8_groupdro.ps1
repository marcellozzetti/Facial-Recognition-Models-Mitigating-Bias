# run_ablation_B8_groupdro.ps1
# Config B8' (reformulado): ConvNeXt-T + FiLM(z_mst) + GroupDRO (Sagawa et al. ICLR 2020)
# Grupos: 10 bins de quantil MST (skin tone fotometrico, label-free)
# Hipotese: GroupDRO minimiza pior grupo MST -> melhora F1 Disp (max-min F1 classe)
# Comparacao: B2 (FiLM sozinho) vs B4 (GRL adversarial) vs B8' (GroupDRO + FiLM)
# 1 seed apenas (seed=42) - seed unica conforme escopo B8/B9

$ErrorActionPreference = "Stop"
$REPO  = $PSScriptRoot
$BASE  = Join-Path $REPO "outputs\etapa2\ablation_B8_groupdro"
$LOGS  = Join-Path $BASE "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$SEED    = 42
$JOBTAG  = "B_q10_dro_seed${SEED}"
$LOG     = Join-Path $LOGS "${JOBTAG}.log"

Write-Host "=== Config B8' GroupDRO: ConvNeXt-T + FiLM + GroupDRO ===" -ForegroundColor Cyan
Write-Host "GroupDRO eta=0.01 | 10 bins MST | margin125 | seed=$SEED" -ForegroundColor Cyan
Write-Host "Saida: $BASE" -ForegroundColor Cyan

$ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "[$ts] INICIANDO $JOBTAG" -ForegroundColor Cyan

$params = @(
    "pipelines/05_train_ablation.py",
    "--config-id",       "B",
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
Write-Host "`n=== B8' GroupDRO COMPLETO ===" -ForegroundColor Green
Write-Host "Resultado em: $BASE" -ForegroundColor Green
