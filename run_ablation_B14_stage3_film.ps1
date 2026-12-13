# run_ablation_B14_stage3_film.ps1
# B14: FiLM no Stage3 (features[5]=384ch) em vez do Stage4 padrao (768ch)
# Hipotese: audit mostrou que Stage3 e o ponto de inflexao onde race_F1 explode
# (0.57 -> 0.93 no finetuned). Intervir ANTES da consolidacao racial pode ser
# mais eficaz do que modular apos (Stage4).

$ErrorActionPreference = "Continue"
$REPO  = $PSScriptRoot
$OUT   = Join-Path $REPO "outputs\etapa2\ablation_B14_stage3_film"
$LOGS  = Join-Path $OUT "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$SEED = 42
$TAG  = "B14_seed${SEED}"
$LOG  = Join-Path $LOGS "$TAG.log"

$ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "[$ts] INICIANDO $TAG" -ForegroundColor Cyan
Write-Host "Config: FiLM em Stage3 (384ch), 10 epochs, seed=$SEED" -ForegroundColor Cyan

$params = @(
    "pipelines/05_train_ablation.py",
    "--config-id",        "B",
    "--seed",             "$SEED",
    "--max-epochs",       "15",
    "--patience",         "7",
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
    "--output",           $OUT,
    "--use-quantile-norm",
    "--quantile-bins",    "10",
    "--film-backbone-stage", "3"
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
