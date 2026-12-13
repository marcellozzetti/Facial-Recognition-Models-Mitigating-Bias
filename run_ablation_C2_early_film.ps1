# run_ablation_C2_early_film.ps1
# C2: CLIP ViT-B/16 + FiLM aplicado apos bloco 6 (em vez do bloco 12 padrao)
# Hipotese: intervir antes da consolidacao semantica permite ao FiLM modular
# representacoes antes que as features raciais se fixem no espaco do CLIP.
# Analogo ao insight B14 (Stage3 vs Stage4), mas no transformer do CLIP.

$ErrorActionPreference = "Continue"
$REPO  = $PSScriptRoot
$OUT   = Join-Path $REPO "outputs\etapa2\ablation_C2_early_film"
$LOGS  = Join-Path $OUT "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$SEED = 42
$TAG  = "C2_seed${SEED}"
$LOG  = Join-Path $LOGS "$TAG.log"

$ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "[$ts] INICIANDO $TAG" -ForegroundColor Cyan
Write-Host "Config: CLIP + FiLM bloco 6 (interv. precoce), 15 epochs, seed=$SEED" -ForegroundColor Cyan

$params = @(
    "pipelines/05_train_ablation.py",
    "--config-id",        "C",
    "--seed",             "$SEED",
    "--max-epochs",       "15",
    "--patience",         "7",
    "--batch-size",       "64",
    "--num-workers",      "4",
    "--lr-backbone",      "5e-6",
    "--lr-head",          "5e-5",
    "--weight-decay",     "1e-8",
    "--head-dropout",     "0.2",
    "--label-smoothing",  "0.1",
    "--dataset-root",     "data/raw/bucket/fairface-img-margin125",
    "--train-labels",     "data/raw/fairface/train_labels.csv",
    "--val-labels",       "data/raw/fairface/val_labels.csv",
    "--mst-predictions",  "outputs/etapa1/fairface_train_mst.parquet",
    "--output",           $OUT,
    "--use-quantile-norm",
    "--quantile-bins",    "10",
    "--clip-film-block",  "5"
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
