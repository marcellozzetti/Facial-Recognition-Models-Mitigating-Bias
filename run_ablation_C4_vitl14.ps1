# run_ablation_C4_vitl14.ps1
# C4: CLIP ViT-L/14 + FiLM — backbone maior (307M params vs 86M do ViT-B/16)
# Hipótese: backbone mais profundo (24 blocos, hidden=1024) → melhor F1/DR
# Comparar diretamente com C1 (mesmos hiperparâmetros, seed, dataset)

$ErrorActionPreference = "Continue"
$REPO  = $PSScriptRoot
$OUT   = Join-Path $REPO "outputs\etapa2\ablation_C4_vitl14"
$LOGS  = Join-Path $OUT "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$SEED = 42
$TAG  = "C4_seed${SEED}"
$LOG  = Join-Path $LOGS "$TAG.log"

$ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "[$ts] INICIANDO $TAG" -ForegroundColor Cyan
Write-Host "Config: CLIP ViT-L/14 + FiLM bloco 23, 15 epochs, seed=$SEED, dataset=margin125" -ForegroundColor Cyan
Write-Host "Backbone: openai/clip-vit-large-patch14 (307M params, 24 blocos, hidden=1024)" -ForegroundColor Cyan

$params = @(
    "pipelines/05_train_ablation.py",
    "--config-id",        "C",
    "--seed",             "$SEED",
    "--max-epochs",       "15",
    "--patience",         "7",
    "--batch-size",       "32",          # menor batch: L/14 usa ~4x mais memória
    "--num-workers",      "0",
    "--lr-backbone",      "2e-6",        # LR menor: backbone 3.5x maior, fine-tuning mais cauteloso
    "--lr-head",          "5e-5",
    "--weight-decay",     "1e-8",
    "--head-dropout",     "0.2",
    "--label-smoothing",  "0.1",
    "--clip-film-block",  "23",          # último bloco de 24 (análogo ao bloco 11 do B/16)
    "--clip-model-id",    "openai/clip-vit-large-patch14",
    "--dataset-root",     "data/raw/bucket/fairface-img-margin125",
    "--train-labels",     "data/raw/fairface/train_labels.csv",
    "--val-labels",       "data/raw/fairface/val_labels.csv",
    "--mst-predictions",  "outputs/etapa1/fairface_train_mst.parquet",
    "--output",           $OUT,
    "--use-quantile-norm",
    "--quantile-bins",    "10",
    "--amp"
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
