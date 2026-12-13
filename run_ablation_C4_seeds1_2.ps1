# run_ablation_C4_seeds1_2.ps1
# C4 seeds 1 e 2: CLIP ViT-L/14 + FiLM bloco 23 — replica seed=42 com outras seeds
# Rodar APÓS seed=42 concluir (outputs/etapa2/ablation_C4_vitl14/logs/C4_seed42.log)

$ErrorActionPreference = "Continue"
$REPO  = $PSScriptRoot
$OUT   = Join-Path $REPO "outputs\etapa2\ablation_C4_vitl14"
$LOGS  = Join-Path $OUT "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

foreach ($SEED in @(1, 2)) {
    $TAG = "C4_seed${SEED}"
    $LOG = Join-Path $LOGS "$TAG.log"

    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts] INICIANDO $TAG" -ForegroundColor Cyan

    $params = @(
        "pipelines/05_train_ablation.py",
        "--config-id",        "C",
        "--seed",             "$SEED",
        "--max-epochs",       "15",
        "--patience",         "7",
        "--batch-size",       "32",
        "--num-workers",      "0",
        "--lr-backbone",      "2e-6",
        "--lr-head",          "5e-5",
        "--weight-decay",     "1e-8",
        "--head-dropout",     "0.2",
        "--label-smoothing",  "0.1",
        "--clip-film-block",  "23",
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
    } else {
        $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        Write-Host "[$ts2] CONCLUIDO $TAG" -ForegroundColor Green
    }
}

Write-Host "C4 seeds 1+2 completo. Outputs em: $OUT"
