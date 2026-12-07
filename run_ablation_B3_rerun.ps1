# run_ablation_B3_rerun.ps1
# B3: z_mst whitening racial (z̃ = z_mst − μ_r), upper bound label-aware
# Rerun com protocolo padronizado: 3 seeds × 40 épocas, patience=8, margin125
# Necessário para auditoria GradCAM (ver pipelines/06_gradcam_audit.py)

$ErrorActionPreference = "Continue"
$REPO  = $PSScriptRoot
$OUT   = Join-Path $REPO "outputs\etapa2\ablation_B3_rerun"
$LOGS  = Join-Path $OUT "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

foreach ($SEED in @(42, 1, 2)) {
    $TAG = "B3_seed${SEED}"
    $LOG = Join-Path $LOGS "$TAG.log"

    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts] INICIANDO $TAG" -ForegroundColor Cyan

    $params = @(
        "pipelines/05_train_ablation.py",
        "--config-id",        "B",
        "--seed",             "$SEED",
        "--max-epochs",       "40",
        "--patience",         "8",
        "--batch-size",       "64",
        "--num-workers",      "2",
        "--lr-backbone",      "2e-5",
        "--lr-head",          "1e-4",
        "--weight-decay",     "1e-8",
        "--head-dropout",     "0.2",
        "--label-smoothing",  "0.1",
        "--dataset-root",     "data/raw/bucket/fairface-img-margin125",
        "--train-labels",     "data/raw/fairface/train_labels.csv",
        "--val-labels",       "data/raw/fairface/val_labels.csv",
        "--mst-predictions",  "outputs/etapa1/fairface_train_mst.parquet",
        "--output",           $OUT,
        "--use-whitening"
    )

    python -I @params 2>&1 | Tee-Object -FilePath $LOG

    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERRO $TAG (exit $LASTEXITCODE)" -ForegroundColor Red
    } else {
        $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        Write-Host "[$ts2] CONCLUIDO $TAG" -ForegroundColor Green
    }
}

Write-Host "B3 rerun completo. Outputs em: $OUT"
