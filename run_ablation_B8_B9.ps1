# run_ablation_B8_B9.ps1
# B8: Config B2 (z_mst q10 + FiLM) + Model Guidance λ=0.01 (Ross & Ghassemi 2017)
# B9: Config B2 (z_mst q10 + FiLM) + Model Guidance λ=0.1
# Motivação: GradCAM audit mostrou atenção fora do rosto — penalizar gradientes externos à bbox MTCNN
# Pré-requisito: run_precompute_mtcnn.ps1 (outputs/etapa2/mtcnn_bboxes.parquet)

$ErrorActionPreference = "Continue"
$REPO  = $PSScriptRoot
$MTCNN = Join-Path $REPO "outputs\etapa2\mtcnn_bboxes.parquet"

if (-not (Test-Path $MTCNN)) {
    Write-Host "ERRO: MTCNN bboxes não encontrado em $MTCNN" -ForegroundColor Red
    Write-Host "Execute run_precompute_mtcnn.ps1 primeiro." -ForegroundColor Yellow
    exit 1
}

function Run-B-Guidance {
    param([string]$ID, [int]$Seed, [string]$OutputDir, [string]$Lambda)
    $LOGS = Join-Path $OutputDir "logs"
    New-Item -ItemType Directory -Force -Path $LOGS | Out-Null
    $TAG = "${ID}_seed${Seed}"
    $LOG = Join-Path $LOGS "$TAG.log"

    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts] INICIANDO $TAG (lambda=$Lambda)" -ForegroundColor Cyan

    $params = @(
        "pipelines/05_train_ablation.py",
        "--config-id",        "B",
        "--seed",             "$Seed",
        "--max-epochs",       "40",
        "--patience",         "8",
        "--batch-size",       "32",          # menor: create_graph=True consome mais VRAM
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
        "--output",           $OutputDir,
        "--use-quantile-norm",
        "--quantile-bins",    "10",
        "--model-guidance",   $Lambda,
        "--mtcnn-bboxes",     $MTCNN
    )

    python -I @params 2>&1 | Tee-Object -FilePath $LOG

    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERRO $TAG (exit $LASTEXITCODE)" -ForegroundColor Red
        return $false
    }
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts2] CONCLUIDO $TAG" -ForegroundColor Green
    return $true
}

# B8: lambda=0.01
$OUT_B8 = Join-Path $REPO "outputs\etapa2\ablation_B8_guidance001"
foreach ($SEED in @(42, 1, 2)) {
    Run-B-Guidance -ID "B8" -Seed $SEED -OutputDir $OUT_B8 -Lambda "0.01"
}

# B9: lambda=0.1
$OUT_B9 = Join-Path $REPO "outputs\etapa2\ablation_B9_guidance01"
foreach ($SEED in @(42, 1, 2)) {
    Run-B-Guidance -ID "B9" -Seed $SEED -OutputDir $OUT_B9 -Lambda "0.1"
}

Write-Host "B8+B9 completo. Outputs em: $REPO\outputs\etapa2\ablation_B8_* e B9_*"
