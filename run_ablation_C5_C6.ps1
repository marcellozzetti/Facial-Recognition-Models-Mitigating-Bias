# run_ablation_C5_C6.ps1
# C5: Config C1 (CLIP ViT-B/16 + FiLM bloco 11) + Model Guidance λ=0.01
# C6: Config C1 + Model Guidance λ=0.1
# Mesma técnica de gradient saliency dos B8/B9 — arquitetura-agnóstica (Ross & Ghassemi 2017)
# Motivação: GradCAM audit mostrou atenção fora do rosto; penalizar gradientes externos à bbox MTCNN
# Pré-requisito: run_precompute_mtcnn.ps1 (outputs/etapa2/mtcnn_bboxes.parquet)

$ErrorActionPreference = "Continue"
$REPO  = $PSScriptRoot
$MTCNN = Join-Path $REPO "outputs\etapa2\mtcnn_bboxes.parquet"

if (-not (Test-Path $MTCNN)) {
    Write-Host "ERRO: MTCNN bboxes não encontrado em $MTCNN" -ForegroundColor Red
    Write-Host "Execute run_precompute_mtcnn.ps1 primeiro." -ForegroundColor Yellow
    exit 1
}

function Run-C-Guidance {
    param([string]$ID, [int]$Seed, [string]$OutputDir, [string]$Lambda)
    $LOGS = Join-Path $OutputDir "logs"
    New-Item -ItemType Directory -Force -Path $LOGS | Out-Null
    $TAG = "${ID}_seed${Seed}"
    $LOG = Join-Path $LOGS "$TAG.log"

    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts] INICIANDO $TAG (lambda=$Lambda)" -ForegroundColor Cyan

    $params = @(
        "pipelines/05_train_ablation.py",
        "--config-id",        "C",
        "--seed",             "$Seed",
        "--max-epochs",       "40",
        "--patience",         "8",
        "--batch-size",       "16",          # ViT-B/16 + create_graph=True: batch menor
        "--num-workers",      "2",
        "--lr-backbone",      "2e-6",
        "--lr-head",          "5e-5",
        "--weight-decay",     "1e-8",
        "--head-dropout",     "0.2",
        "--label-smoothing",  "0.1",
        "--clip-model-id",    "openai/clip-vit-base-patch16",
        "--clip-film-block",  "11",
        "--dataset-root",     "data/raw/bucket/fairface-img-margin125",
        "--train-labels",     "data/raw/fairface/train_labels.csv",
        "--val-labels",       "data/raw/fairface/val_labels.csv",
        "--mst-predictions",  "outputs/etapa1/fairface_train_mst.parquet",
        "--output",           $OutputDir,
        "--use-quantile-norm",
        "--quantile-bins",    "10",
        "--amp",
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

# C5: lambda=0.01
$OUT_C5 = Join-Path $REPO "outputs\etapa2\ablation_C5_guidance001"
foreach ($SEED in @(42, 1, 2)) {
    Run-C-Guidance -ID "C5" -Seed $SEED -OutputDir $OUT_C5 -Lambda "0.01"
}

# C6: lambda=0.1
$OUT_C6 = Join-Path $REPO "outputs\etapa2\ablation_C6_guidance01"
foreach ($SEED in @(42, 1, 2)) {
    Run-C-Guidance -ID "C6" -Seed $SEED -OutputDir $OUT_C6 -Lambda "0.1"
}

Write-Host "C5+C6 completo. Outputs em: $REPO\outputs\etapa2\ablation_C5_* e C6_*"
