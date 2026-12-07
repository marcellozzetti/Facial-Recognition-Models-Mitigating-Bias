# run_ablation_model_guidance.ps1
# Model Guidance: gradient input regularization (Ross & Ghassemi 2017)
# Penaliza saliência fora da região do rosto (bbox MTCNN).
#
# MG_B5: Config B + guidance λ=0.01 (ConvNeXt-T, Opção A — gradient saliency)
# MG_B5_lambda05: Config B + guidance λ=0.5 (maior peso de guidance)
#
# Pré-requisito: executar run_precompute_mtcnn.ps1 primeiro
# NOTA: create_graph=True é intensivo em memória — usar batch_size pequeno (32)

$ErrorActionPreference = "Continue"
$REPO = $PSScriptRoot

function Run-Guidance {
    param(
        [string]$ConfigName,
        [int]$Seed,
        [string]$OutputDir,
        [string]$Lambda
    )
    $LOGS = Join-Path $OutputDir "logs"
    New-Item -ItemType Directory -Force -Path $LOGS | Out-Null
    $TAG = "${ConfigName}_seed${Seed}"
    $LOG = Join-Path $LOGS "$TAG.log"

    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts] INICIANDO $TAG (lambda=$Lambda)" -ForegroundColor Cyan

    $params = @(
        "pipelines/05_train_ablation.py",
        "--config-id",        "B",
        "--seed",             "$Seed",
        "--max-epochs",       "40",
        "--patience",         "8",
        "--batch-size",       "32",   # menor batch: create_graph=True usa mais memória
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
        "--mtcnn-bboxes",     "outputs/etapa2/mtcnn_bboxes.parquet"
    )

    python -I @params 2>&1 | Tee-Object -FilePath $LOG

    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERRO $TAG (exit $LASTEXITCODE)" -ForegroundColor Red
    } else {
        $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        Write-Host "[$ts2] CONCLUIDO $TAG" -ForegroundColor Green
    }
}

# MG_B5 lambda=0.01
$OUT1 = Join-Path $REPO "outputs\etapa2\ablation_MG_B5_lambda001"
foreach ($SEED in @(42, 1, 2)) {
    Run-Guidance -ConfigName "MG_B5" -Seed $SEED -OutputDir $OUT1 -Lambda "0.01"
}

# MG_B5 lambda=0.1
$OUT2 = Join-Path $REPO "outputs\etapa2\ablation_MG_B5_lambda01"
foreach ($SEED in @(42, 1, 2)) {
    Run-Guidance -ConfigName "MG_B5" -Seed $SEED -OutputDir $OUT2 -Lambda "0.1"
}

Write-Host "Model Guidance completo."
