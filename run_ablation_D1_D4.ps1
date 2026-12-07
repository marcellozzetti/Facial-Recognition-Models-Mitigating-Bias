# run_ablation_D1_D4.ps1
# Config D: SigLIP-SO400M backbone (SOTA FaceScanPaliGemma 2026)
# D1: SigLIP baseline margin025   (replica SOTA, sem FiLM)
# D2: SigLIP baseline margin125   (replica SOTA com margin maior, sem FiLM)
# D3: SigLIP + FiLM + z_mst margin025  (proposta sobre SOTA)
# D4: SigLIP + FiLM + z_mst margin125  (proposta sobre SOTA, melhor margin)
#
# Protocolo: 3 seeds × 40 épocas, patience=8, AMP obrigatório (400M params)
# Referência: AlDahoul et al. 2026 (FaceScanPaliGemma) — SigLIP-SO400M-patch14-224
# NOTA: D1/D2 não precisam de --mst-predictions

$ErrorActionPreference = "Continue"
$REPO = $PSScriptRoot

function Run-Config {
    param(
        [string]$ConfigName,
        [int]$Seed,
        [string]$OutputDir,
        [array]$ExtraParams
    )
    $LOGS = Join-Path $OutputDir "logs"
    New-Item -ItemType Directory -Force -Path $LOGS | Out-Null
    $TAG = "${ConfigName}_seed${Seed}"
    $LOG = Join-Path $LOGS "$TAG.log"

    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts] INICIANDO $TAG" -ForegroundColor Cyan

    $params = @(
        "pipelines/05_train_ablation.py",
        "--config-id",        "D",
        "--seed",             "$Seed",
        "--max-epochs",       "40",
        "--patience",         "8",
        "--batch-size",       "16",
        "--num-workers",      "0",
        "--lr-backbone",      "2e-6",
        "--lr-head",          "5e-5",
        "--weight-decay",     "1e-8",
        "--head-dropout",     "0.2",
        "--label-smoothing",  "0.1",
        "--train-labels",     "data/raw/fairface/train_labels.csv",
        "--val-labels",       "data/raw/fairface/val_labels.csv",
        "--siglip-model-id",  "google/siglip-so400m-patch14-224",
        "--siglip-film-block","26",
        "--output",           $OutputDir,
        "--amp"
    ) + $ExtraParams

    python -I @params 2>&1 | Tee-Object -FilePath $LOG

    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERRO $TAG (exit $LASTEXITCODE)" -ForegroundColor Red
    } else {
        $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        Write-Host "[$ts2] CONCLUIDO $TAG" -ForegroundColor Green
    }
}

# D1: SigLIP baseline margin025
$D1_OUT = Join-Path $REPO "outputs\etapa2\ablation_D1_siglip_base025"
foreach ($SEED in @(42, 1, 2)) {
    Run-Config -ConfigName "D1" -Seed $SEED -OutputDir $D1_OUT -ExtraParams @(
        "--dataset-root", "data/raw/bucket/fairface-img-margin025",
        "--zero-z"  # sem FiLM: z_mst não afeta modelo
    )
}

# D2: SigLIP baseline margin125
$D2_OUT = Join-Path $REPO "outputs\etapa2\ablation_D2_siglip_base125"
foreach ($SEED in @(42, 1, 2)) {
    Run-Config -ConfigName "D2" -Seed $SEED -OutputDir $D2_OUT -ExtraParams @(
        "--dataset-root", "data/raw/bucket/fairface-img-margin125",
        "--zero-z"  # sem FiLM: z_mst não afeta modelo
    )
}

# D3: SigLIP + FiLM margin025
$D3_OUT = Join-Path $REPO "outputs\etapa2\ablation_D3_siglip_film025"
foreach ($SEED in @(42, 1, 2)) {
    Run-Config -ConfigName "D3" -Seed $SEED -OutputDir $D3_OUT -ExtraParams @(
        "--dataset-root",    "data/raw/bucket/fairface-img-margin025",
        "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
        "--use-siglip-film",
        "--use-quantile-norm",
        "--quantile-bins",   "10"
    )
}

# D4: SigLIP + FiLM margin125
$D4_OUT = Join-Path $REPO "outputs\etapa2\ablation_D4_siglip_film125"
foreach ($SEED in @(42, 1, 2)) {
    Run-Config -ConfigName "D4" -Seed $SEED -OutputDir $D4_OUT -ExtraParams @(
        "--dataset-root",    "data/raw/bucket/fairface-img-margin125",
        "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
        "--use-siglip-film",
        "--use-quantile-norm",
        "--quantile-bins",   "10"
    )
}

Write-Host "Config D completo (D1-D4, 3 seeds cada)."
