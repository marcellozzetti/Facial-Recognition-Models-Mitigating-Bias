# run_ablation_C3.ps1
# Config C3: CLIP ViT-B/16 + FiLM + text conditioning (512-dim CLIP embeddings)
# Papel: conditioning via embedding CLIP de descricao textual do tom de pele
# z = CLIP_text_emb[bin_mst] — 512-dim, usa CLIP para gerar sinal semantico
# seed=42 pilot: F1=0.7686 @ep=7 — similar a C1/C2 (backbone domina)
# Seeds: 42, 1, 2 | margin125 | 40ep / patience=8 | lr_backbone=5e-6

$ErrorActionPreference = "Stop"
$REPO  = $PSScriptRoot
$BASE  = Join-Path $REPO "outputs\etapa2\ablation_C3_clip_textcond"
$LOGS  = Join-Path $BASE "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$SEEDS = @(42, 1, 2)

Write-Host "=== Config C3: CLIP + text conditioning (512-dim) ===" -ForegroundColor Cyan
Write-Host "Seeds: $SEEDS | 40ep / patience=8 | margin125 | lr_bb=5e-6" -ForegroundColor Cyan
Write-Host "Saida: $BASE" -ForegroundColor Cyan

foreach ($seed in $SEEDS) {
    $jobTag = "C3_textcond_seed${seed}"
    $log    = Join-Path $LOGS "${jobTag}.log"
    $ts     = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts] INICIANDO $jobTag" -ForegroundColor Cyan

    $params = @(
        "pipelines/05_train_ablation.py",
        "--config-id",      "C",
        "--seed",           "$seed",
        "--max-epochs",     "40",
        "--patience",       "8",
        "--batch-size",     "64",
        "--num-workers",    "4",
        "--lr-backbone",    "5e-6",
        "--lr-head",        "5e-5",
        "--weight-decay",   "1e-8",
        "--head-dropout",   "0.2",
        "--label-smoothing","0.1",
        "--dataset-root",   "data/raw/bucket/fairface-img-margin125",
        "--train-labels",   "data/raw/fairface/train_labels.csv",
        "--val-labels",     "data/raw/fairface/val_labels.csv",
        "--mst-predictions","outputs/etapa1/fairface_train_mst.parquet",
        "--output",         $BASE,
        "--use-quantile-norm",
        "--quantile-bins",  "10",
        "--use-text-conditioning"
    )

    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & python -I @params 2>&1 | Tee-Object -FilePath $log
    $ErrorActionPreference = $prevEAP

    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERRO em $jobTag (exit $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts2] CONCLUIDO $jobTag" -ForegroundColor Green
}

Write-Host "`n=== C3 COMPLETO (3 seeds) ===" -ForegroundColor Green
