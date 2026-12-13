# run_ablation_A1.ps1
# Config A1: ResNet baseline, margin025, sem FiLM/conditioning
# Papel: baseline comparativo (pior caso esperado)
# Seeds: 42, 1, 2 — reportar media±DP

$ErrorActionPreference = "Stop"
$REPO  = $PSScriptRoot

# ── Analise de Convergencia C (injected: roda antes da ablacao oficial se ainda nao feito) ──
$convCDone = Join-Path $REPO "outputs\etapa2\analise_convergencia\conv_C1_m125"
if (-not (Test-Path $convCDone)) {
    Write-Host "`n[PRE-A1] Analise de Convergencia C ainda nao executada — rodando agora..." -ForegroundColor Yellow
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & "$REPO\run_analise_convergencia_C.ps1"
    $ec = $LASTEXITCODE
    $ErrorActionPreference = $prevEAP
    if ($ec -ne 0) { throw "Falha na Analise de Convergencia C (exit $ec)" }
} else {
    Write-Host "`n[PRE-A1] Analise de Convergencia C ja concluida — continuando." -ForegroundColor Green
}
# ── fim da injecao ──
$BASE  = Join-Path $REPO "outputs\etapa2\ablation_A1_baseline_m025"
$LOGS  = Join-Path $BASE "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$SEEDS = @(42, 1, 2)

Write-Host "=== Config A1: ResNet baseline margin025 ===" -ForegroundColor Cyan
Write-Host "Seeds: $SEEDS | 40ep / patience=8" -ForegroundColor Cyan
Write-Host "Saida: $BASE" -ForegroundColor Cyan

foreach ($seed in $SEEDS) {
    $jobTag = "A1_m025_seed${seed}"
    $log    = Join-Path $LOGS "${jobTag}.log"
    $ts     = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts] INICIANDO $jobTag" -ForegroundColor Cyan

    $params = @(
        "pipelines/05_train_ablation.py",
        "--config-id",      "A",
        "--seed",           "$seed",
        "--max-epochs",     "40",
        "--patience",       "8",
        "--batch-size",     "64",
        "--num-workers",    "4",
        "--lr-backbone",    "5e-5",
        "--lr-head",        "5e-5",
        "--weight-decay",   "1e-8",
        "--head-dropout",   "0.2",
        "--label-smoothing","0.1",
        "--dataset-root",   "data/raw/bucket/fairface-img-margin025",
        "--train-labels",   "data/raw/fairface/train_labels.csv",
        "--val-labels",     "data/raw/fairface/val_labels.csv",
        "--mst-predictions","outputs/etapa1/fairface_train_mst.parquet",
        "--output",         $BASE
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

Write-Host "`n=== A1 COMPLETO (3 seeds) ===" -ForegroundColor Green
