# run_ablation_B_global_norm.ps1 - Config B com Z-score GLOBAL (sem info racial)
# Implementa z_mst = (z - mu_global) / sigma_global, onde mu e sigma sao
# computados sobre TODO o conjunto de treino sem segregacao por grupo racial.
# Cientificamente isento: o FiLM condicionara em tom de pele absoluto (posicao
# na distribuicao global do FairFace), nao em desvio por grupo racial.
$ErrorActionPreference = "Stop"
$REPO = $PSScriptRoot
$OUT   = Join-Path $REPO "outputs\etapa2\ablation_B_global_norm"
$LOGS  = Join-Path $OUT "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$SEEDS = @(42, 1, 2)
$total = $SEEDS.Count
$i = 0

Write-Host "=== Config B GLOBAL NORM - z-score sem segregacao racial ===" -ForegroundColor Cyan
Write-Host "Saida: $OUT" -ForegroundColor Cyan

foreach ($seed in $SEEDS) {
    $i++
    $tag = "cfgB_seed$seed"
    $log = Join-Path $LOGS "$tag.log"
    $ts  = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$i/$total] INICIANDO $tag | $ts" -ForegroundColor Cyan

    $params = @(
        "pipelines/05_train_ablation.py",
        "--config-id", "B",
        "--seed", "$seed",
        "--max-epochs", "50",
        "--patience", "999",
        "--batch-size", "64",
        "--num-workers", "4",
        "--lr-backbone", "5e-5",
        "--lr-head", "5e-5",
        "--weight-decay", "1e-8",
        "--head-dropout", "0.2",
        "--label-smoothing", "0.1",
        "--use-global-norm",
        "--dataset-root", "data/raw/bucket/fairface-img-margin025",
        "--train-labels", "data/raw/fairface/train_labels.csv",
        "--val-labels",   "data/raw/fairface/val_labels.csv",
        "--output", $OUT,
        "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet"
    )

    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & python -I @params 2>&1 | Tee-Object -FilePath $log
    $ErrorActionPreference = $prevEAP

    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERRO em $tag (exit $LASTEXITCODE) - abortando." -ForegroundColor Red
        exit $LASTEXITCODE
    }
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$i/$total] CONCLUIDO $tag | $ts2" -ForegroundColor Green
    Write-Host ""
}

Write-Host "=== ABLATION B GLOBAL NORM COMPLETO ===" -ForegroundColor Green
Write-Host "Checkpoints: $OUT"
Write-Host "Logs:        $LOGS"
