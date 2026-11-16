# run_ablation_B_clean.ps1 — Config B LIMPA (sem whitening, z_mst bruto por imagem)
#
# Rerun de Config B após auditoria que revelou whitening não intencional na rodada anterior.
# Esta versão usa z_mst bruto por imagem (design original): cada face recebe sua própria
# distribuição de tonalidade de pele, sem subtração de média por grupo racial.
#
# Hiperparâmetros idênticos à rodada anterior (mantém comparabilidade com Config A):
#   weight_decay=1e-8   (Liu et al. CVPR 2022 App. A2)
#   head_dropout=0.2    (Yu et al. CVPR 2024)
#   label_smoothing=0.1 (Müller et al. NeurIPS 2019)
#   class_weights=yes
#   lr_backbone=lr_head=5e-5  (flat LR, validado empiricamente)
#
# Uso:
#   .\run_ablation_B_clean.ps1
#
# Saídas: outputs/etapa2/ablation_B_clean/  (separado de ablation/ para não sobrescrever)
# Logs:   outputs/etapa2/ablation_B_clean/logs/

$ErrorActionPreference = "Stop"
$REPO = $PSScriptRoot
$OUT   = Join-Path $REPO "outputs\etapa2\ablation_B_clean"
$LOGS  = Join-Path $OUT "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$COMMON = @(
    "--max-epochs",      "50",
    "--patience",        "999",
    "--batch-size",      "64",
    "--num-workers",     "4",
    "--lr-backbone",     "5e-5",
    "--lr-head",         "5e-5",
    "--weight-decay",    "1e-8",
    "--head-dropout",    "0.2",
    "--label-smoothing", "0.1",
    # SEM --use-whitening  → z_mst bruto por imagem (design original)
    "--dataset-root", "data/raw/bucket/fairface-img-margin025",
    "--train-labels", "data/raw/fairface/train_labels.csv",
    "--val-labels",   "data/raw/fairface/val_labels.csv",
    "--output",       $OUT
)

$MST = "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet"

$SEEDS = @(42, 1, 2)
$total = $SEEDS.Count
$i = 0

Write-Host ""
Write-Host "=== Config B CLEAN — sem whitening, z_mst bruto por imagem ===" -ForegroundColor Cyan
Write-Host "Saída: $OUT" -ForegroundColor Cyan
Write-Host ""

foreach ($seed in $SEEDS) {
    $i++
    $tag = "cfgB_seed$seed"
    $log = Join-Path $LOGS "$tag.log"
    Write-Host "[$i/$total] INICIANDO $tag | $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Cyan

    $args_list = @("--config-id", "B", "--seed", $seed) + $COMMON + $MST

    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & python -I pipelines/05_train_ablation.py @args_list 2>&1 | Tee-Object -FilePath $log
    $ErrorActionPreference = $prevEAP

    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERRO em $tag (exit $LASTEXITCODE) — abortando." -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "[$i/$total] CONCLUIDO $tag | $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Green
    Write-Host ""
}

Write-Host "=== ABLATION B CLEAN COMPLETO ===" -ForegroundColor Green
Write-Host "Checkpoints: $OUT" -ForegroundColor Green
Write-Host "Logs:        $LOGS" -ForegroundColor Green
Write-Host ""
Write-Host "Próximo passo: comparar resultados com ablation/ original (com whitening)" -ForegroundColor Yellow
Write-Host "  python -I pipelines/compare_ablation_runs.py --run-a outputs/etapa2/ablation --run-b $OUT" -ForegroundColor Yellow
