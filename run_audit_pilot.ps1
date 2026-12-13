# run_audit_pilot.ps1 -- Auditoria camada a camada (piloto rapido, 1000 amostras)
# Responde ao pedido da banca: "exercicio simulando detalhe por detalhe em cada camada"
#
# Roda:
#   1. Config A sem checkpoint (backbone pre-treinado, sem fine-tuning) -- baseline
#   2. Config A com checkpoint fine-tuned (se existir)
#   3. Config B clean (z_mst raw, sem whitening) com checkpoint (se existir)
#
# Resultado em outputs/auditoria_camadas/

$ErrorActionPreference = "Stop"
$REPO = $PSScriptRoot
$OUT   = Join-Path $REPO "outputs\auditoria_camadas"
New-Item -ItemType Directory -Force -Path $OUT | Out-Null

$VAL_LABELS = "data/raw/fairface/val_labels.csv"
$DATASET    = "data/raw/bucket/fairface-img-margin025"
$MST_PREDS  = "outputs/etapa1/fairface_train_mst.parquet"
$PILOT_N    = 1000
$DEVICE     = "cpu"

Write-Host "=== AUDITORIA PILOTO -- camada a camada ===" -ForegroundColor Cyan
Write-Host "Amostras: $PILOT_N | Device: $DEVICE" -ForegroundColor Cyan

# 1. Config A -- backbone pre-treinado (sem fine-tuning)
Write-Host ""
Write-Host "[1/3] Config A -- backbone pre-treinado (sem fine-tuning)" -ForegroundColor Cyan
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& python -I pipelines/audit_layer_activations.py `
    --config-id A `
    --val-labels $VAL_LABELS `
    --dataset-root $DATASET `
    --mst-predictions $MST_PREDS `
    --output "$OUT/A_pretrained" `
    --pilot-samples $PILOT_N `
    --device $DEVICE
$ErrorActionPreference = $prevEAP
if ($LASTEXITCODE -ne 0) { Write-Host "ERRO em [1/3]" -ForegroundColor Red; exit $LASTEXITCODE }

# 2. Config A -- fine-tuned (se checkpoint existir)
$CKPT_A = "outputs/etapa2/ablation/A_seed42.pt"
if (Test-Path (Join-Path $REPO $CKPT_A)) {
    Write-Host ""
    Write-Host "[2/3] Config A -- fine-tuned seed=42" -ForegroundColor Cyan
    $prevEAP2 = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & python -I pipelines/audit_layer_activations.py `
        --config-id A `
        --checkpoint $CKPT_A `
        --val-labels $VAL_LABELS `
        --dataset-root $DATASET `
        --mst-predictions $MST_PREDS `
        --output "$OUT/A_seed42" `
        --pilot-samples $PILOT_N `
        --device $DEVICE
    $ErrorActionPreference = $prevEAP2
    if ($LASTEXITCODE -ne 0) { Write-Host "ERRO em [2/3]" -ForegroundColor Red; exit $LASTEXITCODE }
} else {
    Write-Host "[2/3] Checkpoint A nao encontrado em $CKPT_A -- pulando." -ForegroundColor Yellow
}

# 3. Config B clean -- z_mst raw (se checkpoint existir)
$CKPT_B = "outputs/etapa2/ablation_B_clean/B_seed42.pt"
if (Test-Path (Join-Path $REPO $CKPT_B)) {
    Write-Host ""
    Write-Host "[3/3] Config B clean -- seed=42 (z_mst bruto)" -ForegroundColor Cyan
    $prevEAP3 = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & python -I pipelines/audit_layer_activations.py `
        --config-id B `
        --checkpoint $CKPT_B `
        --val-labels $VAL_LABELS `
        --dataset-root $DATASET `
        --mst-predictions $MST_PREDS `
        --output "$OUT/B_clean_seed42" `
        --pilot-samples $PILOT_N `
        --device $DEVICE
    $ErrorActionPreference = $prevEAP3
    if ($LASTEXITCODE -ne 0) { Write-Host "ERRO em [3/3]" -ForegroundColor Red; exit $LASTEXITCODE }
} else {
    Write-Host "[3/3] Checkpoint B clean nao encontrado em $CKPT_B -- pulando." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "=== AUDITORIA PILOTO COMPLETO ===" -ForegroundColor Green
Write-Host "JSONs em: $OUT"
Write-Host ""
Write-Host "LEITURA DO RESULTADO:" -ForegroundColor Cyan
Write-Host "  race_separab  alto = features mais separaveis por raca (mais vies)"
Write-Host "  race_probe_f1 alto = probe linear consegue prever raca (vies presente)"
Write-Host "  mst_r2        alto = features codificam tom de pele (esperado diminuir com FiLM)"
Write-Host "  FiLM->out     compara Stage 4 antes vs. depois do FiLM (Config B apenas)"
