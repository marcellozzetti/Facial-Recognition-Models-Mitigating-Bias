# run_trace_c1.ps1
# Auditoria detalhada C1 (seed=42):
#   - trace_val.jsonl  : inferência no val set (z_mst=0, dados não vistos)
#   - trace_train.jsonl: 2000 amostras do treino (z_mst real disponível)

$ErrorActionPreference = "Continue"
$REPO = $PSScriptRoot
$CKPT = Join-Path $REPO "outputs\etapa2\ablation_C1_baseline\C_q10_seed42.pt"
$OUT  = Join-Path $REPO "outputs\traces\c1_trace_seed42"
New-Item -ItemType Directory -Force -Path $OUT | Out-Null

Write-Host "=== TRACE C1 - val set ===" -ForegroundColor Cyan
python -I pipelines/08_trace_c1.py `
    --checkpoint    $CKPT `
    --val-labels    "data/raw/fairface/val_labels.csv" `
    --dataset-root  "data/raw/bucket/fairface-img-margin125" `
    --mst-predictions "outputs/etapa1/fairface_train_mst.parquet" `
    --output        $OUT `
    --split-name    val

Write-Host ""
Write-Host "=== TRACE C1 - train set (2000 amostras, z_mst real) ===" -ForegroundColor Cyan
python -I pipelines/08_trace_c1.py `
    --checkpoint    $CKPT `
    --val-labels    "data/raw/fairface/train_labels.csv" `
    --dataset-root  "data/raw/bucket/fairface-img-margin125" `
    --mst-predictions "outputs/etapa1/fairface_train_mst.parquet" `
    --output        $OUT `
    --split-name    train `
    --n-samples     2000

Write-Host ""
Write-Host "Saídas em: $OUT" -ForegroundColor Green
Write-Host "  trace_val.jsonl    - per-sample audit (val, z=0)"
Write-Host "  trace_train.jsonl  - per-sample audit (train, z_mst real)"
Write-Host "  summary_val.json   - stats por classe (val)"
Write-Host "  summary_train.json - stats por classe + FiLM (train)"
