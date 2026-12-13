# run_pilots_B8_B9_B10_TTA.ps1
# Roda todos os pilotos em sequencia antes de decidir a corrida final B5 3-seeds.
#
# Ordem:
#   TTA  -- avaliacao sem treino (~5min)
#   B8   -- GroupDRO + q10 (10 epocas, 1 seed)
#   B9   -- z estendido ITA + q10 (10 epocas, 1 seed)
#   B10  -- FiLM multi-escala + q10 (10 epocas, 1 seed)
#
# Cada experimento salva checkpoint e log independentes.
# Ao final: comparar F1 macro e DR de cada config vs B5 (0.7145 / 0.6512).

$ErrorActionPreference = "Stop"

Write-Host "============================================================" -ForegroundColor Magenta
Write-Host "   PILOTOS PRE-CORRIDA: B8 / B9 / B10 / B11 / TTA" -ForegroundColor Magenta
Write-Host "   Referencia: B5_q10 F1=0.7145  DR=0.6512" -ForegroundColor Magenta
Write-Host "============================================================" -ForegroundColor Magenta
Write-Host ""

# ---- TTA (zero treino) ---------------------------------------------------
Write-Host ">>> [1/4] TTA -- ensemble color-jitter no B5_q10_seed42" -ForegroundColor Cyan
python -I pipelines/eval_tta_b5.py `
    --ckpt-b5      "outputs/etapa2/ablation_B5_quantile/B5_q10/B_q10_seed42.pt" `
    --dataset-root "data/raw/bucket/fairface-img-margin025" `
    --train-labels "data/raw/fairface/train_labels.csv" `
    --val-labels   "data/raw/fairface/val_labels.csv" `
    --mst-parquet  "outputs/etapa1/fairface_train_mst.parquet" `
    --n-aug        8 `
    --output-dir   "outputs/etapa2/eval_tta" `
    --device       cuda

if ($LASTEXITCODE -ne 0) { Write-Host "ERRO TTA" -ForegroundColor Red; exit $LASTEXITCODE }

Write-Host ""

# ---- B8 GroupDRO ---------------------------------------------------------
Write-Host ">>> [2/4] B8 -- GroupDRO + q10" -ForegroundColor Cyan
& "$PSScriptRoot\run_ablation_B8_groupdro.ps1"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""

# ---- B9 z+ITA -------------------------------------------------------------
Write-Host ">>> [3/4] B9 -- z estendido ITA + q10" -ForegroundColor Cyan
& "$PSScriptRoot\run_ablation_B9_zext_ita.ps1"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""

# ---- B10 Multi-scale -------------------------------------------------------
Write-Host ">>> [4/5] B10 -- FiLM multi-escala + q10" -ForegroundColor Cyan
& "$PSScriptRoot\run_ablation_B10_ms_q10.ps1"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""

# ---- B11 Sem LayerNorm no head ---------------------------------------------
Write-Host ">>> [5/5] B11 -- FiLM sem LayerNorm no head (hipotese beta cancelado)" -ForegroundColor Cyan
& "$PSScriptRoot\run_ablation_B11_no_ln.ps1"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host "   TODOS OS PILOTOS CONCLUIDOS" -ForegroundColor Green
Write-Host "   Comparar resultados vs B5 baseline:" -ForegroundColor Green
Write-Host "     B5  : F1=0.7145  DR=0.6512  (seed=42, 10 ep)" -ForegroundColor Green
Write-Host "     B8  : outputs\etapa2\ablation_B8_groupdro\" -ForegroundColor Green
Write-Host "     B9  : outputs\etapa2\ablation_B9_zext_ita\" -ForegroundColor Green
Write-Host "     B10 : outputs\etapa2\ablation_B10_ms_q10\" -ForegroundColor Green
Write-Host "     B11 : outputs\etapa2\ablation_B11_no_ln\" -ForegroundColor Green
Write-Host "     TTA : outputs\etapa2\eval_tta\" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
