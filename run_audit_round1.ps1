# run_audit_round1.ps1
# Rodada 1 de auditoria: layer activations (A e B5) + plateau analysis

$ErrorActionPreference = "Continue"
$REPO  = $PSScriptRoot
$OUT   = Join-Path $REPO "outputs\etapa2\audit_round1"
New-Item -ItemType Directory -Force -Path $OUT | Out-Null

$CKPT_A    = "outputs/etapa2/ablation/A_seed42.pt"
$CKPT_B5   = "outputs/etapa2/ablation_B5_quantile/B5_q10/B_q10_seed42.pt"
$VAL_CSV   = "data/raw/fairface/val_labels.csv"
$TRAIN_CSV = "data/raw/fairface/train_labels.csv"
$DATA_ROOT = "data/raw/bucket/fairface-img-margin025"
$MST_PKL   = "outputs/etapa1/fairface_train_mst.parquet"
$PILOTS    = "2000"

Write-Host "=== AUDITORIA ROUND 1 ===" -ForegroundColor Magenta

# [1] Layer activations: Config A pre-trained (sem fine-tuning)
Write-Host "[1/4] Layer activations - Config A (ImageNet, sem ckpt)" -ForegroundColor Cyan
$p1 = @(
    "pipelines/audit_layer_activations.py",
    "--config-id",    "A",
    "--val-labels",   $VAL_CSV,
    "--dataset-root", $DATA_ROOT,
    "--mst-predictions", $MST_PKL,
    "--output",       "$OUT/layer_A_pretrain",
    "--pilot-samples",$PILOTS,
    "--device",       "cuda"
)
python -I @p1
if ($LASTEXITCODE -ne 0) { Write-Host "ERRO [1] exit=$LASTEXITCODE" -ForegroundColor Red; exit $LASTEXITCODE }

# [2] Layer activations: Config A fine-tuned
Write-Host "[2/4] Layer activations - Config A fine-tuned (seed=42)" -ForegroundColor Cyan
$p2 = @(
    "pipelines/audit_layer_activations.py",
    "--config-id",    "A",
    "--checkpoint",   $CKPT_A,
    "--val-labels",   $VAL_CSV,
    "--dataset-root", $DATA_ROOT,
    "--mst-predictions", $MST_PKL,
    "--output",       "$OUT/layer_A_finetuned",
    "--pilot-samples",$PILOTS,
    "--device",       "cuda"
)
python -I @p2
if ($LASTEXITCODE -ne 0) { Write-Host "ERRO [2] exit=$LASTEXITCODE" -ForegroundColor Red; exit $LASTEXITCODE }

# [3] Layer activations: Config B5
Write-Host "[3/4] Layer activations - Config B5 (FiLM, seed=42)" -ForegroundColor Cyan
$p3 = @(
    "pipelines/audit_layer_activations.py",
    "--config-id",    "B",
    "--checkpoint",   $CKPT_B5,
    "--val-labels",   $VAL_CSV,
    "--dataset-root", $DATA_ROOT,
    "--mst-predictions", $MST_PKL,
    "--output",       "$OUT/layer_B5",
    "--pilot-samples",$PILOTS,
    "--device",       "cuda"
)
python -I @p3
if ($LASTEXITCODE -ne 0) { Write-Host "ERRO [3] exit=$LASTEXITCODE" -ForegroundColor Red; exit $LASTEXITCODE }

# [4] Plateau analysis: A vs B5
Write-Host "[4/4] Plateau analysis - Config A vs B5" -ForegroundColor Cyan
$p4 = @(
    "pipelines/audit_plateau_b5.py",
    "--ckpt-a",       $CKPT_A,
    "--ckpt-b5",      $CKPT_B5,
    "--dataset-root", $DATA_ROOT,
    "--train-labels", $TRAIN_CSV,
    "--val-labels",   $VAL_CSV,
    "--mst-parquet",  $MST_PKL,
    "--output-dir",   "$OUT/plateau_a_vs_b5",
    "--device",       "cuda"
)
python -I @p4
if ($LASTEXITCODE -ne 0) { Write-Host "ERRO [4] exit=$LASTEXITCODE" -ForegroundColor Red; exit $LASTEXITCODE }

Write-Host "=== AUDITORIA ROUND 1 CONCLUIDA ===" -ForegroundColor Green
Write-Host "Resultados: $OUT" -ForegroundColor Green
