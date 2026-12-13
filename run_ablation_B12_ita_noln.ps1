# run_ablation_B12_ita_noln.ps1
# B12: Config B + quantile norm q10 + ITA estendido (cond_dim=11) + SEM LayerNorm no head
#
# Combina os dois achados dos pilotos:
#   B9  (z+ITA, cond_dim=11): melhor F1=0.7159 — sinal ITA util
#   B11 (sem LN):             F1=0.7157, DR=0.6518 — LN cancelava beta do FiLM
#
# Hipotese: a combinacao (ITA + sem LN) permite que tanto gamma quanto beta
# do FiLM operem sobre um sinal condicionante mais rico, sem que a LN anule o beta.
#
# Flags:
#   --use-ita-ext       : appenda ITA ao z_mst -> cond_dim=11
#   --no-head-layernorm : remove LN do head (AvgPool -> Flatten -> Linear)
#   --use-quantile-norm : z~ = z_mst - mu_bin  (B5 quantile norm)
#
# Referencia:
#   B5  : F1=0.7145  DR=0.6512  (cond_dim=10, com LN)
#   B9  : F1=0.7159             (cond_dim=11, com LN)
#   B11 : F1=0.7157  DR=0.6518  (cond_dim=10, sem LN)
#   B12 : ?                     (cond_dim=11, sem LN)  <- este experimento

$ErrorActionPreference = "Stop"
$REPO  = $PSScriptRoot
$BASE  = Join-Path $REPO "outputs\etapa2\ablation_B12_ita_noln"
$LOGS  = Join-Path $BASE "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

Write-Host "=== Config B12 -- z+ITA + sem LayerNorm no head ===" -ForegroundColor Cyan
Write-Host "cond_dim=11 (z_mst 10-dim + ITA), head sem LN" -ForegroundColor Cyan
Write-Host "Referencia B5: F1=0.7145 DR=0.6512" -ForegroundColor Cyan
Write-Host "Saida: $BASE" -ForegroundColor Cyan

$tag   = "B12_q10_ita_noln"
$vOut  = Join-Path $BASE $tag
New-Item -ItemType Directory -Force -Path $vOut | Out-Null
$log   = Join-Path $LOGS "${tag}_seed42_probe.log"
$ts    = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "[$ts] INICIANDO ${tag}_seed42 (probe 15 epocas)" -ForegroundColor Cyan

$params = @(
    "pipelines/05_train_ablation.py",
    "--config-id",        "B",
    "--seed",             "42",
    "--max-epochs",       "15",
    "--patience",         "999",
    "--batch-size",       "64",
    "--num-workers",      "4",
    "--lr-backbone",      "5e-5",
    "--lr-head",          "5e-5",
    "--weight-decay",     "1e-8",
    "--head-dropout",     "0.2",
    "--label-smoothing",  "0.1",
    "--dataset-root",     "data/raw/bucket/fairface-img-margin025",
    "--train-labels",     "data/raw/fairface/train_labels.csv",
    "--val-labels",       "data/raw/fairface/val_labels.csv",
    "--mst-predictions",  "outputs/etapa1/fairface_train_mst.parquet",
    "--output",           $vOut,
    "--use-quantile-norm",
    "--quantile-bins",    "10",
    "--use-ita-ext",
    "--ita-sample-n",     "2000",
    "--no-head-layernorm",
    "--device",           "cuda"
)

$prevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
python -I @params 2>&1 | Tee-Object -FilePath $log
$ErrorActionPreference = $prevEAP

if ($LASTEXITCODE -eq 0) {
    Write-Host "[$( Get-Date -Format 'yyyy-MM-dd HH:mm:ss' )] CONCLUIDO ${tag}_seed42" -ForegroundColor Green
} else {
    Write-Host "ERRO em ${tag}_seed42 (exit $LASTEXITCODE)" -ForegroundColor Red
    exit $LASTEXITCODE
}

Write-Host "`n=== B12 (z+ITA + sem LayerNorm) PROBE CONCLUIDO ===" -ForegroundColor Green
Write-Host "Checkpoint: $vOut"
Write-Host "Log:        $log"
Write-Host ""
Write-Host "Comparar com:"
Write-Host "  B5  (baseline)  : outputs\etapa2\ablation_B5_quantile\B5_q10\B_q10_seed42.pt"
Write-Host "  B9  (z+ITA)     : outputs\etapa2\ablation_B9_zext_ita\B9_q10_ita\B_q10_ita_seed42.pt"
Write-Host "  B11 (sem LN)    : outputs\etapa2\ablation_B11_no_ln\B11_q10_noln\B_q10_noln_seed42.pt"
Write-Host "  B12 (combinado) : $vOut\B_q10_ita_noln_seed42.pt"
