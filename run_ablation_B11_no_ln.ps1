# run_ablation_B11_no_ln.ps1
# B11: Config B + quantile norm q10 + SEM LayerNorm no head
#
# Hipótese testada: a LayerNorm do head FiLM re-centra os canais após
# AvgPool, cancelando o efeito de beta (deslocamento afim do FiLM).
# Arquitetura padrão: AvgPool → Flatten → LayerNorm(768) → Linear
# B11:              AvgPool → Flatten → Linear (sem LN)
#
# Se B11 > B5: LN cancela beta, confirma o mecanismo do plateau.
# Se B11 ~ B5: LN não é o gargalo; explorar outras hipóteses.
#
# Derivação matemática:
#   FiLM: F' = γ⊙F + β (canal-a-canal)
#   AvgPool: f = γ⊙F_avg + β
#   LayerNorm: LN(f) = (f - mean(f)) / std(f) * w + b_ln
#     → mean(f) absorve β, cancelando deslocamento afim
#   Sem LN: β sobrevive intacto, gamma e beta ambos contribuem

$ErrorActionPreference = "Stop"
$REPO  = $PSScriptRoot
$BASE  = Join-Path $REPO "outputs\etapa2\ablation_B11_no_ln"
$LOGS  = Join-Path $BASE "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

Write-Host "=== Config B11 -- FiLM sem LayerNorm no head ===" -ForegroundColor Cyan
Write-Host "Head: AvgPool -> Flatten -> Linear (beta preservado)" -ForegroundColor Cyan
Write-Host "Referencia B5: Head com LN (beta cancelado)" -ForegroundColor Cyan
Write-Host "Saida: $BASE" -ForegroundColor Cyan

$tag   = "B11_q10_noln"
$vOut  = Join-Path $BASE $tag
New-Item -ItemType Directory -Force -Path $vOut | Out-Null
$log   = Join-Path $LOGS "${tag}_seed42_probe.log"
$ts    = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "[$ts] INICIANDO ${tag}_seed42 (probe 10 epocas)" -ForegroundColor Cyan

$params = @(
    "pipelines/05_train_ablation.py",
    "--config-id",        "B",
    "--seed",             "42",
    "--max-epochs",       "10",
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

Write-Host "`n=== B11 (sem LayerNorm) PROBE CONCLUIDO ===" -ForegroundColor Green
Write-Host "Checkpoint: $vOut"
Write-Host "Log:        $log"
Write-Host ""
Write-Host "Para comparar com B5 (com LayerNorm):"
Write-Host "  B5  checkpoint: outputs\etapa2\ablation_B5_quantile\B5_q10\B_q10_seed42.pt"
Write-Host "  B11 checkpoint: $vOut\B_q10_noln_seed42.pt"
