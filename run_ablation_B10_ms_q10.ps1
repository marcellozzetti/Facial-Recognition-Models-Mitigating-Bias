# run_ablation_B10_ms_q10.ps1
# B10: FiLM multi-escala (Stages 2+3+4) + quantile norm q10
#
# Combina:
#   B4 (multi-scale FiLM: Stages 2=192ch, 3=384ch, 4=768ch)
#   B5 (quantile norm q10: z~=z-mu_bin)
#
# Hipotese: intervir ANTES do ponto de inflexao racial (Stage 3) com FiLM
# pode prevenir a codificacao da identidade etnica no backbone, combinado
# com a normalizacao por quantil que remove viés fotometrico de baixa ordem.
#
# Referencia: Perez et al. AAAI 2018 -- multi-stage e o uso canonico do FiLM.

$ErrorActionPreference = "Stop"
$REPO  = $PSScriptRoot
$BASE  = Join-Path $REPO "outputs\etapa2\ablation_B10_ms_q10"
$LOGS  = Join-Path $BASE "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

Write-Host "=== Config B10 -- Multi-scale FiLM + Quantile q10 ===" -ForegroundColor Cyan
Write-Host "FiLM em Stages 2+3+4 do ConvNeXt-T + B5 quantile norm" -ForegroundColor Cyan
Write-Host "Saida: $BASE" -ForegroundColor Cyan

$tag   = "B10_ms_q10"
$vOut  = Join-Path $BASE $tag
New-Item -ItemType Directory -Force -Path $vOut | Out-Null
$log   = Join-Path $LOGS "${tag}_seed42_probe.log"
$ts    = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "[$ts] INICIANDO ${tag}_seed42 (probe 10 epocas)" -ForegroundColor Cyan

$params = @(
    "pipelines/05_train_ablation.py",
    "--config-id",      "B",
    "--seed",           "42",
    "--max-epochs",     "10",
    "--patience",       "999",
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
    "--output",         $vOut,
    "--use-multiscale-film",
    "--use-quantile-norm",
    "--quantile-bins",  "10",
    "--device",         "cuda"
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

Write-Host "`n=== B10 Multi-scale + q10 PROBE CONCLUIDO ===" -ForegroundColor Green
Write-Host "Checkpoint: $vOut"
Write-Host "Log:        $log"
