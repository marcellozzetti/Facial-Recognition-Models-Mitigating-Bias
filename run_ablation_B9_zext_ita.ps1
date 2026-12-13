# run_ablation_B9_zext_ita.ps1
# B9: z estendido com ITA (Individual Typology Angle)
#
# z_mst (10-dim) + ITA = arctan2(L*-50, b*) no espaco CIELAB --> cond_dim=11
# ITA tem maior variacao intra-grupo no range medio (3-5) onde z_mst falha.
#
# Hipotese: adicionar um sinal continuo de luminancia LAB independente do MST
# aumenta a separabilidade fotometrica para East Asian/Latino/Middle Eastern
# e quebra o plato F1~0.71.
#
# Variantes:
#   B9_q10_ita : quantile norm q10 + ITA  (combinacao B5+ITA)

$ErrorActionPreference = "Stop"
$REPO  = $PSScriptRoot
$BASE  = Join-Path $REPO "outputs\etapa2\ablation_B9_zext_ita"
$LOGS  = Join-Path $BASE "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

Write-Host "=== Config B9 -- z estendido com ITA ===" -ForegroundColor Cyan
Write-Host "cond_dim: 10 (z_mst q10) + 1 (ITA CIELAB) = 11" -ForegroundColor Cyan
Write-Host "Saida: $BASE" -ForegroundColor Cyan

$tag   = "B9_q10_ita"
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
    "--use-quantile-norm",
    "--quantile-bins",  "10",
    "--use-ita-ext",
    "--ita-sample-n",   "2000",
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

Write-Host "`n=== B9 z+ITA PROBE CONCLUIDO ===" -ForegroundColor Green
Write-Host "Checkpoint: $vOut"
Write-Host "Log:        $log"
