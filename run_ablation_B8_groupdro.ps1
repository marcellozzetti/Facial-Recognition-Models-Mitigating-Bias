# run_ablation_B8_groupdro.ps1
# B8: Group DRO com bins MST -- SEM labels raciais
#
# Sagawa et al. ICLR 2020 (Group DRO).
# Grupos definidos por quantis do score MST em vez de raca.
# Objetivo: minimizar a loss do PIOR grupo fotometrico por iteracao.
# q_g <- q_g * exp(eta * L_g) normalizado; loss = sum(q_g * L_g).
#
# Hipotese: B5 (quantile norm) + GroupDRO sobre os mesmos bins deve
# melhorar DR ao focar diretamente no grupo fotometrico mais dificil.

$ErrorActionPreference = "Stop"
$REPO  = $PSScriptRoot
$BASE  = Join-Path $REPO "outputs\etapa2\ablation_B8_groupdro"
$LOGS  = Join-Path $BASE "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

Write-Host "=== Config B8 -- Group DRO (Sagawa et al. ICLR 2020) ===" -ForegroundColor Cyan
Write-Host "Grupos: 10 bins quantile MST | eta=0.01" -ForegroundColor Cyan
Write-Host "Saida: $BASE" -ForegroundColor Cyan

$tag   = "B8_dro10"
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
    "--use-groupdro",
    "--groupdro-bins",  "10",
    "--groupdro-eta",   "0.01",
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

Write-Host "`n=== B8 GroupDRO PROBE CONCLUIDO ===" -ForegroundColor Green
Write-Host "Checkpoint: $vOut"
Write-Host "Log:        $log"
