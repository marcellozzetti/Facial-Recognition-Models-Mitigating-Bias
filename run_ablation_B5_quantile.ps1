# run_ablation_B5_quantile.ps1
# B5: centralização por quantil do score MST -- SEM labels raciais
#
# Ideia: z̃ = z_mst − μ_bin  onde bins são quantis do score E[MST]=Σp_i·i
# Agrupa por similaridade fotométrica de tom de pele, sem informação de raça.
# Resposta à orientação: "passar informação racial ao classificador não é correto."
#
# Variantes testadas:
#   B5-10 : 10 bins (granularidade da escala Monk)
#   B5-20 : 20 bins (mais granular)
#   B5-7  : 7 bins (mesmo k de outros experimentos, comparável com B4)

$ErrorActionPreference = "Stop"
$REPO  = $PSScriptRoot
$BASE  = Join-Path $REPO "outputs\etapa2\ablation_B5_quantile"
$LOGS  = Join-Path $BASE "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$SEEDS = @(42)  # piloto: 1 seed para validar direcao

$VARIANTS = @(
    @{ Tag="B5_q10"; Bins=10 },
    @{ Tag="B5_q20"; Bins=20 },
    @{ Tag="B5_q7";  Bins=7  }
)

Write-Host "=== Config B5 -- Quantile Norm (label-free) ===" -ForegroundColor Cyan
Write-Host "Variantes: B5-q10 (10 bins), B5-q20 (20 bins), B5-q7 (7 bins)" -ForegroundColor Cyan
Write-Host "Saida: $BASE" -ForegroundColor Cyan

foreach ($v in $VARIANTS) {
    $tag   = $v.Tag
    $bins  = $v.Bins
    $vOut  = Join-Path $BASE $tag
    New-Item -ItemType Directory -Force -Path $vOut | Out-Null

    foreach ($seed in $SEEDS) {
        $jobTag = "${tag}_seed${seed}"
        $log    = Join-Path $LOGS "$jobTag.log"
        $ts     = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        Write-Host "[$ts] INICIANDO $jobTag (bins=$bins)" -ForegroundColor Cyan

        $params = @(
            "pipelines/05_train_ablation.py",
            "--config-id",      "B",
            "--seed",           "$seed",
            "--max-epochs",     "10",
            "--patience",       "7",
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
            "--quantile-bins",  "$bins"
        )

        $prevEAP = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & python -I @params 2>&1 | Tee-Object -FilePath $log
        $ErrorActionPreference = $prevEAP

        if ($LASTEXITCODE -ne 0) {
            Write-Host "ERRO em $jobTag (exit $LASTEXITCODE)" -ForegroundColor Red
            exit $LASTEXITCODE
        }
        $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        Write-Host "[$ts2] CONCLUIDO $jobTag" -ForegroundColor Green
    }
}

Write-Host "`n=== B5 QUANTILE COMPLETO ===" -ForegroundColor Green
Write-Host "Checkpoints: $BASE"
Write-Host "Logs:        $LOGS"
