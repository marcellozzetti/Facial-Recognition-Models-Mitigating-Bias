# run_ablation_B6_adversarial.ps1
# B6: Gradient Reversal Layer + adversarial z_mst invariance -- SEM labels raciais
#
# Ideia: adiciona cabeça adversarial que tenta PREVER z_mst a partir de Stage 4.
# O GRL inverte os gradientes: backbone é penalizado por codificar tom de pele.
# Resultado: features INVARIANTES a z_mst, sem qualquer label de raça.
#
# Base teórica: Ganin et al. JMLR 2016 (DANN -- domain adaptation via GRL).
# Aqui "domínio" = tom de pele (z_mst), não grupo racial.
#
# Variantes: λ ∈ {0.05, 0.10, 0.20} -- intensidade do penalty adversarial.

$ErrorActionPreference = "Stop"
$REPO  = $PSScriptRoot
$BASE  = Join-Path $REPO "outputs\etapa2\ablation_B6_adversarial"
$LOGS  = Join-Path $BASE "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$SEEDS = @(42)  # piloto: 1 seed para validar direcao

$LAMBDAS = @(0.05, 0.10, 0.20)

Write-Host "=== Config B6 -- Adversarial z_mst Invariance (GRL) ===" -ForegroundColor Cyan
Write-Host "Lambdas: $LAMBDAS | Sem labels raciais" -ForegroundColor Cyan
Write-Host "Saida: $BASE" -ForegroundColor Cyan

foreach ($lam in $LAMBDAS) {
    $lamTag = "B6_adv" + ("$lam" -replace "\.", "p")
    $vOut   = Join-Path $BASE $lamTag
    New-Item -ItemType Directory -Force -Path $vOut | Out-Null

    foreach ($seed in $SEEDS) {
        $jobTag = "${lamTag}_seed${seed}"
        $log    = Join-Path $LOGS "$jobTag.log"
        $ts     = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        Write-Host "[$ts] INICIANDO $jobTag (lambda=$lam)" -ForegroundColor Cyan

        $params = @(
            "pipelines/05_train_ablation.py",
            "--config-id",           "B",
            "--seed",                "$seed",
            "--max-epochs",          "10",
            "--patience",            "7",
            "--batch-size",          "64",
            "--num-workers",         "4",
            "--lr-backbone",         "5e-5",
            "--lr-head",             "5e-5",
            "--weight-decay",        "1e-8",
            "--head-dropout",        "0.2",
            "--label-smoothing",     "0.1",
            "--dataset-root",        "data/raw/bucket/fairface-img-margin025",
            "--train-labels",        "data/raw/fairface/train_labels.csv",
            "--val-labels",          "data/raw/fairface/val_labels.csv",
            "--mst-predictions",     "outputs/etapa1/fairface_train_mst.parquet",
            "--output",              $vOut,
            "--use-adversarial-zmst",
            "--adv-zmst-lambda",     "$lam"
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

Write-Host "`n=== B6 ADVERSARIAL COMPLETO ===" -ForegroundColor Green
Write-Host "Checkpoints: $BASE"
Write-Host "Logs:        $LOGS"
