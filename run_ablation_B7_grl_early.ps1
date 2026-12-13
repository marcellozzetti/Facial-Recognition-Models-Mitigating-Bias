# run_ablation_B7_grl_early.ps1
# B7: GRL adversarial no ponto de inflexão racial -- ANTES da explosão de viés
#
# Achado chave da auditoria por camadas:
#   race_probe_F1: features[4]=0.68 -> features[5]=0.9966 (+46pp em 1 estágio)
#   O Stage 3 (features[5], 384ch) é o inflection point onde informação racial
#   se concentra no backbone. B6 aplica GRL em features[7] (Stage4, DEPOIS).
#   B7 aplica GRL em features[5] (Stage3, NO ponto de inflexão) -> mais eficaz.
#
# Base teórica: Yin et al. AAAI 2025 (MABR -- Multi-Attribute Bias Regularization).
# Adaptação: "domínio" = tom de pele (z_mst), não atributo sensível discreto.
#
# Variantes:
#   B7_stage5 : GRL em features[5] = Stage3  384ch (inflection point) ← principal
#   B7_stage6 : GRL em features[6] = down    768ch (entre stage3 e stage4)

$ErrorActionPreference = "Stop"
$REPO  = $PSScriptRoot
$BASE  = Join-Path $REPO "outputs\etapa2\ablation_B7_grl_early"
$LOGS  = Join-Path $BASE "logs"
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$SEEDS = @(42)  # piloto: 1 seed para validar direcao

# stage=5 -> 384ch (inflection point) | stage=6 -> 768ch (após downsampling)
$VARIANTS = @(
    @{ Tag="B7_stage5"; Stage=5; Lam=0.10 },
    @{ Tag="B7_stage6"; Stage=6; Lam=0.10 }
)

Write-Host "=== Config B7 -- GRL Early (ponto de inflexão racial) ===" -ForegroundColor Cyan
Write-Host "Variantes: stage5 (384ch, inflection), stage6 (768ch)" -ForegroundColor Cyan
Write-Host "Referencia: Yin et al. AAAI 2025 (MABR)" -ForegroundColor Cyan
Write-Host "Saida: $BASE" -ForegroundColor Cyan

foreach ($v in $VARIANTS) {
    $tag   = $v.Tag
    $stage = $v.Stage
    $lam   = $v.Lam
    $vOut  = Join-Path $BASE $tag
    New-Item -ItemType Directory -Force -Path $vOut | Out-Null

    foreach ($seed in $SEEDS) {
        $jobTag = "${tag}_seed${seed}"
        $log    = Join-Path $LOGS "$jobTag.log"
        $ts     = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        Write-Host "[$ts] INICIANDO $jobTag (stage=$stage, lambda=$lam)" -ForegroundColor Cyan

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
            "--adv-zmst-lambda",     "$lam",
            "--adv-zmst-stage",      "$stage"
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

Write-Host "`n=== B7 GRL EARLY COMPLETO ===" -ForegroundColor Green
Write-Host "Checkpoints: $BASE"
Write-Host "Logs:        $LOGS"
