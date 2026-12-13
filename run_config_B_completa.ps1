# run_config_B_completa.ps1
# Roda B1 -> B6 sequencialmente, 3 seeds cada.
# Skip automatico se o history.json da seed ja existir.
# B1: FiLM + z=0            | B2: FiLM + z_mst (contribuicao principal)
# B3: FiLM + whitening      | B4: FiLM + GRL adversarial
# B5: FiLM + Lab ITA        | B6: FiLM + z_mst + Focal Loss

$ErrorActionPreference = "Stop"
$REPO  = $PSScriptRoot
$SEEDS = @(42, 1, 2)

$CONFIGS = @(
    @{
        Id     = "B1"
        OutDir = "ablation_B1_film_zero"
        Prefix = "B1_zero"
        Flags  = @("--zero-z", "--use-quantile-norm", "--quantile-bins", "10")
        Desc   = "FiLM + z=0 (ablacao arquitetural)"
    },
    @{
        Id     = "B2"
        OutDir = "ablation_B2_zmst_q10"
        Prefix = "B2_q10"
        Flags  = @("--use-quantile-norm", "--quantile-bins", "10")
        Desc   = "FiLM + z_mst quantile-norm (contribuicao principal)"
    },
    @{
        Id     = "B3"
        OutDir = "ablation_B3_whitening_upper"
        Prefix = "B3_white"
        Flags  = @("--use-whitening")
        Desc   = "FiLM + whitening por raca (upper bound teorico)"
    },
    @{
        Id     = "B4"
        OutDir = "ablation_B4_adversarial_grl"
        Prefix = "B4_adv"
        Flags  = @("--use-adversarial-zmst", "--adv-zmst-lambda", "0.1", "--use-quantile-norm", "--quantile-bins", "10")
        Desc   = "FiLM + GRL adversarial (lambda=0.1)"
    },
    @{
        Id     = "B5"
        OutDir = "ablation_B5_lab_spatial"
        Prefix = "B5_lab"
        Flags  = @("--use-lab-spatial")
        Desc   = "FiLM + Lab ITA espacial (label-free)"
    },
    @{
        Id     = "B6"
        OutDir = "ablation_B6_focal_loss"
        Prefix = "B6_focal"
        Flags  = @("--use-quantile-norm", "--quantile-bins", "10", "--focal-loss")
        Desc   = "FiLM + z_mst + Focal Loss"
    }
)

$total   = $CONFIGS.Count * $SEEDS.Count
$done    = 0
$skipped = 0

Write-Host "=== Config B completa: $($CONFIGS.Count) configs x $($SEEDS.Count) seeds = $total runs ===" -ForegroundColor Cyan
Write-Host "Protocolo: 40ep / patience=8 / margin125 / ConvNeXt-T + FiLM" -ForegroundColor Cyan
Write-Host ""

foreach ($cfg in $CONFIGS) {
    $BASE = Join-Path $REPO "outputs\etapa2\$($cfg.OutDir)"
    $LOGS = Join-Path $BASE "logs"
    New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

    Write-Host "--- $($cfg.Id): $($cfg.Desc) ---" -ForegroundColor Yellow

    foreach ($seed in $SEEDS) {
        $jobTag = "$($cfg.Prefix)_seed${seed}"
        $log    = Join-Path $LOGS "${jobTag}.log"

        # Skip guard: pula se ja existe qualquer *_seed{seed}_history.json no diretorio
        $existing = Get-ChildItem $BASE -Filter "*_seed${seed}_history.json" -ErrorAction SilentlyContinue |
                    Where-Object { $_.Length -gt 50 }
        if ($existing) {
            Write-Host "  [SKIP] $jobTag - history ja existe: $($existing.Name)" -ForegroundColor DarkGray
            $skipped++
            continue
        }

        $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        Write-Host "  [$ts] INICIANDO $jobTag" -ForegroundColor Cyan

        $params = @(
            "pipelines/05_train_ablation.py",
            "--config-id",       "B",
            "--seed",            "$seed",
            "--max-epochs",      "40",
            "--patience",        "8",
            "--batch-size",      "64",
            "--num-workers",     "4",
            "--lr-backbone",     "5e-5",
            "--lr-head",         "5e-5",
            "--weight-decay",    "1e-8",
            "--head-dropout",    "0.2",
            "--label-smoothing", "0.1",
            "--dataset-root",    "data/raw/bucket/fairface-img-margin125",
            "--train-labels",    "data/raw/fairface/train_labels.csv",
            "--val-labels",      "data/raw/fairface/val_labels.csv",
            "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
            "--output",          $BASE
        ) + $cfg.Flags

        $prevEAP = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        & python -I @params 2>&1 | Tee-Object -FilePath $log
        $ErrorActionPreference = $prevEAP

        if ($LASTEXITCODE -ne 0) {
            Write-Host "  ERRO em $jobTag (exit $LASTEXITCODE)" -ForegroundColor Red
            exit $LASTEXITCODE
        }

        $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        Write-Host "  [$ts2] CONCLUIDO $jobTag" -ForegroundColor Green
        $done++
    }
    Write-Host ""
}

Write-Host "=== Config B COMPLETA ===" -ForegroundColor Green
Write-Host "Runs: $done executados | $skipped pulados | $total total" -ForegroundColor Green
