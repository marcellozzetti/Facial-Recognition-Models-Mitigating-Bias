# Retomada do ablation apos reboot (2026-11-18)
# B1 completo; B2 seeds 42+1 completos; B2 seed=2 interrompida em ep=31.
# Ordem: B2 seed=2 (recomecar do zero) -> B4 -> C -> F
$ErrorActionPreference = "Stop"
$REPO = $PSScriptRoot
$start = Get-Date

Write-Host "=======================================================" -ForegroundColor Yellow
Write-Host " ABLATION RETOMADA - B2s2 + B4 + C + F" -ForegroundColor Yellow
Write-Host " Inicio: $($start.ToString("yyyy-MM-dd HH:mm:ss"))" -ForegroundColor Yellow
Write-Host "=======================================================" -ForegroundColor Yellow
Write-Host ""

# --- B2 seed=2 apenas ---
$OUT_B2  = Join-Path $REPO "outputs\etapa2\ablation_B_global_norm"
$LOGS_B2 = Join-Path $OUT_B2 "logs"
New-Item -ItemType Directory -Force -Path $LOGS_B2 | Out-Null

$tag = "cfgB_seed2"
$log = Join-Path $LOGS_B2 "${tag}_resumed.log"
$ts  = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "-------------------------------------------------------" -ForegroundColor Cyan
Write-Host "[B2 seed=2] INICIANDO | $ts" -ForegroundColor Cyan
Write-Host "-------------------------------------------------------" -ForegroundColor Cyan

$params = @(
    "pipelines/05_train_ablation.py",
    "--config-id",        "B",
    "--use-global-norm",
    "--seed",             "2",
    "--max-epochs",       "50",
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
    "--output",           $OUT_B2
)

$prevEAP = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& python -I @params 2>&1 | Tee-Object -FilePath $log
$ErrorActionPreference = $prevEAP

if ($LASTEXITCODE -ne 0) {
    Write-Host "FALHA em B2 seed=2 (exit $LASTEXITCODE) - abortando." -ForegroundColor Red
    exit $LASTEXITCODE
}
$ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "[B2 seed=2] CONCLUIDO | $ts2" -ForegroundColor Green
Write-Host ""

# --- B4, C, F via sub-scripts ---
$steps = @(
    @{ label = "B4 (Multi-scale FiLM)";          script = "run_ablation_B4_full.ps1"       },
    @{ label = "C  (CLIP + FiLM)";               script = "run_ablation_C_full.ps1"        },
    @{ label = "F  (ProtoFiLM + Focal Loss)";    script = "run_ablation_F_full.ps1"       }
)

$total = $steps.Count
$i = 0

foreach ($step in $steps) {
    $i++
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "-------------------------------------------------------" -ForegroundColor Cyan
    Write-Host "[$i/$total] $($step.label) | $ts" -ForegroundColor Cyan
    Write-Host "-------------------------------------------------------" -ForegroundColor Cyan

    $scriptPath = Join-Path $REPO $step.script
    & $scriptPath

    if ($LASTEXITCODE -ne 0) {
        Write-Host "FALHA em $($step.label) (exit $LASTEXITCODE) - abortando." -ForegroundColor Red
        exit $LASTEXITCODE
    }

    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $elapsed = [math]::Round(((Get-Date) - $start).TotalHours, 1)
    Write-Host "[$i/$total] OK - $($step.label) | $ts2 (${elapsed}h decorridas)" -ForegroundColor Green
    Write-Host ""
}

$end = Get-Date
$totalH = [math]::Round(($end - $start).TotalHours, 2)
Write-Host "=======================================================" -ForegroundColor Yellow
Write-Host " ABLATION RETOMADA COMPLETO em ${totalH}h" -ForegroundColor Yellow
Write-Host " Fim: $($end.ToString("yyyy-MM-dd HH:mm:ss"))" -ForegroundColor Yellow
Write-Host "=======================================================" -ForegroundColor Yellow
