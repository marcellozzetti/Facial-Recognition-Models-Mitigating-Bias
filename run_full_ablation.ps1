# Orquestrador completo do ablation -- Etapa 2
#
# Ordem de execução:
#   B1 = Config B (FiLM + z_mst bruto)          run_ablation_B_clean.ps1
#   B2 = Config B + z-score global               run_ablation_B_global_norm.ps1
#   B4 = Config B4 (Multi-scale FiLM + Proto)    run_ablation_B4_full.ps1
#   C  = Config C (CLIP ViT-B/16 + FiLM)        run_ablation_C_full.ps1
#   F  = Config F (ProtoFiLM + Focal Loss g=2)   run_ablation_F_full.ps1
#
# B3 (oracle, labels raciais) já concluído em outputs/etapa2/ablation/.
# Cada sub-script roda 3 seeds (42, 1, 2) × 50 épocas, patience=999.
#
# Tempo estimado (GPU única, ~6 min/epoch ConvNeXt / ~13 min/epoch CLIP):
#   B1: 3 × 50 × 6 min  ≈ 15h
#   B2: 3 × 50 × 6 min  ≈ 15h
#   B4: 3 × 50 × 6 min  ≈ 15h
#   C:  3 × 50 × 13 min ≈ 32.5h
#   F:  3 × 50 × 6 min  ≈ 15h
#   TOTAL: ~92h

$ErrorActionPreference = "Stop"
$REPO = $PSScriptRoot
$start = Get-Date

$steps = @(
    @{ label = "B1 (FiLM bruto)";           script = "run_ablation_B_clean.ps1"       },
    @{ label = "B2 (FiLM global norm)";      script = "run_ablation_B_global_norm.ps1" },
    @{ label = "B4 (Multi-scale FiLM)";      script = "run_ablation_B4_full.ps1"       },
    @{ label = "C  (CLIP + FiLM)";           script = "run_ablation_C_full.ps1"        },
    @{ label = "F  (ProtoFiLM + Focal Loss)"; script = "run_ablation_F_full.ps1"       }
)

$total = $steps.Count
$i = 0

Write-Host "=======================================================" -ForegroundColor Yellow
Write-Host " ABLATION COMPLETO - Etapa 2  (5 configs, 3 seeds, 50ep)" -ForegroundColor Yellow
Write-Host " Inicio: $($start.ToString("yyyy-MM-dd HH:mm:ss"))" -ForegroundColor Yellow
Write-Host "=======================================================" -ForegroundColor Yellow
Write-Host ""

foreach ($step in $steps) {
    $i++
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "-------------------------------------------------------" -ForegroundColor Cyan
    Write-Host "[$i/$total] $($step.label) | $ts" -ForegroundColor Cyan
    Write-Host "-------------------------------------------------------" -ForegroundColor Cyan

    $scriptPath = Join-Path $REPO $step.script
    & $scriptPath

    if ($LASTEXITCODE -ne 0) {
        Write-Host "FALHA em $($step.label) (exit $LASTEXITCODE) - abortando orquestrador." -ForegroundColor Red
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
Write-Host " ABLATION COMPLETO em ${totalH}h" -ForegroundColor Yellow
Write-Host " Fim: $($end.ToString("yyyy-MM-dd HH:mm:ss"))" -ForegroundColor Yellow
Write-Host "=======================================================" -ForegroundColor Yellow
