# Orquestrador B4 -> C -> F (2026-11-20, continuacao do ablation)
# B1, B2, B3 ja completos. Roda as 3 configs restantes em sequencia.
$ErrorActionPreference = "Stop"
$REPO = $PSScriptRoot
$start = Get-Date

Write-Host "=======================================================" -ForegroundColor Yellow
Write-Host " ABLATION B4 -> C -> F" -ForegroundColor Yellow
Write-Host " Inicio: $($start.ToString('yyyy-MM-dd HH:mm:ss'))" -ForegroundColor Yellow
Write-Host "=======================================================" -ForegroundColor Yellow

$steps = @(
    @{ label = "B4 (Multi-scale FiLM + ProtoWhitening)"; script = "run_ablation_B4_full.ps1" },
    @{ label = "C  (CLIP ViT-B/16 + FiLM)";              script = "run_ablation_C_full.ps1"  },
    @{ label = "F  (ProtoFiLM + Focal Loss)";             script = "run_ablation_F_full.ps1"  }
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
    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $scriptPath
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = $prevEAP

    if ($exitCode -ne 0) {
        Write-Host "FALHA em $($step.label) (exit $exitCode) - abortando." -ForegroundColor Red
        exit $exitCode
    }

    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $elapsed = [math]::Round(((Get-Date) - $start).TotalHours, 1)
    Write-Host "[$i/$total] CONCLUIDO $($step.label) | $ts2 (${elapsed}h decorridas)" -ForegroundColor Green
    Write-Host ""
}

$end = Get-Date
$totalH = [math]::Round(($end - $start).TotalHours, 2)
Write-Host "=======================================================" -ForegroundColor Yellow
Write-Host " ABLATION COMPLETO em ${totalH}h" -ForegroundColor Yellow
Write-Host " Fim: $($end.ToString('yyyy-MM-dd HH:mm:ss'))" -ForegroundColor Yellow
Write-Host "=======================================================" -ForegroundColor Yellow
