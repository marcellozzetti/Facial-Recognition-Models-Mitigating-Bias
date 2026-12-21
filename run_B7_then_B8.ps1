# Roda B7 (stage5 + stage6 em sequencia) e depois B8
# Uso: .\run_B7_then_B8.ps1
$ErrorActionPreference = "Stop"
$REPO = $PSScriptRoot

Write-Host "=== Fila: B7 -> B8 (seed=42) ===" -ForegroundColor Cyan

Write-Host "`n[1/2] Iniciando B7..." -ForegroundColor Yellow
& "$REPO\run_ablation_B7_grl_early.ps1"

Write-Host "`n[2/2] B7 concluido. Iniciando B8..." -ForegroundColor Yellow
& "$REPO\run_ablation_B8_groupdro.ps1"

Write-Host "`n=== B7 + B8 concluidos ===" -ForegroundColor Green
