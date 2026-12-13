# run_ablacao_completa.ps1
# Runner master: executa ablacao completa em ordem logica
#
# Ordem:
#   Analise de Convergencia — 4 runs 50ep sem early stop (justifica max_epochs=40 e patience=8)
#   Config A — baseline (A1=ResNet m025, A2=ResNet m125, A3=CLIP sem FiLM)
#   Config B — ResNet + FiLM ablation top-6 (B1-B6)
#   Config C — CLIP + FiLM (C1=bloco11, C2=bloco5, C3=text cond)

$ErrorActionPreference = "Stop"
$REPO = $PSScriptRoot
$ts0  = Get-Date -Format "yyyy-MM-dd HH:mm:ss"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  ABLACAO COMPLETA INICIO: $ts0" -ForegroundColor Cyan
Write-Host "  Repo: $REPO" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

$SCRIPTS = @(
    "run_analise_convergencia.ps1",
    "run_analise_convergencia_C.ps1",
    "run_ablation_A1.ps1",
    "run_ablation_A2.ps1",
    "run_ablation_A3.ps1",
    "run_ablation_B1.ps1",
    "run_ablation_B2.ps1",
    "run_ablation_B3.ps1",
    "run_ablation_B4.ps1",
    "run_ablation_B5.ps1",
    "run_ablation_B6.ps1",
    "run_ablation_C1.ps1",
    "run_ablation_C2.ps1",
    "run_ablation_C3.ps1"
)

foreach ($script in $SCRIPTS) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "`n[$ts] ==== $script ====" -ForegroundColor Yellow

    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & "$REPO\$script"
    $ec = $LASTEXITCODE
    $ErrorActionPreference = $prevEAP

    if ($ec -ne 0) {
        Write-Host "FALHA em $script (exit $ec)" -ForegroundColor Red
        throw "Falha em $script"
    }

    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts2] $script CONCLUIDO" -ForegroundColor Green
}

$tsF = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "`n============================================================" -ForegroundColor Green
Write-Host "  ABLACAO COMPLETA FIM: $tsF" -ForegroundColor Green
Write-Host "  Resultados em: $REPO\outputs\etapa2\" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
