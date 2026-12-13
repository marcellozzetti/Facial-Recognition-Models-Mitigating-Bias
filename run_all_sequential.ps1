# run_all_sequential.ps1 -- Script mestre sequencial
#
# Organiza TODAS as execucoes em ordem logica:
#   FASE 0: Auditoria por camadas (baseline diagnostico)
#   FASE 1: Config B5 -- Quantile Norm label-free (3 variantes x 3 seeds = 9 runs)
#   FASE 2: Config B6 -- Adversarial GRL Stage4 (3 lambda x 3 seeds = 9 runs)
#   FASE 3: Config B7 -- Adversarial GRL Stage3 inflexao (2 stages x 3 seeds = 6 runs)
#   FASE 4: Config B8 -- Group DRO (fase 2, pendente codigo)
#
# Uso:
#   .\run_all_sequential.ps1              # todas as fases
#   .\run_all_sequential.ps1 -StartPhase 1  # pular auditoria, comecar no B5
#   .\run_all_sequential.ps1 -OnlyPhase 0   # so a auditoria

param(
    [int]$StartPhase = 0,
    [int]$OnlyPhase  = -1
)

$ErrorActionPreference = "Stop"
$REPO = $PSScriptRoot
$LOG_DIR = Join-Path $REPO "outputs\run_logs"
New-Item -ItemType Directory -Force -Path $LOG_DIR | Out-Null

$START_TOTAL = Get-Date
$SUMMARY = New-Object System.Collections.Generic.List[string]

function Run-Phase {
    param(
        [int]    $PhaseNum,
        [string] $PhaseName,
        [string] $Script
    )

    if ($OnlyPhase -ge 0 -and $OnlyPhase -ne $PhaseNum) { return }
    if ($PhaseNum -lt $StartPhase) { return }

    $bar = "=" * 60
    Write-Host ""
    Write-Host $bar -ForegroundColor Cyan
    Write-Host "FASE $PhaseNum -- $PhaseName" -ForegroundColor Cyan
    Write-Host $bar -ForegroundColor Cyan

    $scriptPath = Join-Path $REPO $Script
    if (-not (Test-Path $scriptPath)) {
        Write-Host "SCRIPT NAO ENCONTRADO: $scriptPath" -ForegroundColor Red
        $script:SUMMARY.Add("FASE $PhaseNum [$PhaseName]: ERRO -- script nao encontrado")
        return
    }

    $ts_start = Get-Date
    Write-Host "Inicio: $($ts_start.ToString('yyyy-MM-dd HH:mm:ss'))" -ForegroundColor Gray

    $prevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $scriptPath
    $exitCode = $LASTEXITCODE
    $ErrorActionPreference = $prevEAP

    $ts_end  = Get-Date
    $elapsed = ($ts_end - $ts_start).ToString("hh\:mm\:ss")

    if ($exitCode -ne 0) {
        Write-Host "FASE $PhaseNum FALHOU (exit $exitCode)" -ForegroundColor Red
        $script:SUMMARY.Add("FASE $PhaseNum [$PhaseName]: FALHOU (exit=$exitCode, elapsed=$elapsed)")
        exit $exitCode
    }

    Write-Host "Fim: $($ts_end.ToString('yyyy-MM-dd HH:mm:ss')) | Duracao: $elapsed" -ForegroundColor Green
    $script:SUMMARY.Add("FASE $PhaseNum [$PhaseName]: OK (elapsed=$elapsed)")
}

# FASE 0 -- Auditoria por camadas
Run-Phase -PhaseNum 0 `
          -PhaseName "Auditoria camadas (A pretrained + A finetuned + B_clean)" `
          -Script "run_audit_pilot.ps1"

# FASE 1 -- Config B5: Quantile Norm label-free
Run-Phase -PhaseNum 1 `
          -PhaseName "Config B5 -- Quantile Norm label-free (9 runs)" `
          -Script "run_ablation_B5_quantile.ps1"

# FASE 2 -- Config B6: Adversarial GRL Stage4
Run-Phase -PhaseNum 2 `
          -PhaseName "Config B6 -- Adversarial GRL Stage4 (9 runs)" `
          -Script "run_ablation_B6_adversarial.ps1"

# FASE 3 -- Config B7: GRL no ponto de inflexao
Run-Phase -PhaseNum 3 `
          -PhaseName "Config B7 -- GRL Early Stage3 inflexao (6 runs)" `
          -Script "run_ablation_B7_grl_early.ps1"

# FASE 4 -- Config B8: Group DRO (placeholder)
if ($OnlyPhase -lt 0 -and 4 -ge $StartPhase) {
    Write-Host ""
    Write-Host ("=" * 60) -ForegroundColor Yellow
    Write-Host "FASE 4 -- Config B8: Group DRO [PENDENTE]" -ForegroundColor Yellow
    & (Join-Path $REPO "run_ablation_B8_groupdro.ps1")
    $SUMMARY.Add("FASE 4 [B8 GroupDRO]: PENDENTE (implementacao em 05_train_ablation.py)")
}

# Sumario final
$END_TOTAL  = Get-Date
$TOTAL_TIME = ($END_TOTAL - $START_TOTAL).ToString("hh\:mm\:ss")

Write-Host ""
Write-Host ("=" * 60) -ForegroundColor Green
Write-Host "EXECUCAO SEQUENCIAL COMPLETA" -ForegroundColor Green
Write-Host "Tempo total: $TOTAL_TIME" -ForegroundColor Green
Write-Host ""
Write-Host "RESUMO POR FASE:" -ForegroundColor Cyan
foreach ($line in $SUMMARY) {
    if ($line -match "FALHOU|ERRO") {
        Write-Host "  $line" -ForegroundColor Red
    } elseif ($line -match "PENDENTE") {
        Write-Host "  $line" -ForegroundColor Yellow
    } else {
        Write-Host "  $line" -ForegroundColor Green
    }
}

Write-Host ""
Write-Host "Outputs:" -ForegroundColor Cyan
Write-Host "  Auditoria:  outputs\auditoria_camadas\"
Write-Host "  B5:         outputs\etapa2\ablation_B5_quantile\"
Write-Host "  B6:         outputs\etapa2\ablation_B6_adversarial\"
Write-Host "  B7:         outputs\etapa2\ablation_B7_grl_early\"
