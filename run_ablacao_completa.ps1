# run_ablacao_completa.ps1
# Runner master: executa ablacao completa em ordem logica
#
# Ordem:
#   Fase 0  — calibracao de hiperparametros (4 runs 50ep, sem early stop)
#   Config A — baseline (A1=ResNet m025, A2=ResNet m125, A3=CLIP sem FiLM)
#   Config B — ResNet + FiLM ablation top-6 (B1-B6)
#   Config C — CLIP + FiLM (C1=bloco11, C2=bloco5, C3=text cond)
#
# Total estimado: ~90-100h GPU (sequencial)
# Auditoria: JSON metadata + per-class F1 + git hash por run
#
# Para rodar apenas uma fase: comente as outras ou rode os scripts individuais

$ErrorActionPreference = "Stop"
$REPO = $PSScriptRoot
$ts0  = Get-Date -Format "yyyy-MM-dd HH:mm:ss"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  ABLACAO COMPLETA — INICIO: $ts0" -ForegroundColor Cyan
Write-Host "  Repo: $REPO" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

function Invoke-Script {
    param([string]$ScriptName, [string]$Label)
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "`n[$ts] ==== $Label ====" -ForegroundColor Yellow
    & "$REPO\$ScriptName"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FALHA em $ScriptName (exit $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts2] $Label CONCLUIDO" -ForegroundColor Green
}

# ------------------------------------------------------------------ #
# Fase 0: Calibracao (justifica 40ep/patience=8)                     #
# ------------------------------------------------------------------ #
Invoke-Script "run_fase0.ps1" "Fase 0: Calibracao (50ep, 4 runs)"

# ------------------------------------------------------------------ #
# Config A: Baseline puro                                            #
# ------------------------------------------------------------------ #
Invoke-Script "run_ablation_A1.ps1" "Config A1: ResNet margin025 (3 seeds)"
Invoke-Script "run_ablation_A2.ps1" "Config A2: ResNet margin125 (3 seeds)"
Invoke-Script "run_ablation_A3.ps1" "Config A3: CLIP sem FiLM (3 seeds)"

# ------------------------------------------------------------------ #
# Config B: ResNet + FiLM ablation                                   #
# ------------------------------------------------------------------ #
Invoke-Script "run_ablation_B1.ps1" "Config B1: FiLM + z=0 / ablacao (3 seeds)"
Invoke-Script "run_ablation_B2.ps1" "Config B2: z_mst q10 / contribuicao principal (3 seeds)"
Invoke-Script "run_ablation_B3.ps1" "Config B3: whitening racial / upper bound (3 seeds)"
Invoke-Script "run_ablation_B4.ps1" "Config B4: Adversarial GRL (3 seeds)"
Invoke-Script "run_ablation_B5.ps1" "Config B5: Lab spatial ITA (3 seeds)"
Invoke-Script "run_ablation_B6.ps1" "Config B6: Focal Loss (3 seeds)"

# ------------------------------------------------------------------ #
# Config C: CLIP + FiLM                                              #
# ------------------------------------------------------------------ #
Invoke-Script "run_ablation_C1.ps1" "Config C1: CLIP + FiLM bloco 11 (3 seeds)"
Invoke-Script "run_ablation_C2.ps1" "Config C2: CLIP + FiLM bloco 5 (3 seeds)"
Invoke-Script "run_ablation_C3.ps1" "Config C3: CLIP + text cond (3 seeds)"

$tsF = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "`n============================================================" -ForegroundColor Green
Write-Host "  ABLACAO COMPLETA — FIM: $tsF" -ForegroundColor Green
Write-Host "  Resultados em: $REPO\outputs\etapa2\" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
