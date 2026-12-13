# run_queue_post_C4_seed42.ps1
# Fila completa de experimentos para rodar APÓS C4 seed=42 concluir.
# Ordem: Config B (B3→B7→MTCNN→B8→B9) → Config D (D1-D4) → Config C (C4 s1+2 → C5→C6)
#
# ATENÇÃO: GPU 12 GB (RTX 4070 Super) — execução estritamente sequencial.
# Tempo estimado total: ~7-10 dias.
#
# Para rodar: .\run_queue_post_C4_seed42.ps1
# Pode ser interrompido e retomado (cada sub-script verifica saída existente)

$ErrorActionPreference = "Continue"
$REPO = $PSScriptRoot
$START = Get-Date

function Invoke-Step {
    param([string]$StepName, [string]$Script)
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "" -ForegroundColor White
    Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Magenta
    Write-Host "[$ts] ETAPA: $StepName" -ForegroundColor Magenta
    Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor Magenta

    & (Join-Path $REPO $Script)

    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERRO em $StepName (exit $LASTEXITCODE) — fila interrompida." -ForegroundColor Red
        exit $LASTEXITCODE
    }
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts2] ETAPA CONCLUIDA: $StepName" -ForegroundColor Green
}

# ── CONFIG B ──────────────────────────────────────────────────────────────────
Invoke-Step "B3 rerun (z_mst whitening racial, 3 seeds)"       "run_ablation_B3_rerun.ps1"
Invoke-Step "B7 random backbone (whitening + imagem aleatória)" "run_ablation_B7_random_bb.ps1"
Invoke-Step "MTCNN precompute (pré-requisito Model Guidance)"   "run_precompute_mtcnn.ps1"
Invoke-Step "B8 + B9 (Config B + Model Guidance λ=0.01/0.1)"   "run_ablation_B8_B9.ps1"

# ── CONFIG D ──────────────────────────────────────────────────────────────────
Invoke-Step "D1-D4 (SigLIP-SO400M ± FiLM, margin025/125)"      "run_ablation_D1_D4.ps1"

# ── CONFIG C (seeds 1+2 e Model Guidance) ────────────────────────────────────
Invoke-Step "C4 seeds 1+2 (ViT-L/14 + FiLM)"                  "run_ablation_C4_seeds1_2.ps1"
Invoke-Step "C5 + C6 (Config C + Model Guidance λ=0.01/0.1)"   "run_ablation_C5_C6.ps1"

$END  = Get-Date
$MINS = [math]::Round(($END - $START).TotalMinutes, 1)
Write-Host ""
Write-Host "════════════════════════════════════════════════════════════════" -ForegroundColor Cyan
Write-Host "FILA COMPLETA em $MINS minutos. Outputs em outputs/etapa2/" -ForegroundColor Cyan
Write-Host "════════════════════════════════════════════════════════════════" -ForegroundColor Cyan
