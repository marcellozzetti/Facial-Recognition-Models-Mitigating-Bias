# run_pilots_B13_to_B17.ps1
# Runner sequencial: pilots B13 ate B17 (seed=42, 10 epochs cada)
#
# B13: lr-backbone=2e-4 (backbone underfitting?)
# B14: FiLM em Stage3 (inflection point, 384ch)
# B15: MLP encoder em z antes do FiLM (representacao mais rica)
# B16: ITA espacial 3-faixas (cond_dim=3, label-free)
# B17: Focal Loss (foco em exemplos dificeis)

$ErrorActionPreference = "Continue"
$REPO = $PSScriptRoot

$PILOTS = @(
    @{ Script="run_ablation_B13_higherlr.ps1";   Name="B13 (lr-backbone=2e-4)"        },
    @{ Script="run_ablation_B14_stage3_film.ps1"; Name="B14 (FiLM Stage3 384ch)"       },
    @{ Script="run_ablation_B15_cond_enc.ps1";    Name="B15 (cond_encoder MLP)"        },
    @{ Script="run_ablation_B16_lab_spatial.ps1"; Name="B16 (lab_spatial ITA 3strips)" },
    @{ Script="run_ablation_B17_focal.ps1";       Name="B17 (Focal Loss)"              }
)

$total = $PILOTS.Count
$idx   = 0

$tsStart = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "[$tsStart] === PILOTS B13-B17 START ($total configs, seed=42, 15ep cada) ===" -ForegroundColor Magenta

foreach ($p in $PILOTS) {
    $idx++
    $scriptPath = Join-Path $REPO $p.Script
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host ""
    Write-Host "[$ts] [$idx/$total] $($p.Name)" -ForegroundColor Cyan
    Write-Host "Script: $scriptPath" -ForegroundColor DarkGray

    & $scriptPath

    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERRO em $($p.Name) (exit $LASTEXITCODE)" -ForegroundColor Red
        Write-Host "Abortando sequencia." -ForegroundColor Red
        exit $LASTEXITCODE
    }
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts2] [$idx/$total] OK: $($p.Name)" -ForegroundColor Green
}

$tsEnd = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host ""
Write-Host "[$tsEnd] === PILOTS B13-B17 CONCLUIDOS ===" -ForegroundColor Magenta
Write-Host "Resultados:"
Write-Host "  B13: outputs\etapa2\ablation_B13_higherlr"
Write-Host "  B14: outputs\etapa2\ablation_B14_stage3_film"
Write-Host "  B15: outputs\etapa2\ablation_B15_cond_enc"
Write-Host "  B16: outputs\etapa2\ablation_B16_lab_spatial"
Write-Host "  B17: outputs\etapa2\ablation_B17_focal"
