# run_pilots_B14_to_B17_rerun.ps1
# Re-run B14-B17 apos correcao do bug cond_dim (proto_model=None nao passava film_stage_index/use_cond_encoder)

$ErrorActionPreference = "Continue"
$REPO = $PSScriptRoot

$PILOTS = @(
    @{ Script="run_ablation_B14_stage3_film.ps1"; Name="B14 (FiLM Stage3 384ch)"       },
    @{ Script="run_ablation_B15_cond_enc.ps1";    Name="B15 (cond_encoder MLP)"        },
    @{ Script="run_ablation_B16_lab_spatial.ps1"; Name="B16 (lab_spatial ITA 3strips)" },
    @{ Script="run_ablation_B17_focal.ps1";       Name="B17 (Focal Loss)"              }
)

$total = $PILOTS.Count
$idx   = 0

$tsStart = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "[$tsStart] === RERUN B14-B17 START ($total configs, seed=42, 15ep) ===" -ForegroundColor Magenta

foreach ($p in $PILOTS) {
    $idx++
    $scriptPath = Join-Path $REPO $p.Script
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host ""
    Write-Host "[$ts] [$idx/$total] $($p.Name)" -ForegroundColor Cyan

    & $scriptPath

    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERRO em $($p.Name) (exit $LASTEXITCODE)" -ForegroundColor Red
        exit $LASTEXITCODE
    }
    $ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts2] [$idx/$total] OK: $($p.Name)" -ForegroundColor Green
}

$tsEnd = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host ""
Write-Host "[$tsEnd] === RERUN B14-B17 CONCLUIDO ===" -ForegroundColor Magenta
