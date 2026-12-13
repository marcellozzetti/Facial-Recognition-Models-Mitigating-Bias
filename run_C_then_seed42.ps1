# run_C_then_seed42.ps1
# Aguarda fim do config_C_run.log (marcador "CONCLUIDO ablation_C3_text_cond_seed2")
# depois executa run_config_C_seed42_rerun.ps1

$ErrorActionPreference = "Continue"
$REPO    = $PSScriptRoot
$C_LOG   = Join-Path $REPO "outputs\etapa2\config_C_run.log"
$MARKER  = "CONCLUIDO ablation_C3_text_cond_seed2"
$POLL_S  = 60

function Stamp($msg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts] $msg"
}

Stamp "=== run_C_then_seed42 iniciado ==="
Stamp "Aguardando C3 seed=2 (marcador: '$MARKER')..."

$wait_count = 0
while ($true) {
    if (Test-Path $C_LOG) {
        $content = Get-Content $C_LOG -Raw -ErrorAction SilentlyContinue
        if ($content -and $content.Contains($MARKER)) {
            Stamp "C3 seed=2 concluido! Iniciando rerun seed=42..."
            break
        }
    }
    $wait_count++
    if ($wait_count % 10 -eq 0) {
        Stamp "Ainda aguardando C3 seed=2... ($($wait_count * $POLL_S)s decorridos)"
    }
    Start-Sleep -Seconds $POLL_S
}

$RERUN = Join-Path $REPO "run_config_C_seed42_rerun.ps1"
Stamp "Iniciando: $RERUN"
& powershell -NonInteractive -File $RERUN

Stamp "=== run_C_then_seed42 finalizado ==="
