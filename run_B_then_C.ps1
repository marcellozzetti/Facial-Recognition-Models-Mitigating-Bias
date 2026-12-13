# run_B_then_C.ps1
# Aguarda o Config B terminar, depois executa Config C completo.
# Detecta fim do B pelo marcador "CONCLUIDO B6_focal_seed2" no log.
# Roda em background: powershell -File run_B_then_C.ps1

$ErrorActionPreference = "Continue"
$REPO    = $PSScriptRoot
$B_LOG   = Join-Path $REPO "outputs\etapa2\config_B_run.log"
$MARKER  = "CONCLUIDO B6_focal_seed2"
$POLL_S  = 60   # verifica a cada 60 segundos

function Stamp($msg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "[$ts] $msg"
}

Stamp "=== run_B_then_C iniciado ==="
Stamp "Aguardando fim do Config B (marcador: '$MARKER')..."
Stamp "Log B: $B_LOG"

# ── Espera pelo fim do B ─────────────────────────────────────────
$wait_count = 0
while ($true) {
    if (Test-Path $B_LOG) {
        $content = Get-Content $B_LOG -Raw -ErrorAction SilentlyContinue
        if ($content -and $content.Contains($MARKER)) {
            Stamp "Config B concluido! Iniciando Config C..."
            break
        }
    }
    $wait_count++
    if ($wait_count % 10 -eq 0) {
        Stamp "Ainda aguardando B... ($($wait_count * $POLL_S)s decorridos)"
    }
    Start-Sleep -Seconds $POLL_S
}

# ── Executa Config C ─────────────────────────────────────────────
$C_SCRIPT = Join-Path $REPO "run_config_C_completa.ps1"
if (-not (Test-Path $C_SCRIPT)) {
    Stamp "ERRO: $C_SCRIPT nao encontrado!"
    exit 1
}

Stamp "Iniciando: powershell -File $C_SCRIPT"
& powershell -NonInteractive -File $C_SCRIPT

Stamp "=== run_B_then_C finalizado ==="
