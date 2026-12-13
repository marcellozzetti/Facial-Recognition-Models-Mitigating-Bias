# run_D_seed42.ps1
# Config D seed=42: D1 -> D2 -> D3 -> D4 (SigLIP-SO400M +- FiLM)
# Processo Python desacoplado - sobrevive ao fechar janela/Claude.
# Log: outputs\etapa2\logs\D_seed42_queue.log

$ErrorActionPreference = "Continue"
$REPO = $PSScriptRoot
$PYTHON = Join-Path $REPO ".venv\Scripts\python.exe"
$QLOG = Join-Path $REPO "outputs\etapa2\logs\D_seed42_queue.log"
New-Item -ItemType Directory -Force -Path (Split-Path $QLOG) | Out-Null

function Log {
    param([string]$Msg, [string]$Color = "White")
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $Msg"
    Write-Host $line -ForegroundColor $Color
    Add-Content -Path $QLOG -Value $line
}

function Run-D {
    param([string]$ID, [string]$OutputDir, [array]$Extra)
    $LogFile = Join-Path $OutputDir "logs\${ID}_seed42.log"
    $ErrFile = "$LogFile.err"
    New-Item -ItemType Directory -Force -Path (Split-Path $LogFile) | Out-Null

    # Pipeline usa logger.info() -> stderr (.err); checar .err para skip
    if (Test-Path $ErrFile) {
        $done = Get-Content $ErrFile | Where-Object { $_ -match "best_val_f1_macro" }
        if ($done) {
            $f1line = ($done | Select-Object -Last 1)
            Log "SKIP $ID - ja concluido: $f1line" "Yellow"
            return
        }
    }

    Log "INICIO $ID" "Cyan"

    $BaseArgs = @(
        "pipelines/05_train_ablation.py",
        "--config-id", "D", "--seed", "42",
        "--max-epochs", "40", "--patience", "8",
        "--batch-size", "16", "--num-workers", "0",
        "--lr-backbone", "2e-6", "--lr-head", "5e-5",
        "--weight-decay", "1e-8", "--head-dropout", "0.2", "--label-smoothing", "0.1",
        "--train-labels", "data/raw/fairface/train_labels.csv",
        "--val-labels",   "data/raw/fairface/val_labels.csv",
        "--siglip-model-id", "google/siglip-so400m-patch14-224",
        "--siglip-film-block", "26",
        "--output", $OutputDir,
        "--amp"
    ) + $Extra

    $proc = Start-Process -FilePath $PYTHON `
        -ArgumentList $BaseArgs `
        -WorkingDirectory $REPO `
        -RedirectStandardOutput $LogFile `
        -RedirectStandardError "$LogFile.err" `
        -NoNewWindow -PassThru

    Log "$ID PID=$($proc.Id) iniciado" "Cyan"
    $proc.WaitForExit()

    if ($proc.ExitCode -ne 0) {
        Log "ERRO $ID (exit $($proc.ExitCode))" "Red"
        if (Test-Path $ErrFile) {
            $errLines = Get-Content $ErrFile | Select-Object -Last 5
            foreach ($el in $errLines) { Log "  STDERR: $el" "Red" }
        }
    } else {
        # Pipeline usa logger.info() -> stderr (.err)
        $f1line = Get-Content $ErrFile | Where-Object { $_ -match "best_val_f1_macro" } | Select-Object -Last 1
        Log "CONCLUIDO $ID - $f1line" "Green"
    }
}

Log "=== CONFIG D seed=42: D1 -> D2 -> D3 -> D4 ===" "Magenta"

Run-D "D1" (Join-Path $REPO "outputs\etapa2\ablation_D1_siglip_base025") @(
    "--dataset-root", "data/raw/bucket/fairface-img-margin025", "--zero-z"
)
Run-D "D2" (Join-Path $REPO "outputs\etapa2\ablation_D2_siglip_base125") @(
    "--dataset-root", "data/raw/bucket/fairface-img-margin125", "--zero-z"
)
Run-D "D3" (Join-Path $REPO "outputs\etapa2\ablation_D3_siglip_film025") @(
    "--dataset-root", "data/raw/bucket/fairface-img-margin025",
    "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
    "--use-siglip-film", "--use-quantile-norm", "--quantile-bins", "10"
)
Run-D "D4" (Join-Path $REPO "outputs\etapa2\ablation_D4_siglip_film125") @(
    "--dataset-root", "data/raw/bucket/fairface-img-margin125",
    "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
    "--use-siglip-film", "--use-quantile-norm", "--quantile-bins", "10"
)

Log "=== D seed=42 COMPLETO ===" "Magenta"
