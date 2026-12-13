# run_detached_seed42.ps1
# Roda cada experimento como processo Python DESACOPLADO do PowerShell.
# O Python continua rodando mesmo que esta janela ou o Claude Code sejam fechados.
# Logs em: outputs\etapa2\<config>\logs\<ID>_seed42.log
#
# COMO USAR:
#   .\run_detached_seed42.ps1
#   Pode fechar esta janela depois — Python continua rodando.
#   Para checar progresso: Get-Content outputs\etapa2\logs\detached_queue.log -Wait -Tail 5

$ErrorActionPreference = "Continue"
$REPO   = $PSScriptRoot
$MTCNN  = Join-Path $REPO "outputs\etapa2\mtcnn_bboxes.parquet"
$QLOG   = Join-Path $REPO "outputs\etapa2\logs\detached_queue.log"
New-Item -ItemType Directory -Force -Path (Split-Path $QLOG) | Out-Null

function Log {
    param([string]$Msg, [string]$Color = "White")
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $Msg"
    Write-Host $line -ForegroundColor $Color
    Add-Content -Path $QLOG -Value $line
}

function Run-Detached {
    param([string]$ID, [string]$LogFile, [array]$PyArgs)

    New-Item -ItemType Directory -Force -Path (Split-Path $LogFile) | Out-Null

    # Verifica se já foi concluído (evita re-rodar se reiniciar o script)
    if (Test-Path $LogFile) {
        $done = Get-Content $LogFile | Where-Object { $_ -match "best_val_f1_macro" }
        if ($done) {
            Log "SKIP $ID — já concluído." "Yellow"
            return
        }
    }

    Log "INICIO $ID" "Cyan"

    # Inicia Python como processo independente (sobrevive ao fechar esta janela)
    $proc = Start-Process -FilePath "python" `
        -ArgumentList ($PyArgs -join " ") `
        -WorkingDirectory $REPO `
        -RedirectStandardOutput $LogFile `
        -RedirectStandardError "$LogFile.err" `
        -NoNewWindow `
        -PassThru

    Log "$ID PID=$($proc.Id) | Log: $LogFile" "Cyan"

    # Aguarda conclusão deste experimento antes de iniciar o próximo
    $proc.WaitForExit()

    if ($proc.ExitCode -ne 0) {
        Log "ERRO $ID (exit $($proc.ExitCode)) — continuando fila..." "Red"
    } else {
        $f1 = Get-Content $LogFile | Where-Object { $_ -match "best_val_f1_macro" } | Select-Object -Last 1
        Log "CONCLUIDO $ID | $f1" "Green"
    }
}

$BASE_ARGS = @(
    "-I", "pipelines/05_train_ablation.py",
    "--max-epochs", "40", "--patience", "8",
    "--num-workers", "2", "--weight-decay", "1e-8",
    "--head-dropout", "0.2", "--label-smoothing", "0.1",
    "--train-labels", "data/raw/fairface/train_labels.csv",
    "--val-labels",   "data/raw/fairface/val_labels.csv",
    "--seed", "42"
)

$BASE_B = $BASE_ARGS + @(
    "--config-id", "B", "--batch-size", "32",
    "--lr-backbone", "2e-5", "--lr-head", "1e-4",
    "--dataset-root", "data/raw/bucket/fairface-img-margin125",
    "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
    "--use-quantile-norm", "--quantile-bins", "10"
)

$BASE_D = $BASE_ARGS + @(
    "--config-id", "D", "--batch-size", "16",
    "--lr-backbone", "2e-6", "--lr-head", "5e-5",
    "--num-workers", "0",
    "--train-labels", "data/raw/fairface/train_labels.csv",
    "--val-labels",   "data/raw/fairface/val_labels.csv",
    "--siglip-model-id", "google/siglip-so400m-patch14-224",
    "--siglip-film-block", "26", "--amp"
)

$BASE_C = $BASE_ARGS + @(
    "--config-id", "C", "--batch-size", "16",
    "--lr-backbone", "2e-6", "--lr-head", "5e-5",
    "--num-workers", "0",
    "--dataset-root", "data/raw/bucket/fairface-img-margin125",
    "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
    "--clip-model-id", "openai/clip-vit-base-patch16",
    "--clip-film-block", "11",
    "--use-quantile-norm", "--quantile-bins", "10", "--amp"
)

Log "=== FILA SEED=42: B8 → B9 → D1 → D2 → D3 → D4 → C4 → C5 → C6 ===" "Magenta"

# B8
$B8OUT = Join-Path $REPO "outputs\etapa2\ablation_B8_guidance001"
Run-Detached "B8" "$B8OUT\logs\B8_seed42.log" ($BASE_B + @(
    "--output", $B8OUT, "--model-guidance", "0.01", "--mtcnn-bboxes", $MTCNN
))

# B9
$B9OUT = Join-Path $REPO "outputs\etapa2\ablation_B9_guidance01"
Run-Detached "B9" "$B9OUT\logs\B9_seed42.log" ($BASE_B + @(
    "--output", $B9OUT, "--model-guidance", "0.1", "--mtcnn-bboxes", $MTCNN
))

# D1
$D1OUT = Join-Path $REPO "outputs\etapa2\ablation_D1_siglip_base025"
Run-Detached "D1" "$D1OUT\logs\D1_seed42.log" ($BASE_D + @(
    "--dataset-root", "data/raw/bucket/fairface-img-margin025",
    "--output", $D1OUT, "--zero-z"
))

# D2
$D2OUT = Join-Path $REPO "outputs\etapa2\ablation_D2_siglip_base125"
Run-Detached "D2" "$D2OUT\logs\D2_seed42.log" ($BASE_D + @(
    "--dataset-root", "data/raw/bucket/fairface-img-margin125",
    "--output", $D2OUT, "--zero-z"
))

# D3
$D3OUT = Join-Path $REPO "outputs\etapa2\ablation_D3_siglip_film025"
Run-Detached "D3" "$D3OUT\logs\D3_seed42.log" ($BASE_D + @(
    "--dataset-root", "data/raw/bucket/fairface-img-margin025",
    "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
    "--output", $D3OUT, "--use-siglip-film", "--use-quantile-norm", "--quantile-bins", "10"
))

# D4
$D4OUT = Join-Path $REPO "outputs\etapa2\ablation_D4_siglip_film125"
Run-Detached "D4" "$D4OUT\logs\D4_seed42.log" ($BASE_D + @(
    "--dataset-root", "data/raw/bucket/fairface-img-margin125",
    "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
    "--output", $D4OUT, "--use-siglip-film", "--use-quantile-norm", "--quantile-bins", "10"
))

# C4 (ViT-L/14, batch=32, 15 épocas)
$C4OUT = Join-Path $REPO "outputs\etapa2\ablation_C4_vitl14"
Run-Detached "C4" "$C4OUT\logs\C4_seed42.log" (@(
    "-I", "pipelines/05_train_ablation.py",
    "--config-id", "C", "--seed", "42",
    "--max-epochs", "15", "--patience", "7",
    "--batch-size", "32", "--num-workers", "0",
    "--lr-backbone", "2e-6", "--lr-head", "5e-5",
    "--weight-decay", "1e-8", "--head-dropout", "0.2", "--label-smoothing", "0.1",
    "--clip-film-block", "23", "--clip-model-id", "openai/clip-vit-large-patch14",
    "--dataset-root", "data/raw/bucket/fairface-img-margin125",
    "--train-labels", "data/raw/fairface/train_labels.csv",
    "--val-labels",   "data/raw/fairface/val_labels.csv",
    "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
    "--output", $C4OUT, "--use-quantile-norm", "--quantile-bins", "10", "--amp"
))

# C5
$C5OUT = Join-Path $REPO "outputs\etapa2\ablation_C5_guidance001"
Run-Detached "C5" "$C5OUT\logs\C5_seed42.log" ($BASE_C + @(
    "--output", $C5OUT, "--model-guidance", "0.01", "--mtcnn-bboxes", $MTCNN
))

# C6
$C6OUT = Join-Path $REPO "outputs\etapa2\ablation_C6_guidance01"
Run-Detached "C6" "$C6OUT\logs\C6_seed42.log" ($BASE_C + @(
    "--output", $C6OUT, "--model-guidance", "0.1", "--mtcnn-bboxes", $MTCNN
))

Log "=== FILA COMPLETA ===" "Magenta"
