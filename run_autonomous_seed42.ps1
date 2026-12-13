# run_autonomous_seed42.ps1
# Script autônomo — roda seed=42 de todos os experimentos sem interação humana.
# Ordem: B8(s42) já rodando → B9(s42) → D1-D4(s42) → C4(s42) → C5(s42) → C6(s42)
#
# COMO USAR:
#   1. Certifique-se que B8 seed=42 já está rodando em outra janela
#   2. Inicie este script: .\run_autonomous_seed42.ps1
#   3. Pode se ausentar — ao terminar, todos os seed=42 estarão completos
#
# Log geral: outputs\etapa2\logs\autonomous_seed42.log

$ErrorActionPreference = "Continue"
$REPO   = $PSScriptRoot
$MTCNN  = Join-Path $REPO "outputs\etapa2\mtcnn_bboxes.parquet"
$GENLOG = Join-Path $REPO "outputs\etapa2\logs\autonomous_seed42.log"
New-Item -ItemType Directory -Force -Path (Split-Path $GENLOG) | Out-Null
$START  = Get-Date

function Log {
    param([string]$Msg, [string]$Color = "White")
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $Msg"
    Write-Host $line -ForegroundColor $Color
    Add-Content -Path $GENLOG -Value $line
}

function Run-Experiment {
    param([string]$ID, [string]$OutputDir, [array]$Params)
    $LOGS = Join-Path $OutputDir "logs"
    New-Item -ItemType Directory -Force -Path $LOGS | Out-Null
    $LOG = Join-Path $LOGS "${ID}_seed42.log"

    Log "INICIO $ID" "Cyan"
    python -I @Params 2>&1 | Tee-Object -FilePath $LOG
    if ($LASTEXITCODE -ne 0) {
        Log "ERRO $ID (exit $LASTEXITCODE)" "Red"
    } else {
        $f1line = Get-Content $LOG | Where-Object { $_ -match "best_val_f1_macro" } | Select-Object -Last 1
        Log "CONCLUIDO $ID | $f1line" "Green"
    }
}

function Kill-Python {
    # Mata processos Python em execução
    $py = Get-Process python* -ErrorAction SilentlyContinue
    if ($py) {
        Log "Matando $($py.Count) processo(s) Python para liberar GPU..." "Yellow"
        $py | Stop-Process -Force
    }
    # Mata a janela PowerShell que roda run_ablation_B8_B9.ps1 (senão ela inicia seeds 1+2)
    $psProcs = Get-WmiObject Win32_Process | Where-Object {
        $_.Name -like "powershell*" -and $_.CommandLine -like "*B8_B9*"
    }
    if ($psProcs) {
        Log "Matando janela PowerShell do B8_B9 ($($psProcs.Count) processo(s))..." "Yellow"
        $psProcs | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    }
    Start-Sleep -Seconds 5
    Log "GPU liberada. Iniciando proximo experimento..." "Green"
}

# ══════════════════════════════════════════════════════════════════════
# FASE 0 — Aguardar B8 seed=42 terminar
# ══════════════════════════════════════════════════════════════════════
$B8LOG = Join-Path $REPO "outputs\etapa2\ablation_B8_guidance001\logs\B8_seed42.log"
Log "Aguardando B8 seed=42 concluir (monitorando $B8LOG)..." "Magenta"
while ($true) {
    if (Test-Path $B8LOG) {
        $done = Get-Content $B8LOG | Where-Object { $_ -match "best_val_f1_macro" }
        if ($done) {
            Log "B8 seed=42 CONCLUIDO detectado." "Green"
            break
        }
    }
    Start-Sleep -Seconds 60
}

# Matar Python (B8 seeds 1+2 que podem ter iniciado)
Kill-Python

# ══════════════════════════════════════════════════════════════════════
# FASE 1 — B9 seed=42 (Model Guidance λ=0.1, Config B)
# ══════════════════════════════════════════════════════════════════════
$B9OUT = Join-Path $REPO "outputs\etapa2\ablation_B9_guidance01"
Run-Experiment -ID "B9" -OutputDir $B9OUT -Params @(
    "pipelines/05_train_ablation.py",
    "--config-id",       "B",
    "--seed",            "42",
    "--max-epochs",      "40",
    "--patience",        "8",
    "--batch-size",      "32",
    "--num-workers",     "2",
    "--lr-backbone",     "2e-5",
    "--lr-head",         "1e-4",
    "--weight-decay",    "1e-8",
    "--head-dropout",    "0.2",
    "--label-smoothing", "0.1",
    "--dataset-root",    "data/raw/bucket/fairface-img-margin125",
    "--train-labels",    "data/raw/fairface/train_labels.csv",
    "--val-labels",      "data/raw/fairface/val_labels.csv",
    "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
    "--output",          $B9OUT,
    "--use-quantile-norm",
    "--quantile-bins",   "10",
    "--model-guidance",  "0.1",
    "--mtcnn-bboxes",    $MTCNN
)

# ══════════════════════════════════════════════════════════════════════
# FASE 2 — D1 seed=42 (SigLIP baseline margin025)
# ══════════════════════════════════════════════════════════════════════
$D1OUT = Join-Path $REPO "outputs\etapa2\ablation_D1_siglip_base025"
Run-Experiment -ID "D1" -OutputDir $D1OUT -Params @(
    "pipelines/05_train_ablation.py",
    "--config-id",       "D",
    "--seed",            "42",
    "--max-epochs",      "40",
    "--patience",        "8",
    "--batch-size",      "16",
    "--num-workers",     "0",
    "--lr-backbone",     "2e-6",
    "--lr-head",         "5e-5",
    "--weight-decay",    "1e-8",
    "--head-dropout",    "0.2",
    "--label-smoothing", "0.1",
    "--dataset-root",    "data/raw/bucket/fairface-img-margin025",
    "--train-labels",    "data/raw/fairface/train_labels.csv",
    "--val-labels",      "data/raw/fairface/val_labels.csv",
    "--siglip-model-id", "google/siglip-so400m-patch14-224",
    "--siglip-film-block","26",
    "--output",          $D1OUT,
    "--amp",
    "--zero-z"
)

# ══════════════════════════════════════════════════════════════════════
# FASE 3 — D2 seed=42 (SigLIP baseline margin125)
# ══════════════════════════════════════════════════════════════════════
$D2OUT = Join-Path $REPO "outputs\etapa2\ablation_D2_siglip_base125"
Run-Experiment -ID "D2" -OutputDir $D2OUT -Params @(
    "pipelines/05_train_ablation.py",
    "--config-id",       "D",
    "--seed",            "42",
    "--max-epochs",      "40",
    "--patience",        "8",
    "--batch-size",      "16",
    "--num-workers",     "0",
    "--lr-backbone",     "2e-6",
    "--lr-head",         "5e-5",
    "--weight-decay",    "1e-8",
    "--head-dropout",    "0.2",
    "--label-smoothing", "0.1",
    "--dataset-root",    "data/raw/bucket/fairface-img-margin125",
    "--train-labels",    "data/raw/fairface/train_labels.csv",
    "--val-labels",      "data/raw/fairface/val_labels.csv",
    "--siglip-model-id", "google/siglip-so400m-patch14-224",
    "--siglip-film-block","26",
    "--output",          $D2OUT,
    "--amp",
    "--zero-z"
)

# ══════════════════════════════════════════════════════════════════════
# FASE 4 — D3 seed=42 (SigLIP + FiLM margin025)
# ══════════════════════════════════════════════════════════════════════
$D3OUT = Join-Path $REPO "outputs\etapa2\ablation_D3_siglip_film025"
Run-Experiment -ID "D3" -OutputDir $D3OUT -Params @(
    "pipelines/05_train_ablation.py",
    "--config-id",       "D",
    "--seed",            "42",
    "--max-epochs",      "40",
    "--patience",        "8",
    "--batch-size",      "16",
    "--num-workers",     "0",
    "--lr-backbone",     "2e-6",
    "--lr-head",         "5e-5",
    "--weight-decay",    "1e-8",
    "--head-dropout",    "0.2",
    "--label-smoothing", "0.1",
    "--dataset-root",    "data/raw/bucket/fairface-img-margin025",
    "--train-labels",    "data/raw/fairface/train_labels.csv",
    "--val-labels",      "data/raw/fairface/val_labels.csv",
    "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
    "--siglip-model-id", "google/siglip-so400m-patch14-224",
    "--siglip-film-block","26",
    "--output",          $D3OUT,
    "--amp",
    "--use-siglip-film",
    "--use-quantile-norm",
    "--quantile-bins",   "10"
)

# ══════════════════════════════════════════════════════════════════════
# FASE 5 — D4 seed=42 (SigLIP + FiLM margin125)
# ══════════════════════════════════════════════════════════════════════
$D4OUT = Join-Path $REPO "outputs\etapa2\ablation_D4_siglip_film125"
Run-Experiment -ID "D4" -OutputDir $D4OUT -Params @(
    "pipelines/05_train_ablation.py",
    "--config-id",       "D",
    "--seed",            "42",
    "--max-epochs",      "40",
    "--patience",        "8",
    "--batch-size",      "16",
    "--num-workers",     "0",
    "--lr-backbone",     "2e-6",
    "--lr-head",         "5e-5",
    "--weight-decay",    "1e-8",
    "--head-dropout",    "0.2",
    "--label-smoothing", "0.1",
    "--dataset-root",    "data/raw/bucket/fairface-img-margin125",
    "--train-labels",    "data/raw/fairface/train_labels.csv",
    "--val-labels",      "data/raw/fairface/val_labels.csv",
    "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
    "--siglip-model-id", "google/siglip-so400m-patch14-224",
    "--siglip-film-block","26",
    "--output",          $D4OUT,
    "--amp",
    "--use-siglip-film",
    "--use-quantile-norm",
    "--quantile-bins",   "10"
)

# ══════════════════════════════════════════════════════════════════════
# FASE 6 — C4 seed=42 (CLIP ViT-L/14 + FiLM)
# ══════════════════════════════════════════════════════════════════════
$C4OUT = Join-Path $REPO "outputs\etapa2\ablation_C4_vitl14"
Run-Experiment -ID "C4" -OutputDir $C4OUT -Params @(
    "pipelines/05_train_ablation.py",
    "--config-id",       "C",
    "--seed",            "42",
    "--max-epochs",      "15",
    "--patience",        "7",
    "--batch-size",      "32",
    "--num-workers",     "0",
    "--lr-backbone",     "2e-6",
    "--lr-head",         "5e-5",
    "--weight-decay",    "1e-8",
    "--head-dropout",    "0.2",
    "--label-smoothing", "0.1",
    "--clip-film-block", "23",
    "--clip-model-id",   "openai/clip-vit-large-patch14",
    "--dataset-root",    "data/raw/bucket/fairface-img-margin125",
    "--train-labels",    "data/raw/fairface/train_labels.csv",
    "--val-labels",      "data/raw/fairface/val_labels.csv",
    "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
    "--output",          $C4OUT,
    "--use-quantile-norm",
    "--quantile-bins",   "10",
    "--amp"
)

# ══════════════════════════════════════════════════════════════════════
# FASE 7 — C5 seed=42 (CLIP ViT-B/16 + FiLM + Model Guidance λ=0.01)
# ══════════════════════════════════════════════════════════════════════
$C5OUT = Join-Path $REPO "outputs\etapa2\ablation_C5_guidance001"
Run-Experiment -ID "C5" -OutputDir $C5OUT -Params @(
    "pipelines/05_train_ablation.py",
    "--config-id",       "C",
    "--seed",            "42",
    "--max-epochs",      "40",
    "--patience",        "8",
    "--batch-size",      "16",
    "--num-workers",     "2",
    "--lr-backbone",     "2e-6",
    "--lr-head",         "5e-5",
    "--weight-decay",    "1e-8",
    "--head-dropout",    "0.2",
    "--label-smoothing", "0.1",
    "--clip-model-id",   "openai/clip-vit-base-patch16",
    "--clip-film-block", "11",
    "--dataset-root",    "data/raw/bucket/fairface-img-margin125",
    "--train-labels",    "data/raw/fairface/train_labels.csv",
    "--val-labels",      "data/raw/fairface/val_labels.csv",
    "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
    "--output",          $C5OUT,
    "--use-quantile-norm",
    "--quantile-bins",   "10",
    "--amp",
    "--model-guidance",  "0.01",
    "--mtcnn-bboxes",    $MTCNN
)

# ══════════════════════════════════════════════════════════════════════
# FASE 8 — C6 seed=42 (CLIP ViT-B/16 + FiLM + Model Guidance λ=0.1)
# ══════════════════════════════════════════════════════════════════════
$C6OUT = Join-Path $REPO "outputs\etapa2\ablation_C6_guidance01"
Run-Experiment -ID "C6" -OutputDir $C6OUT -Params @(
    "pipelines/05_train_ablation.py",
    "--config-id",       "C",
    "--seed",            "42",
    "--max-epochs",      "40",
    "--patience",        "8",
    "--batch-size",      "16",
    "--num-workers",     "2",
    "--lr-backbone",     "2e-6",
    "--lr-head",         "5e-5",
    "--weight-decay",    "1e-8",
    "--head-dropout",    "0.2",
    "--label-smoothing", "0.1",
    "--clip-model-id",   "openai/clip-vit-base-patch16",
    "--clip-film-block", "11",
    "--dataset-root",    "data/raw/bucket/fairface-img-margin125",
    "--train-labels",    "data/raw/fairface/train_labels.csv",
    "--val-labels",      "data/raw/fairface/val_labels.csv",
    "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
    "--output",          $C6OUT,
    "--use-quantile-norm",
    "--quantile-bins",   "10",
    "--amp",
    "--model-guidance",  "0.1",
    "--mtcnn-bboxes",    $MTCNN
)

# ══════════════════════════════════════════════════════════════════════
# RESUMO FINAL
# ══════════════════════════════════════════════════════════════════════
$END  = Get-Date
$MINS = [math]::Round(($END - $START).TotalMinutes, 1)
Log "" "White"
Log "════════════════════════════════════════════════════════" "Cyan"
Log "FILA SEED=42 COMPLETA em $MINS minutos." "Cyan"
Log "Experimentos: B9 / D1 / D2 / D3 / D4 / C4 / C5 / C6" "Cyan"
Log "Log geral: $GENLOG" "Cyan"
Log "════════════════════════════════════════════════════════" "Cyan"
