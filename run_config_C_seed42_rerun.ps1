# run_config_C_seed42_rerun.ps1
# Rerun C1/C2/C3 seed=42 com parametros definitivos (15ep, patience=7, margin125).
# Move os checkpoints do pilot (50ep) para pilots_backup/ antes de rodar.

$ErrorActionPreference = "Continue"
$REPO = $PSScriptRoot
$LOG_DIR = Join-Path $REPO "outputs\etapa2"
$MAIN_LOG = Join-Path $LOG_DIR "config_C_seed42_rerun.log"

function Log($msg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] $msg"
    Write-Host $line
    Add-Content -Path $MAIN_LOG -Value $line
}

# Parametros comuns (identicos ao run_config_C_completa.ps1)
$COMMON = @(
    "--config-id",       "C",
    "--max-epochs",      "15",
    "--patience",        "7",
    "--batch-size",      "64",
    "--num-workers",     "4",
    "--lr-backbone",     "5e-6",
    "--lr-head",         "5e-5",
    "--weight-decay",    "1e-8",
    "--head-dropout",    "0.2",
    "--label-smoothing", "0.1",
    "--dataset-root",    "data/raw/bucket/fairface-img-margin125",
    "--train-labels",    "data/raw/fairface/train_labels.csv",
    "--val-labels",      "data/raw/fairface/val_labels.csv",
    "--mst-predictions", "outputs/etapa1/fairface_train_mst.parquet",
    "--use-quantile-norm",
    "--quantile-bins",   "10"
)

$JOBS = @(
    @{ Label = "C1 CLIP+FiLM bloco11 (baseline)";       Tag = "B1_zero";  OutDir = "ablation_C1_baseline";    Extra = @() },
    @{ Label = "C2 CLIP+FiLM bloco6 (intervencao precoce)"; Tag = "C2_early"; OutDir = "ablation_C2_early_film"; Extra = @("--clip-film-block", "5") },
    @{ Label = "C3 CLIP+text conditioning 512d";         Tag = "C3_text";  OutDir = "ablation_C3_text_cond";   Extra = @("--use-text-conditioning") }
)

Log "=== Config C seed=42 rerun: 3 runs ==="
Log "Motivo: pilots usaram 50 epocas; experimento definitivo usa 15ep/patience=7"

$done = 0
foreach ($job in $JOBS) {
    $OUT      = Join-Path $REPO "outputs\etapa2\$($job.OutDir)"
    $BACKUP   = Join-Path $OUT "pilots_backup"
    $LOGS_DIR = Join-Path $OUT "logs"
    New-Item -ItemType Directory -Force -Path $BACKUP  | Out-Null
    New-Item -ItemType Directory -Force -Path $LOGS_DIR | Out-Null

    # Mover artefatos do pilot para pilots_backup/
    $pilotFiles = Get-ChildItem -Path $OUT -Filter "*seed42*" -File -ErrorAction SilentlyContinue
    foreach ($f in $pilotFiles) {
        $dest = Join-Path $BACKUP $f.Name
        Move-Item -Path $f.FullName -Destination $dest -Force
        Log "BACKUP $($f.Name) -> pilots_backup/"
    }
    $pilotLog = Join-Path $LOGS_DIR "C1_seed42.log"
    # Mover log do pilot (nome pode variar)
    Get-ChildItem -Path $LOGS_DIR -Filter "*seed42*" -File -ErrorAction SilentlyContinue | ForEach-Object {
        $dest = Join-Path $BACKUP $_.Name
        Move-Item -Path $_.FullName -Destination $dest -Force
        Log "BACKUP log $($_.Name) -> pilots_backup/"
    }

    $jobTag = "$($job.OutDir)_seed42"
    $runTag = "$($job.Tag)_seed42"
    $runLog = Join-Path $LOGS_DIR "${runTag}.log"

    Log "INICIANDO $jobTag ($($done)/3 concluidos)"

    $params = @("pipelines/05_train_ablation.py") + $COMMON + @(
        "--seed",   "42",
        "--output", $OUT
    ) + $job.Extra

    python -I @params 2>&1 | Tee-Object -FilePath $runLog

    if ($LASTEXITCODE -ne 0) {
        Log "ERRO $jobTag (exit $LASTEXITCODE) -- continuando com proximo"
    } else {
        $done++
        Log "CONCLUIDO $jobTag ($($done)/3)"
    }
}

Log "=== seed=42 rerun FINALIZADO: $($done)/3 runs bem-sucedidos ==="
