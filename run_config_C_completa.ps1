# run_config_C_completa.ps1
# Roda C1 -> C3 sequencialmente, 3 seeds cada.
# C1: CLIP + FiLM bloco 11 (baseline)
# C2: CLIP + FiLM bloco 6  (intervencao precoce)
# C3: CLIP + text conditioning (512-dim)
# Seeds: 42, 1, 2  |  max-epochs=15  patience=7  margin125

$ErrorActionPreference = "Continue"
$REPO = $PSScriptRoot
$LOG_DIR = Join-Path $REPO "outputs\etapa2"
New-Item -ItemType Directory -Force -Path $LOG_DIR | Out-Null

$MAIN_LOG = Join-Path $LOG_DIR "config_C_run.log"

function Log($msg) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $line = "[$ts] $msg"
    Write-Host $line
    Add-Content -Path $MAIN_LOG -Value $line
}

# ── Parametros comuns ────────────────────────────────────────────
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

# ── Definicao dos jobs ───────────────────────────────────────────
$JOBS = @(
    @{
        Label   = "C1 CLIP+FiLM bloco11 (baseline)"
        Tag     = "B1_zero"           # prefixo de arquivo
        OutDir  = "ablation_C1_baseline"
        Extra   = @()
    },
    @{
        Label   = "C2 CLIP+FiLM bloco6 (intervencao precoce)"
        Tag     = "C2_early"
        OutDir  = "ablation_C2_early_film"
        Extra   = @("--clip-film-block", "5")
    },
    @{
        Label   = "C3 CLIP+text conditioning 512d"
        Tag     = "C3_text"
        OutDir  = "ablation_C3_text_cond"
        Extra   = @("--use-text-conditioning")
    }
)

$SEEDS = @(42, 1, 2)

# ── Execucao ─────────────────────────────────────────────────────
$total_jobs = $JOBS.Count * $SEEDS.Count
$done = 0

Log "=== Config C completa: $total_jobs runs ($($JOBS.Count) configs x $($SEEDS.Count) seeds) ==="

foreach ($job in $JOBS) {
    Log "--- $($job.Label) ---"
    $OUT = Join-Path $REPO "outputs\etapa2\$($job.OutDir)"
    $LOGS_DIR = Join-Path $OUT "logs"
    New-Item -ItemType Directory -Force -Path $LOGS_DIR | Out-Null

    foreach ($seed in $SEEDS) {
        $jobTag = "$($job.OutDir)_seed$seed"
        $runTag = "$($job.Tag)_seed$seed"
        $runLog = Join-Path $LOGS_DIR "${runTag}.log"

        # Skip guard: se checkpoint ja existe
        $ckpt = Get-ChildItem -Path $OUT -Filter "*seed${seed}*.pt" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($ckpt) {
            Log "SKIP $jobTag -- checkpoint ja existe: $($ckpt.Name)"
            $done++
            continue
        }

        Log "INICIANDO $jobTag ($($done)/$($total_jobs) concluidos)"

        $params = @("pipelines/05_train_ablation.py") + $COMMON + @(
            "--seed",   "$seed",
            "--output", $OUT
        ) + $job.Extra

        python -I @params 2>&1 | Tee-Object -FilePath $runLog

        if ($LASTEXITCODE -ne 0) {
            Log "ERRO $jobTag (exit $LASTEXITCODE) -- continuando com proximo seed"
        } else {
            $done++
            Log "CONCLUIDO $jobTag ($done/$total_jobs)"
        }
    }
}

Log "=== Config C FINALIZADA: $done/$total_jobs runs bem-sucedidos ==="
