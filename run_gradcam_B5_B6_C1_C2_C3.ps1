# run_gradcam_B5_B6_C1_C2_C3.ps1
# Executa GradCAM audit para B5, B6, C1, C2, C3 (seed=42)
# Usa --n-samples 10 (default) por classe x outcome

$ErrorActionPreference = "Continue"
$REPO = $PSScriptRoot
$LOG  = "outputs\gradcam_B5_B6_C_run.log"

function Stamp($msg) { $ts = Get-Date -Format "HH:mm:ss"; Write-Host "[$ts] $msg"; Add-Content $LOG "[$ts] $msg" }

New-Item -Force -ItemType File $LOG | Out-Null
Stamp "=== GradCAM B5, B6, C1, C2, C3 iniciado ==="

$RUNS = @(
    @{ label="B5"; ckpt="outputs\etapa2\ablation_B5_lab_spatial\B_seed42.pt";     cfg="B"; cond_dim=3;  z_mode="lab_spatial" },
    @{ label="B6"; ckpt="outputs\etapa2\ablation_B6_focal_loss\B_focal_q10_seed42.pt"; cfg="B"; cond_dim=10; z_mode="raw" },
    @{ label="C1"; ckpt="outputs\etapa2\ablation_C1_baseline\C_q10_seed42.pt";    cfg="C"; cond_dim=10; z_mode="raw" },
    @{ label="C2"; ckpt="outputs\etapa2\ablation_C2_early_film\C_q10_seed42.pt";  cfg="C"; cond_dim=10; z_mode="raw"; clip_film_block=5 },
    @{ label="C3"; ckpt="outputs\etapa2\ablation_C3_text_cond\C_q10_seed42.pt";   cfg="C"; cond_dim=512; z_mode="raw"; use_text_cond=$true }
)

$MST = "outputs\etapa1\fairface_val_mst.parquet"

foreach ($r in $RUNS) {
    Stamp "INICIANDO $($r.label)"

    $outDir = "outputs\gradcam\$($r.label)_seed42"

    $params = @(
        "pipelines/06_gradcam_audit.py",
        "--checkpoint",     $r.ckpt,
        "--config-id",      $r.cfg,
        "--dataset-root",   "data/raw/bucket/fairface-img-margin125",
        "--val-labels",     "data/raw/fairface/val_labels.csv",
        "--output-dir",     $outDir,
        "--z-mode",         $r.z_mode,
        "--n-samples",      "10",
        "--seed",           "42",
        "--cond-dim",       "$($r.cond_dim)"
    )
    if (Test-Path $MST) {
        $params += "--mst-predictions"; $params += $MST
    }
    if ($r.clip_film_block) {
        $params += "--clip-film-block"; $params += "$($r.clip_film_block)"
    }
    if ($r.use_text_cond) {
        $params += "--use-text-conditioning"
    }

    python -I @params 2>&1 | Tee-Object -Append $LOG

    if ($LASTEXITCODE -ne 0) {
        Stamp "[$($r.label)] ERRO exit=$LASTEXITCODE"
    } else {
        Stamp "[$($r.label)] CONCLUIDO -> $outDir"
    }
}

Stamp "=== Todos os GradCAM concluidos ==="
Add-Content $LOG "CONCLUIDO_TUDO"
