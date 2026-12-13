# run_gradcam_audit.ps1
# Roda 06_gradcam_audit.py para um checkpoint especifico.
# Exemplo:
#   .\run_gradcam_audit.ps1 -Checkpoint outputs\etapa2\ablation_B5_lab_spatial\B5_lab_seed42.pt
#   .\run_gradcam_audit.ps1 -Checkpoint outputs\etapa2\ablation_B2_zmst_q10\B2_q10_seed42.pt -NSamples 15

param(
    [Parameter(Mandatory=$true)]
    [string]$Checkpoint,

    [string]$DatasetRoot = "data/raw/bucket/fairface-img-margin125",
    [string]$ValLabels   = "data/raw/fairface/val_labels.csv",
    [string]$MstPredictions = "outputs/etapa1/fairface_val_mst.parquet",
    [string]$OutputDir   = "",       # auto: outputs/gradcam/<run_tag>
    [string]$ZMode       = "raw",    # raw | lab_spatial | zeros
    [int]   $NSamples    = 10,
    [int]   $Seed        = 42,
    [int]   $FilmStageIndex = 7,
    [int]   $CondDim     = 10,
    [switch]$NoHeadLn,
    [switch]$UseMultiscale
)

$ErrorActionPreference = "Stop"
$REPO = $PSScriptRoot

# Auto-deriva output dir do nome do checkpoint
if (-not $OutputDir) {
    $ckptStem = [System.IO.Path]::GetFileNameWithoutExtension($Checkpoint)
    $OutputDir = "outputs/gradcam/$ckptStem"
}

$params = @(
    "pipelines/06_gradcam_audit.py",
    "--checkpoint",    $Checkpoint,
    "--dataset-root",  $DatasetRoot,
    "--val-labels",    $ValLabels,
    "--output-dir",    $OutputDir,
    "--z-mode",        $ZMode,
    "--n-samples",     "$NSamples",
    "--seed",          "$Seed",
    "--film-stage-index", "$FilmStageIndex",
    "--cond-dim",      "$CondDim"
)

if (Test-Path $MstPredictions) {
    $params += "--mst-predictions"
    $params += $MstPredictions
}
if ($NoHeadLn)      { $params += "--no-head-ln" }
if ($UseMultiscale) { $params += "--use-multiscale" }

Write-Host "=== GradCAM Audit ===" -ForegroundColor Cyan
Write-Host "Checkpoint : $Checkpoint"  -ForegroundColor Cyan
Write-Host "Output     : $OutputDir"   -ForegroundColor Cyan
Write-Host "z_mode     : $ZMode"       -ForegroundColor Cyan
Write-Host ""

& python -I @params

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERRO GradCAM audit (exit $LASTEXITCODE)" -ForegroundColor Red
    exit $LASTEXITCODE
}
Write-Host "=== GradCAM concluido: $OutputDir ===" -ForegroundColor Green
