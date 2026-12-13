# run_pilots_C1_C2_C3.ps1
# Roda C1, C2, C3 sequencialmente - todos com fairface-img-margin125, seed=42, 15 epocas
# C1: CLIP baseline (FiLM bloco 11)
# C2: CLIP FiLM bloco 6 (intervencao precoce)
# C3: CLIP + text conditioning (512-dim MST embeddings)

$ErrorActionPreference = "Continue"
$REPO = $PSScriptRoot

$scripts = @(
    "run_ablation_C1_baseline.ps1",
    "run_ablation_C2_early_film.ps1",
    "run_ablation_C3_text_cond.ps1"
)

$total = $scripts.Count
$i = 0

foreach ($script in $scripts) {
    $i++
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host ""
    Write-Host "[$ts] === RODANDO $i/$total : $script ===" -ForegroundColor Yellow

    & (Join-Path $REPO $script)

    if ($LASTEXITCODE -ne 0) {
        Write-Host "FALHA em $script (exit $LASTEXITCODE) - abortando sequencia" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

$ts2 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host ""
Write-Host "[$ts2] TODOS CONCLUIDOS: C1 C2 C3 (margin125 seed42)" -ForegroundColor Green
