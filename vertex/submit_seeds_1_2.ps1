# Submete seeds 1 e 2 para D1, D2, D3, D4 no Vertex AI
# Inclui rebuild da imagem (fix backbone metadata em 05_train_ablation.py)
#
# Usage: .\vertex\submit_seeds_1_2.ps1

$gcloud = "C:\Users\KABUM\AppData\Local\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"
$proj   = "project-fc013f27-2e9e-4506-891"
$region = "us-central1"
$root   = $PSScriptRoot | Split-Path -Parent

Write-Host "=== Config D seeds 1 e 2: Build + Submit ===" -ForegroundColor Cyan

# ── 1. Rebuild imagem (inclui fix backbone no metadata) ───────────────────────
Write-Host "`n[1/2] Rebuilding Docker image via Cloud Build..." -ForegroundColor Yellow
Write-Host "      (~15-25 min)" -ForegroundColor Gray
& $gcloud builds submit `
    --config "$root\cloudbuild.yaml" `
    --project $proj `
    --timeout 1800 `
    "$root"
if ($LASTEXITCODE -ne 0) { Write-Error "Cloud Build failed"; exit 1 }
Write-Host "Image rebuilt OK" -ForegroundColor Green

# ── 2. Submete os 8 jobs (rodam sequencialmente com quota de 1 T4) ────────────
Write-Host "`n[2/2] Submetendo 8 jobs (D1/D2/D3/D4 x seeds 1,2)..." -ForegroundColor Yellow

$jobs = @(
    @{yaml="d1_s1_job.yaml"; name="D1-siglip-base-margin025-seed1"},
    @{yaml="d1_s2_job.yaml"; name="D1-siglip-base-margin025-seed2"},
    @{yaml="d2_s1_job.yaml"; name="D2-siglip-base-margin125-seed1"},
    @{yaml="d2_s2_job.yaml"; name="D2-siglip-base-margin125-seed2"},
    @{yaml="d3_s1_job.yaml"; name="D3-siglip-film-margin025-seed1"},
    @{yaml="d3_s2_job.yaml"; name="D3-siglip-film-margin025-seed2"},
    @{yaml="d4_s1_job.yaml"; name="D4-siglip-film-margin125-seed1"},
    @{yaml="d4_s2_job.yaml"; name="D4-siglip-film-margin125-seed2"}
)

foreach ($j in $jobs) {
    $yaml = "$root\vertex\jobs\$($j.yaml)"
    Write-Host "  Submetendo $($j.name)..." -ForegroundColor White
    $out = & $gcloud ai custom-jobs create `
        --region=$region `
        --project=$proj `
        --config=$yaml `
        --display-name=$($j.name) 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "FALHOU: $($j.name)"
        $out | Write-Host
    } else {
        $id = ($out | Select-String "customJobs/(\d+)").Matches.Groups[1].Value
        Write-Host "  OK — id=$id" -ForegroundColor Green
    }
}

Write-Host "`nMonitor: .\vertex\monitor_jobs.ps1 -Watch" -ForegroundColor Cyan
