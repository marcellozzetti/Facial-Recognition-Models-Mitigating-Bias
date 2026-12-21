# Build Docker image, push to Artifact Registry, and submit D2/D3/D4 Vertex AI jobs
#
# Prerequisites:
#   - Docker Desktop running
#   - Data uploaded: .\vertex\upload_data_gcs.ps1
#   - GPU quota approved in Vertex AI (request at console.cloud.google.com > IAM > Quotas)
#
# Usage: .\vertex\submit_jobs.ps1

$gcloud  = "C:\Users\KABUM\AppData\Local\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"
$proj    = "project-fc013f27-2e9e-4506-891"
$region  = "us-central1"
$repo    = "fairface-containers"
$image   = "$region-docker.pkg.dev/$proj/$repo/fairface-training:latest"
$root    = $PSScriptRoot | Split-Path -Parent

Write-Host "=== Vertex AI: Build + Push + Submit ===" -ForegroundColor Cyan

# ── 1-3. Build + Push via Google Cloud Build (no local Docker needed) ─────────
Write-Host "`n[1-3/4] Building and pushing image via Cloud Build..." -ForegroundColor Yellow
Write-Host "        (builds remotely, ~15-25 min)" -ForegroundColor Gray
& $gcloud builds submit `
    --config "$root\cloudbuild.yaml" `
    --project $proj `
    --timeout 1800 `
    "$root"
if ($LASTEXITCODE -ne 0) { Write-Error "Cloud Build failed"; exit 1 }

# ── 4. Submit Vertex AI Custom Jobs ──────────────────────────────────────────
Write-Host "`n[4/4] Submitting D2, D3, D4 jobs..." -ForegroundColor Yellow

foreach ($job in @("d2", "d3", "d4")) {
    $yaml = "$root\vertex\jobs\${job}_job.yaml"
    Write-Host "  Submitting $job..." -ForegroundColor White
    & $gcloud ai custom-jobs create `
        --region=$region `
        --project=$proj `
        --config=$yaml `
        --display-name="fairface-$(($job).ToUpper())-seed42" 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Job $job submission failed — check quota at:"
        Write-Warning "  https://console.cloud.google.com/iam-admin/quotas?project=$proj&service=aiplatform.googleapis.com"
    } else {
        Write-Host "  $job submitted OK" -ForegroundColor Green
    }
}

Write-Host "`nMonitor jobs at:" -ForegroundColor Cyan
Write-Host "  https://console.cloud.google.com/vertex-ai/training/custom-jobs?project=$proj"
