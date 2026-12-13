# submit_jobs.ps1
# Registra ambiente e envia jobs D2→D3→D4 para o Azure ML
# Pré-requisito: az login feito, cota de vCPU aprovada, dados no blob (upload_data.ps1)

$ErrorActionPreference = "Continue"
$AZ = "C:\Program Files\Microsoft SDKs\Azure\CLI2\wbin\az.cmd"
$REPO = $PSScriptRoot | Split-Path -Parent
$WS = "FairFace-Training"
$RG = "marcello.ozzetti-rg"

function AzML {
    param([string[]]$Args)
    & $AZ ml @Args --workspace-name $WS --resource-group $RG 2>&1
}

Write-Host "=== 1. Registrando ambiente face-bias-siglip ===" -ForegroundColor Cyan
AzML @("environment", "create", "--file", (Join-Path $REPO "azure\environment.yml"))

Write-Host "`n=== 2. Verificando cluster gpu-cluster-t4 ===" -ForegroundColor Cyan
AzML @("compute", "show", "--name", "gpu-cluster-t4")

Write-Host "`n=== 3. Submetendo D2 ===" -ForegroundColor Cyan
$d2 = AzML @("job", "create", "--file", (Join-Path $REPO "azure\jobs\d2_job.yml"), "--stream")
Write-Host $d2

Write-Host "`n=== 4. Submetendo D3 ===" -ForegroundColor Cyan
$d3 = AzML @("job", "create", "--file", (Join-Path $REPO "azure\jobs\d3_job.yml"), "--stream")
Write-Host $d3

Write-Host "`n=== 5. Submetendo D4 ===" -ForegroundColor Cyan
$d4 = AzML @("job", "create", "--file", (Join-Path $REPO "azure\jobs\d4_job.yml"), "--stream")
Write-Host $d4

Write-Host "`n=== Jobs submetidos ===" -ForegroundColor Magenta
Write-Host "Acompanhe em: https://ml.azure.com"
