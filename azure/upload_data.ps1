# upload_data.ps1
# Faz o upload dos dados para o blobstore do Azure ML
# Uso:
#   .\azure\upload_data.ps1
# Requer az CLI autenticado (az login) e chave do storage em $env:AZURE_STORAGE_KEY
# ou deixar sem $env:AZURE_STORAGE_KEY para usar az login via RBAC.

$ErrorActionPreference = "Stop"
$REPO = $PSScriptRoot | Split-Path -Parent
$AZ = "C:\Program Files\Microsoft SDKs\Azure\CLI2\wbin\az.cmd"
$ACCT = "fairfacetraini7836967972"
$CONTAINER = "azureml-blobstore-e2175d12-893c-4434-898c-5185c3cd5823"

# --- Verifica chave ---
if (-not $env:AZURE_STORAGE_KEY) {
    Write-Host "AZURE_STORAGE_KEY nao definida — obtendo via az CLI..."
    $env:AZURE_STORAGE_KEY = & $AZ storage account keys list `
        --account-name $ACCT `
        --resource-group marcello.ozzetti-rg `
        --query "[0].value" -o tsv
}

$common = @("--account-name", $ACCT, "--account-key", $env:AZURE_STORAGE_KEY, "--destination", $CONTAINER)

function Upload {
    param([string]$Source, [string]$Prefix, [string]$Label)
    Write-Host "`n=== $Label ===" -ForegroundColor Cyan
    & $AZ storage blob upload-batch `
        --source $Source `
        --destination-path $Prefix `
        @common `
        --overwrite false `
        --max-connections 8 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Host "ERRO no upload de $Label" -ForegroundColor Red }
    else { Write-Host "OK: $Label" -ForegroundColor Green }
}

# 1. Imagens FairFace margin025
Upload `
    (Join-Path $REPO "data\raw\bucket\fairface-img-margin025") `
    "datasets/fairface_margin025" `
    "FairFace margin025 (97k imagens)"

# 2. Imagens FairFace margin125
Upload `
    (Join-Path $REPO "data\raw\bucket\fairface-img-margin125") `
    "datasets/fairface_margin125" `
    "FairFace margin125 (97k imagens)"

# 3. Labels CSV
$labelsDir = Join-Path $REPO "data\raw\fairface"
& $AZ storage blob upload-batch `
    --source $labelsDir `
    --destination-path "datasets/fairface_labels" `
    --pattern "*.csv" `
    @common --overwrite false 2>&1
Write-Host "OK: labels CSV" -ForegroundColor Green

# 4. MST checkpoint
$mstPt = Join-Path $REPO "outputs\etapa1\mst_vit_b16_seed42.pt"
& $AZ storage blob upload `
    --file $mstPt `
    --name "models/mst/mst_vit_b16_seed42.pt" `
    @common --overwrite false 2>&1
Write-Host "OK: MST checkpoint" -ForegroundColor Green

# 5. Arquivos precomputed (parquet)
$precomp = Join-Path $REPO "outputs\etapa1"
& $AZ storage blob upload-batch `
    --source $precomp `
    --destination-path "precomputed" `
    --pattern "*.parquet" `
    @common --overwrite false 2>&1
$precomp2 = Join-Path $REPO "outputs\etapa2"
& $AZ storage blob upload-batch `
    --source $precomp2 `
    --destination-path "precomputed" `
    --pattern "mtcnn_bboxes.parquet" `
    @common --overwrite false 2>&1
Write-Host "OK: precomputed parquets" -ForegroundColor Green

Write-Host "`n=== Upload concluido ===" -ForegroundColor Magenta
Write-Host "Estrutura no blob:"
Write-Host "  datasets/fairface_margin025/   <- imagens margin025"
Write-Host "  datasets/fairface_margin125/   <- imagens margin125"
Write-Host "  datasets/fairface_labels/      <- train_labels.csv, val_labels.csv"
Write-Host "  models/mst/                    <- mst_vit_b16_seed42.pt"
Write-Host "  precomputed/                   <- fairface_train_mst.parquet, mtcnn_bboxes.parquet"
