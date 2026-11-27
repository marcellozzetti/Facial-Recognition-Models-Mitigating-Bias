# Config C (ProtoFiLM) — sonda 10 épocas, seed 42
# PrototypeWhitening aprendível: k=7 protótipos inicializados de k-means,
# atualizados por retropropagação (sem labels raciais).
# patience=999 garante que todas as 10 épocas sejam executadas.

$out = "outputs\etapa2\ablation_C_proto_probe"
$log = "$out\cfgB_proto_seed42_probe.log"

New-Item -ItemType Directory -Force -Path $out | Out-Null

Write-Host "=== Config C (ProtoFiLM) PROBE (10 epocas, seed 42) ===" -ForegroundColor Cyan
Write-Host "Saida: $((Resolve-Path '.').Path)\$out" -ForegroundColor Gray
Write-Host "INICIANDO cfgB_proto_seed42_probe | $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"

$params = @(
    "pipelines/05_train_ablation.py",
    "--config-id",        "B",
    "--use-proto-norm",
    "--proto-k",          "7",
    "--proto-tau",        "0.1",
    "--seed",             "42",
    "--max-epochs",       "10",
    "--patience",         "999",
    "--dataset-root",     "data/raw/bucket/fairface-img-margin025",
    "--train-labels",     "data/raw/fairface/train_labels.csv",
    "--val-labels",       "data/raw/fairface/val_labels.csv",
    "--mst-predictions",  "outputs/etapa1/fairface_train_mst.parquet",
    "--output",           $out,
    "--device",           "cuda"
)

# Redirecionar stderr → stdout antes de Tee para evitar NativeCommandError do PowerShell
# (Python escreve logs em stderr; $ErrorActionPreference = Stop mataria o pipeline)
python -I @params 2>&1 | Tee-Object -FilePath $log

if ($LASTEXITCODE -eq 0) {
    Write-Host "CONCLUIDO | $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Green
} else {
    Write-Host "ERRO: exit code $LASTEXITCODE" -ForegroundColor Red
    exit $LASTEXITCODE
}
