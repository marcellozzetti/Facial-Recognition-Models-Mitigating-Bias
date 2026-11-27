# Config B4 (Multi-scale FiLM) PROBE — 10 épocas, seed 42
# FiLM nos estágios 2, 3 e 4 do ConvNeXt-T (192/384/768ch) + ProtoWhitening k=7
# Referência: Perez et al. AAAI 2018 (multi-estágio canônico) +
#             Strub et al. ECCV 2018 (multi-hop FiLM)
# patience=999 garante que todas as 10 épocas sejam executadas.

$out = "outputs\etapa2\ablation_B4_multiscale_probe"
$log = "$out\B4_ms_proto_seed42_probe.log"

New-Item -ItemType Directory -Force -Path $out | Out-Null

Write-Host "=== Config B4 (Multi-scale FiLM + ProtoWhitening) PROBE (10 epocas, seed 42) ===" -ForegroundColor Cyan
Write-Host "Saida: $((Resolve-Path '.').Path)\$out" -ForegroundColor Gray
Write-Host "INICIANDO B4_ms_proto_seed42_probe | $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"

$params = @(
    "pipelines/05_train_ablation.py",
    "--config-id",        "B",
    "--use-multiscale-film",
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

python -I @params 2>&1 | Tee-Object -FilePath $log

if ($LASTEXITCODE -eq 0) {
    Write-Host "CONCLUIDO | $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Green
} else {
    Write-Host "ERRO: exit code $LASTEXITCODE" -ForegroundColor Red
    exit $LASTEXITCODE
}
