# Config F (Config E + Focal Loss) PROBE — 10 épocas, seed 42
# Base: Config E = ProtoFiLM (ConvNeXt-T + FiLM + PrototypeWhitening k=7).
# Lin et al. ICCV 2017: Focal Loss FL(pt) = -(1-pt)^γ * CE, γ=2.
# Hipótese: down-pesar exemplos fáceis força o modelo a focar nos grupos minoritários,
# atacando o platô F1~0.713 pelo lado da função de perda (ortogonal ao JTT/Config D).
#
# Nomenclatura:
#   Config A = ConvNeXt-T baseline
#   Config B = ConvNeXt-T + FiLM stage4
#   Config C = CLIP ViT-B/16 + FiLM([CLS])   ← original da metodologia
#   Config D = JTT (Just Train Twice)
#   Config E = ProtoFiLM (antes "Config C" nos experimentos)
#   Config F = Config E + Focal Loss γ=2

$out = "outputs\etapa2\ablation_F_focal_probe"
$log = "$out\F_focal_proto_seed42_probe.log"

New-Item -ItemType Directory -Force -Path $out | Out-Null

Write-Host "=== Config F (ProtoFiLM + Focal Loss) PROBE (10 epocas, seed 42) ===" -ForegroundColor Cyan
Write-Host "Saida: $((Resolve-Path '.').Path)\$out" -ForegroundColor Gray
Write-Host "INICIANDO F_focal_proto_seed42_probe | $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"

$params = @(
    "pipelines/05_train_ablation.py",
    "--config-id",        "B",
    "--use-proto-norm",
    "--proto-k",          "7",
    "--proto-tau",        "0.1",
    "--focal-loss",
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
