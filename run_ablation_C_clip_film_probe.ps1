# Config C (CLIP + FiLM) PROBE — 10 épocas, seed 42
# Config C original da metodologia: Radford et al. (2021) CLIP ViT-B/16 pré-treinado
# em 400M pares WIT. FiLM aplicado no token [CLS] após bloco 12 do encoder visual.
# Hipótese: representações semânticas CLIP + condicionamento z_mst quebram o platô F1~0.713.
#
# Nomenclatura:
#   Config C = CLIP + FiLM            (esta config — backbone semântico rico)
#   Config E = ProtoFiLM ConvNeXt-T   (antes chamada "Config C" nos experimentos)

$out = "outputs\etapa2\ablation_C_clip_film_probe"
$log = "$out\C_clip_film_seed42_probe.log"

New-Item -ItemType Directory -Force -Path $out | Out-Null

Write-Host "=== Config C (CLIP + FiLM) PROBE (10 epocas, seed 42) ===" -ForegroundColor Cyan
Write-Host "Saida: $((Resolve-Path '.').Path)\$out" -ForegroundColor Gray
Write-Host "INICIANDO C_clip_film_seed42_probe | $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"

$params = @(
    "pipelines/05_train_ablation.py",
    "--config-id",        "C",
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
