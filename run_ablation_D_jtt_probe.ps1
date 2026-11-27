# Config D (JTT — Just Train Twice) PROBE — stage1=5ep + stage2=10ep, seed 42
# Liu, Haghgoo et al. ICML 2021: identificar exemplos difíceis (Stage 1)
# e retreinar com hard examples upsamplados ×20 (Stage 2).
# Base: ProtoFiLM (Config C) — melhor modelo single-stage até agora.
# patience=999 garante que todas as épocas do Stage 2 sejam executadas.

$out = "outputs\etapa2\ablation_D_jtt_probe"
$log = "$out\D_jtt_proto_seed42_probe.log"

New-Item -ItemType Directory -Force -Path $out | Out-Null

Write-Host "=== Config D (JTT + ProtoFiLM) PROBE (stage1=5ep + stage2=10ep, seed 42) ===" -ForegroundColor Cyan
Write-Host "Saida: $((Resolve-Path '.').Path)\$out" -ForegroundColor Gray
Write-Host "INICIANDO D_jtt_proto_seed42_probe | $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"

$params = @(
    "pipelines/05_train_ablation.py",
    "--config-id",           "D",
    "--use-proto-norm",
    "--proto-k",             "7",
    "--proto-tau",           "0.1",
    "--jtt-stage1-epochs",   "5",
    "--jtt-up-weight",       "20",
    "--jtt-top-pct",         "0.3",
    "--seed",                "42",
    "--max-epochs",          "10",
    "--patience",            "999",
    "--dataset-root",        "data/raw/bucket/fairface-img-margin025",
    "--train-labels",        "data/raw/fairface/train_labels.csv",
    "--val-labels",          "data/raw/fairface/val_labels.csv",
    "--mst-predictions",     "outputs/etapa1/fairface_train_mst.parquet",
    "--output",              $out,
    "--device",              "cuda"
)

python -I @params 2>&1 | Tee-Object -FilePath $log

if ($LASTEXITCODE -eq 0) {
    Write-Host "CONCLUIDO | $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ForegroundColor Green
} else {
    Write-Host "ERRO: exit code $LASTEXITCODE" -ForegroundColor Red
    exit $LASTEXITCODE
}
