"""Pipeline auxiliar — Auditoria de ativações camada a camada.

Resposta ao feedback da banca: "exercício simulando detalhe por detalhe
em cada camada, o que é passado, analisado, auditado — algo pode estar
passando despercebido em todo o processo de treinamento e validação."

Propósito:
  Medir em CADA estágio do ConvNeXt-T quanto de informação racial
  e de tom de pele sobrevive na representação. Isso permite:
    1. Identificar em qual camada o viés racial se forma.
    2. Verificar se o FiLM (Config B) realmente reduz a separabilidade racial.
    3. Detectar leakages ou comportamentos inesperados.

Estágios inspecionados (global avg pool após cada módulo):
  [0] stem+down   3→96ch,   56×56  (stem convolution + downsampling)
  [1] stage1      96ch,     56×56  (3 ConvNeXt blocks — baixo nível: bordas/textura)
  [2] down_1→2    96→192ch, 28×28
  [3] stage2      192ch,    28×28  (3 ConvNeXt blocks — textura/cor, pele visível)
  [4] down_2→3    192→384ch,14×14
  [5] stage3      384ch,    14×14  (9 ConvNeXt blocks — semântico: olhos, nariz)
  [6] down_3→4    384→768ch, 7×7
  [7] stage4      768ch,     7×7   (3 ConvNeXt blocks — identidade/raça) ← FiLM aqui

Métricas por estágio (probe no conjunto de VALIDAÇÃO):
  race_probe_f1   : F1-macro de logistic regression (features → raça)
  race_probe_dr   : Disparidade Racial desse probe
  race_separab    : variância entre-grupos / variância intra-grupos (↑ = mais viés)
  mst_probe_r2    : R² de probe linear (features → score MST escalar)
  mst_max_pearson : max |corr(feature_j, mst_score)| sobre as top-50 features

Config B — análise adicional do FiLM:
  Captura ativações ANTES e DEPOIS do FiLM no Stage 4 e computa as mesmas
  métricas para verificar se o FiLM reduz a separabilidade racial.

Uso:
    # Piloto rápido — sem checkpoint, backbone pré-treinado, 1000 amostras
    python pipelines/audit_layer_activations.py ^
        --config-id A ^
        --val-labels data/raw/fairface/val_labels.csv ^
        --dataset-root data/raw/bucket/fairface-img-margin025 ^
        --mst-predictions outputs/etapa1/fairface_val_mst.parquet ^
        --output outputs/auditoria_camadas/baseline_pretrain ^
        --pilot-samples 1000 --device cpu

    # Com checkpoint fine-tuned Config A
    python pipelines/audit_layer_activations.py ^
        --config-id A ^
        --checkpoint outputs/etapa2/ablation_A_seed42.pt ^
        --val-labels data/raw/fairface/val_labels.csv ^
        --dataset-root data/raw/bucket/fairface-img-margin025 ^
        --mst-predictions outputs/etapa1/fairface_val_mst.parquet ^
        --output outputs/auditoria_camadas/A_seed42

    # Config B com FiLM + efeito do FiLM
    python pipelines/audit_layer_activations.py ^
        --config-id B ^
        --checkpoint outputs/etapa2/ablation_B_clean/B_seed42.pt ^
        --val-labels data/raw/fairface/val_labels.csv ^
        --dataset-root data/raw/bucket/fairface-img-margin025 ^
        --mst-predictions outputs/etapa1/fairface_val_mst.parquet ^
        --output outputs/auditoria_camadas/B_seed42 ^
        --pilot-samples 2000
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from face_bias.conditioning import wrap_convnext_with_film  # noqa: E402
from face_bias.fairness.disparity_ratio import per_class_f1  # noqa: E402

try:
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:
    raise ImportError("pip install scikit-learn necessário para este script.") from exc

logger = logging.getLogger("pipelines.audit_layer_activations")

STAGE_NAMES = [
    "stem+down",   # 0: 3->96ch,   56x56
    "stage1",      # 1: 96ch,     56x56  (3 blocos - bordas/textura)
    "down_1->2",   # 2: 96->192ch, 28x28
    "stage2",      # 3: 192ch,    28x28  (3 blocos - textura/cor)
    "down_2->3",   # 4: 192->384ch,14x14
    "stage3",      # 5: 384ch,    14x14  (9 blocos - semantico)
    "down_3->4",   # 6: 384->768ch, 7x7
    "stage4",      # 7: 768ch,     7x7   (3 blocos - identidade) <- FiLM
]
STAGE_CHANNELS = [96, 96, 192, 192, 384, 384, 768, 768]
FAIRFACE_CLASSES = 7
IMAGE_SIZE = 224


# ─────────────────────────────────────────────────────────────────────────────
# Dataset de auditoria (z_mst RAW, sem normalização)
# ─────────────────────────────────────────────────────────────────────────────
class AuditDataset(Dataset):
    def __init__(
        self,
        images_root: Path,
        labels_df: pd.DataFrame,
        mst_df: pd.DataFrame,
        transform: transforms.Compose,
    ):
        self.root = Path(images_root)
        self.files = labels_df["file"].tolist()
        class_names = sorted(labels_df["race"].unique().tolist())
        self.class_names = class_names
        self.class_to_idx = {c: i for i, c in enumerate(class_names)}
        self.labels = [self.class_to_idx[r] for r in labels_df["race"].tolist()]
        self.transform = transform
        p_cols = [f"p_{i}" for i in range(1, 11)]
        self.mst_lookup: dict[str, np.ndarray] = {}
        for _, row in mst_df.iterrows():
            key = row["path"]
            self.mst_lookup[key] = np.array([row[c] for c in p_cols], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        path = self.root / self.files[idx]
        with Image.open(path) as im:
            x = self.transform(im.convert("RGB"))
        y = int(self.labels[idx])
        z = self.mst_lookup.get(
            self.files[idx], np.ones(10, dtype=np.float32) / 10.0
        )
        return x, y, torch.from_numpy(z)


# ─────────────────────────────────────────────────────────────────────────────
# Coleta de ativações com hooks
# ─────────────────────────────────────────────────────────────────────────────
def collect_activations(
    model: nn.Module,
    loader: DataLoader,
    config_id: str,
    device: torch.device,
) -> dict:
    """
    Registra hooks em cada estágio do ConvNeXt-T e coleta ativações após
    global average pooling.

    Retorna dict com chaves:
      "stage0".."stage7"    : np.ndarray (N, channels)
      "film_post"           : np.ndarray (N, 768)  — apenas Config B, pós-FiLM
      "race_labels"         : np.ndarray (N,)
      "z_mst_raw"           : np.ndarray (N, 10)
    """
    # Referência ao backbone.features
    is_config_b = config_id in ("B",)
    if is_config_b:
        backbone_features = model.backbone.features
    else:
        backbone_features = model.features

    buffers: dict[str, list] = {f"stage{i}": [] for i in range(8)}
    if is_config_b:
        buffers["film_post"] = []

    hooks = []

    def _hook_factory(key: str):
        def _hook(module, inp, out):
            # Global avg pool se 4D (N, C, H, W) → (N, C)
            if out.dim() == 4:
                feat = out.mean(dim=[2, 3])
            elif out.dim() == 3:
                feat = out.mean(dim=1)  # (N, L, C) → (N, C)
            else:
                feat = out
            buffers[key].append(feat.detach().cpu().float().numpy())
        return _hook

    for i in range(8):
        h = backbone_features[i].register_forward_hook(_hook_factory(f"stage{i}"))
        hooks.append(h)

    if is_config_b:
        h = model.film_layer.register_forward_hook(_hook_factory("film_post"))
        hooks.append(h)

    all_races: list[np.ndarray] = []
    all_zmst: list[np.ndarray] = []

    model.eval()
    with torch.inference_mode():
        for batch in loader:
            x, y, z = batch
            x = x.to(device)
            z = z.to(device)
            if is_config_b:
                model(x, z=z)
            else:
                model(x)
            all_races.append(y.numpy())
            all_zmst.append(z.cpu().numpy())

    for h in hooks:
        h.remove()

    result: dict[str, np.ndarray] = {}
    for key, buf in buffers.items():
        if buf:
            result[key] = np.concatenate(buf, axis=0)
    result["race_labels"] = np.concatenate(all_races, axis=0)
    result["z_mst_raw"] = np.concatenate(all_zmst, axis=0)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Métricas de cada estágio
# ─────────────────────────────────────────────────────────────────────────────
def compute_stage_metrics(
    X: np.ndarray,
    y_race: np.ndarray,
    z_mst: np.ndarray,
    class_names: list[str],
    max_probe_iter: int = 300,
) -> dict:
    """
    X       : (N, D) features globalmente avg-pooled
    y_race  : (N,) int labels de raça
    z_mst   : (N, 10) vetor MST bruto (softmax sobre 10 tons)

    Retorna dict com 5 métricas escalares.
    """
    # Score MST escalar: valor esperado E[MST] = Σ p_i·i (1-based)
    mst_weights = np.arange(1, 11, dtype=np.float32)
    mst_score = z_mst @ mst_weights  # (N,)

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X.astype(np.float64))

    # 1. Race probe: logistic regression features → raça
    n_classes = len(class_names)
    clf = LogisticRegression(
        max_iter=max_probe_iter, C=0.1, solver="lbfgs",
        n_jobs=1, random_state=42,
    )
    clf.fit(X_s, y_race)
    preds = clf.predict(X_s)
    per_f1 = per_class_f1(y_race, preds, n_classes)
    race_f1 = float(np.nanmean(per_f1))
    valid_f1 = per_f1[~np.isnan(per_f1)]
    race_dr = (
        float(valid_f1.min() / valid_f1.max())
        if valid_f1.size >= 2 and valid_f1.max() > 0
        else float("nan")
    )

    # 2. Separabilidade racial: B_var / W_var (análogo ao critério de Fisher)
    grand_mean = X.mean(axis=0)
    B_var = W_var = 0.0
    for g in range(n_classes):
        mask = y_race == g
        if mask.sum() < 2:
            continue
        g_mean = X[mask].mean(axis=0)
        B_var += float(mask.sum()) * float(np.linalg.norm(g_mean - grand_mean) ** 2)
        W_var += float(np.sum((X[mask] - g_mean[None]) ** 2))
    race_separab = float(B_var / (W_var + 1e-9))

    # 3. MST probe R²: ridge regression features → score MST
    reg = Ridge(alpha=1.0)
    reg.fit(X_s, mst_score)
    mst_r2 = float(reg.score(X_s, mst_score))

    # 4. Max |Pearson| entre features de maior variância e score MST
    top_k = min(50, X.shape[1])
    top_idx = np.argsort(X.var(axis=0))[-top_k:]
    corrs = [
        abs(float(np.corrcoef(X[:, j], mst_score)[0, 1]))
        for j in top_idx
    ]
    mst_max_pearson = float(max(corrs)) if corrs else 0.0

    return {
        "race_probe_f1": round(race_f1, 4),
        "race_probe_dr": round(race_dr, 4),
        "race_separab": round(race_separab, 6),
        "mst_probe_r2": round(mst_r2, 4),
        "mst_max_pearson": round(mst_max_pearson, 4),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Construção do modelo para auditoria
# ─────────────────────────────────────────────────────────────────────────────
def build_model(config_id: str, checkpoint_path: Optional[Path], device: torch.device) -> nn.Module:
    if config_id == "A":
        model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        # Adaptar head para 7 classes (mesmo padrão do treino)
        model.classifier[-1] = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(model.classifier[-1].in_features, FAIRFACE_CLASSES),
        )
    elif config_id == "B":
        bb = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        bb.avgpool = nn.Identity()
        bb.classifier = nn.Identity()
        model = wrap_convnext_with_film(bb, cond_dim=10, num_classes=FAIRFACE_CLASSES)
        # Adicionar dropout no head para corresponder ao treino
        if isinstance(model.head[-1], nn.Linear):
            layers = list(model.head.children())
            last_lin_idx = max(i for i, lyr in enumerate(layers) if isinstance(lyr, nn.Linear))
            model.head = nn.Sequential(
                *layers[:last_lin_idx],
                nn.Dropout(p=0.2),
                layers[last_lin_idx],
            )
    else:
        raise ValueError(f"config_id não suportado para auditoria: {config_id!r}. Use A ou B.")

    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        state = ckpt.get("state_dict", ckpt)
        result = model.load_state_dict(state, strict=False)
        logger.info(
            "Checkpoint carregado: %s | missing=%d unexpected=%d",
            checkpoint_path.name,
            len(result.missing_keys),
            len(result.unexpected_keys),
        )
        if result.missing_keys:
            logger.warning("missing_keys: %s", result.missing_keys[:10])
    else:
        if checkpoint_path is not None:
            logger.warning("Checkpoint não encontrado em %s — usando pesos pré-treinados.", checkpoint_path)
        else:
            logger.info("Sem checkpoint — usando pesos pré-treinados (ImageNet) sem fine-tuning.")

    return model.to(device)


# ─────────────────────────────────────────────────────────────────────────────
# Relatório textual
# ─────────────────────────────────────────────────────────────────────────────
def print_report(stage_results: dict, config_id: str, n_samples: int, checkpoint_path: Optional[Path]) -> None:
    ckpt_name = checkpoint_path.name if checkpoint_path else "pré-treinado (sem fine-tuning)"
    print(f"\n{'=' * 90}")
    print(f"  AUDITORIA CAMADA A CAMADA -- Config {config_id}  |  {n_samples} amostras  |  {ckpt_name}")
    print(f"{'=' * 90}")
    hdr = f"{'Estagio':<14} {'race_F1':>8} {'race_DR':>8} {'race_sep':>10} {'mst_R2':>8} {'mst_pear':>9}"
    print(hdr)
    print("-" * 60)
    stage_order = [f"stage{i}" for i in range(8)] + ["film_post"]
    for key in stage_order:
        if key not in stage_results:
            continue
        m = stage_results[key]
        label = key
        if key == "film_post":
            label = "FiLM->out"
        elif key.startswith("stage") and key[5:].isdigit():
            idx = int(key[5:])
            label = STAGE_NAMES[idx] if idx < len(STAGE_NAMES) else key
        film_tag = " <- FiLM" if key == "stage7" and config_id == "B" else ""
        print(
            f"{label:<14} {m['race_probe_f1']:>8.4f} {m['race_probe_dr']:>8.4f} "
            f"{m['race_separab']:>10.4f} {m['mst_probe_r2']:>8.4f} "
            f"{m['mst_max_pearson']:>9.4f}{film_tag}"
        )
    if config_id == "B" and "stage7" in stage_results and "film_post" in stage_results:
        pre = stage_results["stage7"]
        post = stage_results["film_post"]
        delta_sep = post["race_separab"] - pre["race_separab"]
        delta_f1 = post["race_probe_f1"] - pre["race_probe_f1"]
        delta_r2 = post["mst_probe_r2"] - pre["mst_probe_r2"]
        print("-" * 60)
        print(f"  Efeito FiLM (pos - pre Stage 4):")
        print(f"    D race_separab = {delta_sep:+.4f}  {'v (menos vies racial)' if delta_sep < 0 else '^ (mais vies racial)'}")
        print(f"    D race_F1_probe = {delta_f1:+.4f}  {'v (features menos raca-preditivas)' if delta_f1 < 0 else '^'}")
        print(f"    D mst_R2        = {delta_r2:+.4f}  {'v (menos info MST nas features)' if delta_r2 < 0 else '^ (mais info MST explorada)'}")
    print(f"{'=' * 90}\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Auditoria de ativações camada a camada — ConvNeXt-T.")
    p.add_argument("--config-id", choices=["A", "B"], required=True,
                   help="A = ConvNeXt-T puro; B = ConvNeXt-T + FiLM.")
    p.add_argument("--checkpoint", type=Path, default=None,
                   help="Checkpoint .pt com state_dict. Omitir usa pesos ImageNet pré-treinados.")
    p.add_argument("--val-labels", type=Path, required=True,
                   help="CSV de labels do validation set (colunas: file, race).")
    p.add_argument("--dataset-root", type=Path, required=True,
                   help="Raiz das imagens do FairFace.")
    p.add_argument("--mst-predictions", type=Path, required=True,
                   help="Parquet com predições MST do val set (colunas: path, p_1..p_10).")
    p.add_argument("--output", type=Path, required=True,
                   help="Diretório de saída para JSON e relatório.")
    p.add_argument("--pilot-samples", type=int, default=0,
                   help="Se > 0, subsampla aleatoriamente N amostras para piloto rápido.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--probe-iter", type=int, default=300,
                   help="Máximo de iterações do probe logístico (default=300).")
    p.add_argument("--device", default="cuda",
                   help="Dispositivo para inferência. 'cpu' funciona para piloto.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    args = parse_args(argv)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(
        args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu"
    )
    logger.info("Device: %s", device)

    # ── carrega dados ──
    val_labels = pd.read_csv(args.val_labels)
    mst_df = pd.read_parquet(args.mst_predictions)
    logger.info("Val set: %d imagens | MST parquet: %d linhas", len(val_labels), len(mst_df))

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    dataset = AuditDataset(args.dataset_root, val_labels, mst_df, transform)
    class_names = dataset.class_names
    logger.info("Classes: %s", class_names)

    if args.pilot_samples > 0 and args.pilot_samples < len(dataset):
        indices = np.random.choice(len(dataset), args.pilot_samples, replace=False)
        dataset = Subset(dataset, indices.tolist())
        logger.info("Piloto: %d/%d amostras selecionadas aleatoriamente.", args.pilot_samples, len(val_labels))

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    # ── carrega modelo ──
    model = build_model(args.config_id, args.checkpoint, device)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info("Modelo: Config %s | %d parâmetros totais", args.config_id, total_params)

    # ── coleta ativações ──
    logger.info("Coletando ativações em %d batches...", len(loader))
    activations = collect_activations(model, loader, args.config_id, device)
    n_samples = activations["race_labels"].shape[0]
    logger.info("Ativações coletadas: N=%d amostras", n_samples)

    # ── computa métricas por estágio ──
    stage_results: dict[str, dict] = {}
    stage_keys = [f"stage{i}" for i in range(8)]
    if args.config_id == "B":
        stage_keys.append("film_post")

    for key in stage_keys:
        if key not in activations:
            continue
        X = activations[key]
        y_race = activations["race_labels"]
        z_mst = activations["z_mst_raw"]
        logger.info("Probe em %s — shape=%s", key, X.shape)
        metrics = compute_stage_metrics(X, y_race, z_mst, class_names, max_probe_iter=args.probe_iter)
        stage_results[key] = metrics
        logger.info(
            "%s -> race_F1=%.4f DR=%.4f sep=%.4f mst_R2=%.4f pearson=%.4f",
            key, metrics["race_probe_f1"], metrics["race_probe_dr"],
            metrics["race_separab"], metrics["mst_probe_r2"], metrics["mst_max_pearson"],
        )

    # ── relatório ──
    print_report(stage_results, args.config_id, n_samples, args.checkpoint)

    # ── salva JSON ──
    args.output.mkdir(parents=True, exist_ok=True)
    result_data = {
        "config_id": args.config_id,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "n_samples": n_samples,
        "pilot": args.pilot_samples > 0,
        "class_names": class_names,
        "stages": {
            key: {
                "stage_name": (
                    STAGE_NAMES[int(key[5:])]
                    if key.startswith("stage") and key[5:].isdigit() and int(key[5:]) < len(STAGE_NAMES)
                    else key
                ),
                "channels": (
                    STAGE_CHANNELS[int(key[5:])]
                    if key.startswith("stage") and key[5:].isdigit() and int(key[5:]) < len(STAGE_CHANNELS)
                    else None
                ),
                **metrics,
            }
            for key, metrics in stage_results.items()
        },
    }

    suffix = f"_pilot{n_samples}" if args.pilot_samples > 0 else ""
    out_json = args.output / f"audit_{args.config_id}{suffix}.json"
    out_json.write_text(json.dumps(result_data, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Resultado salvo em: %s", out_json)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
