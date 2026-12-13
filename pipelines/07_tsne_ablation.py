"""
07_tsne_ablation.py
Extrai features pré-classificação de cada config oficial (seed=42) e gera
visualizações t-SNE coloridas por grupo racial do FairFace.

Uso:
    python -I pipelines/07_tsne_ablation.py [--max-samples 2000] [--out-dir outputs/etapa2/tsne]
"""

import sys
import argparse
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from torchvision import transforms

# ── Adiciona raiz do projeto ao sys.path ──────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipelines"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ── Constantes ────────────────────────────────────────────────────────────────
IMAGE_SIZE   = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

FAIRFACE_RACES = [
    "Black", "East Asian", "Indian", "Latino_Hispanic",
    "Middle Eastern", "Southeast Asian", "White",
]
# Paleta CVD-safe (7 categorias)
RACE_COLORS = [
    "#E6194B", "#3CB44B", "#4363D8", "#F58231",
    "#911EB4", "#42D4F4", "#808000",
]
RACE_TO_IDX = {r: i for i, r in enumerate(FAIRFACE_RACES)}

# ── Configurações oficiais ────────────────────────────────────────────────────
# Formato: (config_id_label, config_type, out_dir, checkpoint_glob, build_kwargs)
OFFICIAL_CONFIGS = [
    # Config A — ConvNeXt-T puro
    dict(label="A1", config_type="A", out_dir="ablation_A1_baseline_m025",   ckpt_glob="A_seed42.pt"),
    dict(label="A2", config_type="A", out_dir="ablation_A2_baseline_m125",   ckpt_glob="A_seed42.pt"),
    dict(label="A3", config_type="C", out_dir="ablation_A3_clip_baseline",   ckpt_glob="C_seed42.pt"),
    # Config B — ConvNeXt-T + FiLM
    dict(label="B1", config_type="B", out_dir="ablation_B1_film_zero",       ckpt_glob="*seed42*.pt"),
    dict(label="B2", config_type="B", out_dir="ablation_B2_zmst_q10",        ckpt_glob="*seed42*.pt"),
    dict(label="B3", config_type="B", out_dir="ablation_B3_whitening_upper", ckpt_glob="*seed42*.pt", build_kwargs=dict(no_head_ln=False)),
    dict(label="B4", config_type="B", out_dir="ablation_B4_adversarial_grl", ckpt_glob="*seed42*.pt"),
    dict(label="B5", config_type="B", out_dir="ablation_B5_lab_spatial",     ckpt_glob="*seed42*.pt", build_kwargs=dict(cond_dim=3)),
    dict(label="B6", config_type="B", out_dir="ablation_B6_focal_loss",      ckpt_glob="*seed42*.pt"),
    # Config C — CLIP ViT-B/16 + FiLM
    dict(label="C1", config_type="C", out_dir="ablation_C1_baseline",        ckpt_glob="*seed42*.pt"),
    dict(label="C2", config_type="C", out_dir="ablation_C2_early_film",      ckpt_glob="*seed42*.pt", build_kwargs=dict(clip_film_block=5)),
    dict(label="C3", config_type="C", out_dir="ablation_C3_text_cond",       ckpt_glob="*seed42*.pt", build_kwargs=dict(use_text_conditioning=True, cond_dim=512)),
]


def get_eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_model(config_type: str, build_kwargs: dict, head_dropout: float = 0.2) -> nn.Module:
    """
    Constrói o modelo replicando exatamente o estado do treino (incluindo dropout no head).
    head_dropout=0.2 é o padrão usado em todos os treinos oficiais.
    """
    from importlib import import_module
    pipeline = import_module("05_train_ablation")
    fn = getattr(pipeline, "build_model_for_config")
    kw = dict(build_kwargs)
    cond_dim = kw.pop("cond_dim", 10)
    model = fn(config_type, num_classes=7, cond_dim=cond_dim, **kw)

    # Replicar head_dropout exatamente como no train_one_config
    if head_dropout > 0.0:
        if config_type == "A":
            in_f = model.classifier[-1].in_features
            model.classifier[-1] = nn.Sequential(
                nn.Dropout(p=head_dropout),
                nn.Linear(in_f, 7),
            )
        else:  # B, C
            head = getattr(model, "head", None)
            if isinstance(head, nn.Linear):
                in_f, out_f = head.in_features, head.out_features
                model.head = nn.Sequential(
                    nn.Dropout(p=head_dropout),
                    nn.Linear(in_f, out_f),
                )
            elif isinstance(head, nn.Sequential):
                layers = list(head.children())
                last_lin_idx = max(
                    (i for i, lyr in enumerate(layers) if isinstance(lyr, nn.Linear)),
                    default=None,
                )
                if last_lin_idx is not None:
                    new_layers = (
                        layers[:last_lin_idx]
                        + [nn.Dropout(p=head_dropout)]
                        + layers[last_lin_idx:]
                    )
                    model.head = nn.Sequential(*new_layers)
    return model


def get_last_linear(model: nn.Module):
    """Retorna o último nn.Linear do modelo (a cabeça de classificação)."""
    last_name, last_module = None, None
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_name, last_module = name, module
    return last_name, last_module


def extract_features(
    model: nn.Module,
    dataset_root: Path,
    val_csv: Path,
    max_samples: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Carrega até max_samples imagens do val set, passa pelo modelo e captura
    as features pré-classificação (input do último nn.Linear).
    Retorna (features, labels_int).
    """
    df = pd.read_csv(val_csv)
    df = df[df["race"].isin(FAIRFACE_RACES)].reset_index(drop=True)

    # Sub-amostragem balanceada por raça
    per_class = max_samples // len(FAIRFACE_RACES)
    sampled = df.groupby("race", group_keys=False).apply(
        lambda g: g.sample(min(len(g), per_class), random_state=42)
    ).reset_index(drop=True)

    transform = get_eval_transform()
    model.eval()

    features_list = []
    labels_list   = []

    # Hook para capturar input do último Linear
    captured: list[torch.Tensor] = []
    _, last_linear = get_last_linear(model)
    if last_linear is None:
        raise RuntimeError("Nenhum nn.Linear encontrado no modelo")

    def hook_fn(module, inp, out):
        # inp[0] shape: (batch, feature_dim) — captura features pré-Linear de toda a batch
        captured.append(inp[0].detach().cpu())

    handle = last_linear.register_forward_hook(hook_fn)

    batch_imgs = []
    batch_labels = []
    BATCH_SIZE = 64

    def flush_batch():
        if not batch_imgs:
            return
        x = torch.stack(batch_imgs).to(device)
        with torch.no_grad():
            # Passa z=None para todos — visualiza espaço de features puro
            try:
                model(x, z=None)
            except TypeError:
                # Config A não aceita z
                model(x)
        # captured tem 1 tensor (batch, dim) por chamada forward
        batch_feats = captured[0]  # (B, dim)
        for i, lbl in enumerate(batch_labels):
            features_list.append(batch_feats[i].numpy())
            labels_list.append(lbl)
        captured.clear()
        batch_imgs.clear()
        batch_labels.clear()

    for _, row in sampled.iterrows():
        img_path = dataset_root / row["file"]
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            log.warning("Erro ao abrir %s: %s", img_path, e)
            continue
        batch_imgs.append(transform(img))
        batch_labels.append(RACE_TO_IDX[row["race"]])
        if len(batch_imgs) >= BATCH_SIZE:
            flush_batch()

    flush_batch()
    handle.remove()

    return np.vstack(features_list), np.array(labels_list)


def plot_tsne(
    features_2d: np.ndarray,
    labels: np.ndarray,
    config_label: str,
    out_path: Path,
    f1_macro: Optional[float] = None,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    for i, race in enumerate(FAIRFACE_RACES):
        mask = labels == i
        if mask.sum() == 0:
            continue
        ax.scatter(
            features_2d[mask, 0], features_2d[mask, 1],
            c=RACE_COLORS[i], s=8, alpha=0.65, linewidths=0, label=race,
        )

    title = f"t-SNE — {config_label}"
    if f1_macro is not None:
        title += f"  (F1={f1_macro:.4f})"
    ax.set_title(title, color="white", fontsize=12, pad=10)
    ax.set_xlabel("t-SNE dim 1", color="#aaaaaa", fontsize=9)
    ax.set_ylabel("t-SNE dim 2", color="#aaaaaa", fontsize=9)
    ax.tick_params(colors="#666666", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    patches = [
        mpatches.Patch(color=RACE_COLORS[i], label=FAIRFACE_RACES[i])
        for i in range(len(FAIRFACE_RACES))
    ]
    ax.legend(
        handles=patches, fontsize=7, markerscale=1.5,
        facecolor="#0f3460", edgecolor="#444477", labelcolor="white",
        loc="upper right",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info("Salvo: %s", out_path)


def load_f1(out_dir: Path) -> Optional[float]:
    """Lê best_val_f1_macro do checkpoint seed=42 se disponível."""
    for pt in out_dir.glob("*seed42*.pt"):
        try:
            ckpt = torch.load(pt, map_location="cpu", weights_only=False)
            return float(ckpt.get("best_val_f1_macro", 0))
        except Exception:
            pass
    return None


def parse_args():
    p = argparse.ArgumentParser(description="t-SNE das configs de ablação")
    p.add_argument("--etapa2-dir",  default="outputs/etapa2",
                   help="Diretório raiz do etapa2")
    p.add_argument("--dataset-root", default="data/raw/bucket/fairface-img-margin125",
                   help="Raiz das imagens FairFace margin125")
    p.add_argument("--val-labels",  default="data/raw/fairface/val_labels.csv")
    p.add_argument("--out-dir",     default="outputs/etapa2/tsne",
                   help="Destino dos PNGs")
    p.add_argument("--max-samples", type=int, default=2000,
                   help="Máximo de amostras do val set por config")
    p.add_argument("--configs",     nargs="*", default=None,
                   help="Subset de configs (ex: A1 B2 C1); default=todas")
    p.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    etapa2_dir  = ROOT / args.etapa2_dir
    dataset_root = ROOT / args.dataset_root
    val_csv      = ROOT / args.val_labels
    out_dir      = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    log.info("Device: %s | max_samples=%d", device, args.max_samples)

    configs_to_run = OFFICIAL_CONFIGS
    if args.configs:
        configs_to_run = [c for c in OFFICIAL_CONFIGS if c["label"] in args.configs]

    results = []
    for cfg in configs_to_run:
        label = cfg["label"]
        cfg_dir = etapa2_dir / cfg["out_dir"]

        # Localiza checkpoint
        ckpts = list(cfg_dir.glob(cfg["ckpt_glob"]))
        if not ckpts:
            log.warning("SKIP %s — checkpoint não encontrado em %s", label, cfg_dir)
            continue
        ckpt_path = ckpts[0]
        log.info("=== %s | %s ===", label, ckpt_path.name)

        # Constrói modelo
        bk = dict(cfg.get("build_kwargs", {}))
        # C3 usa cond_dim=512; demais C usam cond_dim=10 (padrão)
        model = build_model(cfg["config_type"], bk)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.to(device)

        # Extrai features
        log.info("Extraindo features (max %d amostras)...", args.max_samples)
        feats, labels = extract_features(model, dataset_root, val_csv, args.max_samples, device)
        log.info("Features: %s | labels: %s", feats.shape, labels.shape)

        # t-SNE
        log.info("Rodando t-SNE (perplexity=30)...")
        tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
        feats_2d = tsne.fit_transform(feats)

        # Plota
        f1 = float(ckpt.get("best_val_f1_macro", 0))
        out_png = out_dir / f"tsne_{label}.png"
        plot_tsne(feats_2d, labels, label, out_png, f1_macro=f1)

        # Salva arrays para uso posterior
        np.save(out_dir / f"feats_{label}.npy", feats)
        np.save(out_dir / f"feats2d_{label}.npy", feats_2d)
        np.save(out_dir / f"labels_{label}.npy", labels)

        results.append(dict(label=label, n_samples=len(labels), f1=f1, png=str(out_png)))
        del model
        torch.cuda.empty_cache() if device.type == "cuda" else None

    # Resumo
    log.info("=== t-SNE concluído ===")
    for r in results:
        log.info("  %s: n=%d | F1=%.4f | %s", r["label"], r["n_samples"], r["f1"], r["png"])


if __name__ == "__main__":
    main()
