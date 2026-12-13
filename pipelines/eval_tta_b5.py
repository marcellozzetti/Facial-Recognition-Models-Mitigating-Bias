"""eval_tta_b5.py -- Test-Time Augmentation sobre checkpoint B5_q10.

TTA sem retreino: aplica N augmentacoes de color jitter por imagem e
faz ensemble (media dos logits). Avalia se incerteza fotometrica nas
fronteiras de bin beneficia grupos ambiguos (East Asian, Latino, Middle Eastern).

Uso:
    python -I pipelines/eval_tta_b5.py \
        --ckpt-b5      outputs/etapa2/ablation_B5_quantile/B5_q10/B_q10_seed42.pt \
        --dataset-root data/raw/bucket/fairface-img-margin025 \
        --train-labels data/raw/fairface/train_labels.csv \
        --val-labels   data/raw/fairface/val_labels.csv \
        --mst-parquet  outputs/etapa1/fairface_train_mst.parquet \
        --n-aug        8 \
        --output-dir   outputs/etapa2/eval_tta
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
from PIL import Image
from sklearn.metrics import f1_score

from face_bias.conditioning.injector import wrap_convnext_with_film

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
CLASSES = sorted([
    "Black", "East Asian", "Indian", "Latino_Hispanic",
    "Middle Eastern", "Southeast Asian", "White",
])
CLASS_IDX = {c: i for i, c in enumerate(CLASSES)}


def build_config_b() -> nn.Module:
    bb = convnext_tiny(weights=None)
    bb.avgpool = nn.Identity()
    bb.classifier = nn.Identity()
    model = wrap_convnext_with_film(bb, cond_dim=10, num_classes=len(CLASSES))
    head = model.head
    if isinstance(head, nn.Sequential):
        layers = list(head.children())
        last_lin = max(
            (i for i, l in enumerate(layers) if isinstance(l, nn.Linear)),
            default=None,
        )
        if last_lin is not None:
            model.head = nn.Sequential(
                *layers[:last_lin], nn.Dropout(p=0.2), *layers[last_lin:]
            )
    return model


def base_transform():
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
    ])


def tta_transform(brightness=0.15, contrast=0.1, saturation=0.15, hue=0.05):
    """Augmentacao de color jitter leve -- nao altera identidade, so aparencia."""
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ColorJitter(brightness=brightness, contrast=contrast,
                      saturation=saturation, hue=hue),
        T.ToTensor(),
        T.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
    ])


def compute_quantile_norm_params(train_labels_df, mst_df, n_bins=10):
    p_cols = [f"p_{i}" for i in range(1, 11)]
    merged = (
        train_labels_df[["file"]]
        .rename(columns={"file": "path"})
        .merge(mst_df[["path"] + p_cols], on="path", how="inner")
    )
    Z = merged[p_cols].values.astype(np.float32)
    mst_w = np.arange(1, 11, dtype=np.float32)
    scores = Z @ mst_w
    bin_edges = np.quantile(scores, np.linspace(0, 1, n_bins + 1)).astype(np.float32)
    bin_edges[0] -= 1e-4
    bin_edges[-1] += 1e-4
    bin_means = np.zeros((n_bins, 10), dtype=np.float32)
    for b in range(n_bins):
        mask = (scores >= bin_edges[b]) & (scores < bin_edges[b + 1])
        if mask.sum() > 0:
            bin_means[b] = Z[mask].mean(axis=0)
    return bin_edges, bin_means


def apply_qnorm(z_raw, bin_edges, bin_means):
    score = float(np.dot(z_raw, np.arange(1, 11, dtype=np.float32)))
    b = int(np.searchsorted(bin_edges[1:-1], score))
    b = max(0, min(len(bin_means) - 1, b))
    return (z_raw - bin_means[b]).astype(np.float32)


@torch.no_grad()
def _run_base_inference(model, df, root, mst_lookup, bin_edges, bin_means,
                        tfm, batch_size=64, device="cpu"):
    """Inferencia base em batch (sem TTA)."""
    model.eval()
    all_preds, all_labels = [], []
    imgs_batch, lbs_batch, zs_batch = [], [], []

    for _, row in df.iterrows():
        with Image.open(root / row["file"]) as raw:
            img = raw.convert("RGB")
        imgs_batch.append(tfm(img))
        lbs_batch.append(CLASS_IDX[row["race"]])

        z_raw = mst_lookup.get(row["file"])
        z_tilde = apply_qnorm(z_raw, bin_edges, bin_means) if z_raw is not None \
                  else np.zeros(10, dtype=np.float32)
        zs_batch.append(z_tilde)

        if len(imgs_batch) == batch_size:
            x = torch.stack(imgs_batch).to(device)
            z = torch.tensor(np.array(zs_batch), dtype=torch.float32).to(device)
            all_preds.extend(model(x, z=z).argmax(1).cpu().tolist())
            all_labels.extend(lbs_batch)
            imgs_batch, lbs_batch, zs_batch = [], [], []

    if imgs_batch:
        x = torch.stack(imgs_batch).to(device)
        z = torch.tensor(np.array(zs_batch), dtype=torch.float32).to(device)
        all_preds.extend(model(x, z=z).argmax(1).cpu().tolist())
        all_labels.extend(lbs_batch)

    return np.array(all_labels), np.array(all_preds)


@torch.no_grad()
def run_tta_inference(model, df, root, mst_lookup, bin_edges, bin_means,
                      n_aug=8, batch_size=32, device="cpu"):
    model.eval()
    tfm_base = base_transform()
    tfm_aug  = tta_transform()

    all_preds, all_labels = [], []

    for _, row in df.iterrows():
        with Image.open(root / row["file"]) as raw:
            img = raw.convert("RGB")

        z_raw = mst_lookup.get(row["file"])
        if z_raw is not None:
            z_tilde = apply_qnorm(z_raw, bin_edges, bin_means)
        else:
            z_tilde = np.zeros(10, dtype=np.float32)

        z_t = torch.tensor(z_tilde, dtype=torch.float32).unsqueeze(0).to(device)

        # 1 passagem base + n_aug augmentadas
        transforms_to_use = [tfm_base] + [tfm_aug] * n_aug
        logits_list = []
        for tfm in transforms_to_use:
            x = tfm(img).unsqueeze(0).to(device)
            logits_list.append(model(x, z=z_t))

        # Ensemble: media dos logits (equivalente a voto suave)
        logits_avg = torch.stack(logits_list, dim=0).mean(dim=0)
        all_preds.append(int(logits_avg.argmax(dim=1).item()))
        all_labels.append(CLASS_IDX[row["race"]])

    return np.array(all_labels), np.array(all_preds)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-b5",      required=True)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--train-labels", required=True)
    p.add_argument("--val-labels",   required=True)
    p.add_argument("--mst-parquet",  required=True)
    p.add_argument("--n-aug",        type=int, default=8)
    p.add_argument("--output-dir",   default="outputs/etapa2/eval_tta")
    p.add_argument("--device",       default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    root   = Path(args.dataset_root)

    print("=" * 65)
    print(f"TTA EVAL -- B5_q10 | n_aug={args.n_aug} | device={device}")
    print("=" * 65)

    train_labels = pd.read_csv(args.train_labels)
    val_labels   = pd.read_csv(args.val_labels)
    mst_df       = pd.read_parquet(args.mst_parquet)

    p_cols = [f"p_{i}" for i in range(1, 11)]
    mst_lookup = {row["path"]: row[p_cols].values.astype(np.float32)
                  for _, row in mst_df.iterrows()}

    print(f"  Val set: {len(val_labels)} imagens")
    bin_edges, bin_means = compute_quantile_norm_params(train_labels, mst_df, n_bins=10)

    model = build_config_b().to(device)
    payload = torch.load(args.ckpt_b5, map_location="cpu", weights_only=True)
    model.load_state_dict(payload.get("state_dict", payload))
    print(f"  Checkpoint: {args.ckpt_b5}")

    # Referencia: inferencia sem TTA
    print(f"\n  [1/2] Inferencia sem TTA (base)...")
    labels_base, preds_base = _run_base_inference(
        model, val_labels, root, mst_lookup, bin_edges, bin_means,
        base_transform(), batch_size=64, device=str(device)
    )
    f1_base  = f1_score(labels_base, preds_base, average="macro")
    dr_base  = f1_score(labels_base, preds_base, average=None).min() / \
               f1_score(labels_base, preds_base, average=None).max()

    # TTA
    print(f"  [2/2] Inferencia com TTA (n_aug={args.n_aug})...")
    labels_tta, preds_tta = run_tta_inference(
        model, val_labels, root, mst_lookup, bin_edges, bin_means,
        n_aug=args.n_aug, batch_size=1, device=str(device)
    )
    f1_tta = f1_score(labels_tta, preds_tta, average="macro")
    dr_tta = f1_score(labels_tta, preds_tta, average=None).min() / \
             f1_score(labels_tta, preds_tta, average=None).max()

    # Resultados
    print("\n" + "=" * 65)
    print(f"{'':22s}  {'Base':>8s}  {'TTA':>8s}  {'Delta':>8s}")
    print("-" * 65)
    print(f"  {'F1 macro':<20s}  {f1_base:.4f}  {f1_tta:.4f}  {f1_tta-f1_base:+.4f}")
    print(f"  {'DR':<20s}  {dr_base:.4f}  {dr_tta:.4f}  {dr_tta-dr_base:+.4f}")
    print("-" * 65)

    f1s_base = f1_score(labels_base, preds_base, average=None)
    f1s_tta  = f1_score(labels_tta,  preds_tta,  average=None)
    for i, cls in enumerate(CLASSES):
        d = f1s_tta[i] - f1s_base[i]
        mk = "^" if d > 0.003 else ("v" if d < -0.003 else ".")
        print(f"  {cls:<22s} {f1s_base[i]:.4f}  {f1s_tta[i]:.4f}  {d:+.4f} {mk}")

    print("=" * 65)


if __name__ == "__main__":
    main()
