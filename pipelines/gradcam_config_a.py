"""GradCAM — Config A (ConvNeXt-T), 1 imagem por grupo racial.

Visualiza onde o modelo olha para classificar cada grupo racial.
Checkpoint: ep=6 best (val_F1=0.7121). Target: features[7] (7×7×768).

Uso:
    python pipelines/gradcam_config_a.py \
        --checkpoint  outputs/etapa2/ablation/A_seed42.pt \
        --dataset-root data/raw/bucket/fairface-img-margin025 \
        --val-labels   data/raw/fairface/val_labels.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
import torchvision.transforms as T
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
CLASSES = sorted([
    "Black", "East Asian", "Indian", "Latino_Hispanic",
    "Middle Eastern", "Southeast Asian", "White",
])
CLASS_IDX = {c: i for i, c in enumerate(CLASSES)}


# ─── Model ────────────────────────────────────────────────────────────────────

def build_config_a() -> nn.Module:
    """Config A idêntico ao pipeline de treino."""
    model = tvm.convnext_tiny(weights=None)
    in_f = model.classifier[-1].in_features   # 768
    model.classifier[-1] = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_f, len(CLASSES)),
    )
    return model


def load_checkpoint(model: nn.Module, ckpt_path: str) -> None:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state   = payload.get("state_dict", payload)   # suporte a ambos os formatos
    model.load_state_dict(state)


# ─── Grad-CAM ─────────────────────────────────────────────────────────────────

class GradCAM:
    def __init__(self, model: nn.Module, target: nn.Module):
        self.model       = model
        self.activations = None
        self.gradients   = None
        self._h = [
            target.register_forward_hook(
                lambda m, i, o: setattr(self, "activations", o.detach())
            ),
            target.register_full_backward_hook(
                lambda m, gi, go: setattr(self, "gradients", go[0].detach())
            ),
        ]

    def remove(self):
        for h in self._h:
            h.remove()

    def __call__(self, x: torch.Tensor, cls: int | None = None):
        self.model.eval()
        x     = x.unsqueeze(0)
        logits = self.model(x)
        pred   = int(logits.argmax(1).item())
        cls    = cls if cls is not None else pred

        self.model.zero_grad()
        logits[:, cls].sum().backward()

        w   = self.gradients.mean(dim=(2, 3), keepdim=True)         # (1,C,1,1)
        cam = F.relu((w * self.activations).sum(1, keepdim=True))   # (1,1,H,W)
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam /= cam.max()
        return cam, pred


def overlay_heatmap(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    hm = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img_rgb, 1 - alpha, hm, alpha, 0)


# ─── Utils ────────────────────────────────────────────────────────────────────

def val_transform():
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
    ])


def denorm(t: torch.Tensor) -> np.ndarray:
    img = t.permute(1, 2, 0).cpu().numpy()
    img = img * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def sample_one_per_group(df: pd.DataFrame, root: Path, rng: np.random.Generator) -> list[tuple]:
    """Retorna lista de (group, fpath) — 1 por grupo, amostragem aleatória dos 50 primeiros."""
    rows = []
    for cls in CLASSES:
        sub = df[df["race"] == cls].reset_index(drop=True)
        if len(sub) == 0:
            print(f"[WARN] Sem imagens para {cls}", file=sys.stderr)
            continue
        idx  = int(rng.integers(0, min(50, len(sub))))
        rows.append((cls, sub.loc[idx, "file"]))
    return rows


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",   required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--val-labels",   required=True)
    parser.add_argument("--output",       default="outputs/etapa2/ablation/gradcam_A_seed42.png")
    parser.add_argument("--seed",         type=int, default=42)
    parser.add_argument("--alpha",        type=float, default=0.42)
    args = parser.parse_args()

    rng  = np.random.default_rng(args.seed)
    root = Path(args.dataset_root)
    df   = pd.read_csv(args.val_labels)
    tfm  = val_transform()

    # ── Modelo ──────────────────────────────────────────────────────────────
    model = build_config_a()
    load_checkpoint(model, args.checkpoint)
    model.eval()

    target = model.features[7]           # último bloco ConvNeXt → 7×7×768
    cam_fn = GradCAM(model, target)

    # ── Amostrar imagens ────────────────────────────────────────────────────
    samples = sample_one_per_group(df, root, rng)
    n = len(samples)

    # ── Figura ──────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(7, 2.9 * n), facecolor="#0f1117")
    gs  = gridspec.GridSpec(n, 2, figure=fig, hspace=0.08, wspace=0.04)

    for i, (group, fpath) in enumerate(samples):
        img_pil = Image.open(root / fpath).convert("RGB")
        tensor  = tfm(img_pil)
        img_np  = denorm(tensor)

        heatmap, pred = cam_fn(tensor)
        ov = overlay_heatmap(img_np, heatmap, alpha=args.alpha)

        pred_name = CLASSES[pred]
        correct   = (pred_name == group)

        ax_orig = fig.add_subplot(gs[i, 0])
        ax_cam  = fig.add_subplot(gs[i, 1])

        ax_orig.imshow(img_np)
        ax_orig.axis("off")
        ax_orig.set_title(group, fontsize=8.5, color="#c8cde0", pad=2.5, fontweight="bold")

        ax_cam.imshow(ov)
        ax_cam.axis("off")
        label_color = "#3ecf8e" if correct else "#ff6b6b"
        icon = "✓" if correct else "✗"
        ax_cam.set_title(
            f"{icon} pred: {pred_name}",
            fontsize=8.5, color=label_color, pad=2.5, fontweight="bold",
        )

    fig.suptitle(
        "Grad-CAM — Config A (ConvNeXt-T, seed=42, ep=6)\n"
        "Target: features[7]  |  esq=original  dir=heatmap  verde=correto  vermelho=erro",
        fontsize=9, color="#8891b0", y=1.005,
    )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Salvo em: {out}")
    cam_fn.remove()


if __name__ == "__main__":
    main()
