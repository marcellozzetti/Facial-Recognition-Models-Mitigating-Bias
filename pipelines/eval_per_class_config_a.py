"""Avaliação per-class F1 — Config A, val set completo.

Carrega checkpoint, roda inferência em todo o val set, imprime tabela
com precision / recall / F1 por grupo racial e Disparity Ratio.

Uso:
    python pipelines/eval_per_class_config_a.py \
        --checkpoint  outputs/etapa2/ablation/A_seed42.pt \
        --dataset-root data/raw/bucket/fairface-img-margin025 \
        --val-labels   data/raw/fairface/val_labels.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as tvm
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
CLASSES = sorted([
    "Black", "East Asian", "Indian", "Latino_Hispanic",
    "Middle Eastern", "Southeast Asian", "White",
])


def build_config_a() -> nn.Module:
    model = tvm.convnext_tiny(weights=None)
    in_f = model.classifier[-1].in_features
    model.classifier[-1] = nn.Sequential(
        nn.Dropout(p=0.0),          # dropout desligado na eval de qualquer forma
        nn.Linear(in_f, len(CLASSES)),
    )
    return model


def load_checkpoint(model: nn.Module, ckpt_path: str) -> None:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state   = payload.get("state_dict", payload)
    model.load_state_dict(state)


def val_transform():
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
    ])


@torch.no_grad()
def run_inference(model, df, root, tfm, batch_size=64, device="cpu"):
    model.eval()
    all_preds, all_labels = [], []
    class_idx = {c: i for i, c in enumerate(CLASSES)}

    imgs_batch, lbs_batch = [], []
    for _, row in df.iterrows():
        img = Image.open(root / row["file"]).convert("RGB")
        imgs_batch.append(tfm(img))
        lbs_batch.append(class_idx[row["race"]])

        if len(imgs_batch) == batch_size:
            x = torch.stack(imgs_batch).to(device)
            logits = model(x)
            all_preds.extend(logits.argmax(1).cpu().tolist())
            all_labels.extend(lbs_batch)
            imgs_batch, lbs_batch = [], []

    if imgs_batch:
        x = torch.stack(imgs_batch).to(device)
        logits = model(x)
        all_preds.extend(logits.argmax(1).cpu().tolist())
        all_labels.extend(lbs_batch)

    return np.array(all_labels), np.array(all_preds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",   required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--val-labels",   required=True)
    parser.add_argument("--batch-size",   type=int, default=64)
    parser.add_argument("--device",       default="cpu")
    parser.add_argument("--output-csv",   default="")
    args = parser.parse_args()

    df   = pd.read_csv(args.val_labels)
    root = Path(args.dataset_root)
    tfm  = val_transform()

    model = build_config_a()
    load_checkpoint(model, args.checkpoint)
    device = torch.device(args.device)
    model.to(device)

    print(f"[eval] Rodando inferência em {len(df)} imagens no {args.device}...")
    labels, preds = run_inference(model, df, root, tfm, args.batch_size, device)

    # ── Relatório por classe ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Per-class F1 — Config A seed=42 (best ep=6)")
    print("=" * 60)
    print(classification_report(labels, preds, target_names=CLASSES, digits=4))

    f1s = f1_score(labels, preds, average=None)
    dr  = f1s.min() / f1s.max()

    rows = []
    for i, cls in enumerate(CLASSES):
        rows.append({"group": cls, "f1": f1s[i], "n_val": int((labels == i).sum())})
    df_out = pd.DataFrame(rows).sort_values("f1", ascending=True)

    print("Ranking de F1 por grupo (pior → melhor):")
    for _, r in df_out.iterrows():
        bar = "█" * int(r["f1"] * 30)
        print(f"  {r['group']:<20s} {r['f1']:.4f}  {bar}")

    print(f"\nF1 macro : {f1s.mean():.4f}")
    print(f"Worst F1 : {f1s.min():.4f}  ({CLASSES[int(f1s.argmin())]})")
    print(f"Best F1  : {f1s.max():.4f}  ({CLASSES[int(f1s.argmax())]})")
    print(f"DR       : {dr:.4f}")

    if args.output_csv:
        df_out.to_csv(args.output_csv, index=False)
        print(f"\nTabela salva em: {args.output_csv}")


if __name__ == "__main__":
    main()
