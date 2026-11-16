"""Pipeline stage — Etapa 2: treinamento das 3 configurações A/B/C.

Cap. 4 §4.7. Protocolo de ablação com 3 seeds (42, 1, 2) × 3 configs = 9 treinos.

Config A: ConvNeXt-T puro (baseline, sem FiLM)
Config B: ConvNeXt-T + FiLM(z_mst, 10-dim) após Stage 4 — proposta principal
Config C: CLIP ViT-B/16 + FiLM(z_mst, 10-dim) no [CLS] token — ablação do backbone

Uso:
    python pipelines/05_train_ablation.py --config-id A --seed 42
    python pipelines/05_train_ablation.py --config-id B --seed 42 \\
        --mst-predictions outputs/etapa1/fairface_train_mst.parquet
    python pipelines/05_train_ablation.py --config-id C --seed 42 \\
        --mst-predictions outputs/etapa1/fairface_train_mst.parquet \\
        --clip-cache outputs/etapa2/clip_bank.npy

Rigor experimental: rodar 3 sementes (42, 1, 2) por configuração.
Total: 3 configs × 3 sementes = 9 treinos.
Critério de checkpoint e early stopping: F1-macro no validation set (paciência 5).
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from face_bias.conditioning import (  # noqa: E402
    CLIPPromptEnsembler,
    CLIPViTWithFiLM,
    wrap_convnext_with_film,
)
from face_bias.fairness.disparity_ratio import disparity_ratio, per_class_f1  # noqa: E402

logger = logging.getLogger("pipelines.05_train_ablation")

FAIRFACE_CLASSES = 7
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# Dataset com sinal MST opcional                                              #
# --------------------------------------------------------------------------- #
class FairFaceMSTDataset(Dataset):
    """FairFace com vetor MST 10-dim opcional (para configs B e C).

    Se `whitening_means` for fornecido (dict race→np.array(10,) calculado
    no treino), z_mst é centralizado por grupo racial: z̃ = z − μ_r.
    Isso remove informação entre grupos (proxy de raça) e preserva apenas
    variação INTRA-grupo de tom de pele — o sinal relevante para o FiLM.
    """

    def __init__(
        self,
        images_root: Path,
        labels_df: pd.DataFrame,
        mst_df: Optional[pd.DataFrame],
        transform: transforms.Compose,
        whitening_means: Optional[dict] = None,
    ):
        self.images_root = Path(images_root)
        self.files = labels_df["file"].tolist()
        self.races = labels_df["race"].tolist()
        # FairFace: 7 raças; converter para índice 0..6
        class_names = sorted(labels_df["race"].unique().tolist())
        self.class_to_idx = {c: i for i, c in enumerate(class_names)}
        self.labels = [self.class_to_idx[r] for r in self.races]
        self.transform = transform
        self.whitening_means: Optional[dict] = whitening_means
        self.mst_lookup: dict[str, np.ndarray] = {}
        if mst_df is not None:
            for _, row in mst_df.iterrows():
                key = row["path"]  # caminho completo evita colisão train/val
                probs = np.array(
                    [row[f"p_{i}"] for i in range(1, 11)], dtype=np.float32
                )
                self.mst_lookup[key] = probs
            n_found = sum(1 for f in self.files if f in self.mst_lookup)
            logger.info(
                "MST lookup: %d/%d imagens com z_mst, %d usarão fallback",
                n_found, len(self.files), len(self.files) - n_found,
            )

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        rel = self.files[idx]
        path = self.images_root / rel
        from PIL import Image
        with Image.open(path) as raw:
            img = raw.convert("RGB")
        x = self.transform(img)
        y = int(self.labels[idx])
        if self.mst_lookup:
            z_raw = self.mst_lookup.get(rel)
            if self.whitening_means is not None:
                # z̃ = z − μ_r  (apenas variação intra-grupo)
                mu = self.whitening_means.get(
                    self.races[idx], np.zeros(10, dtype=np.float32)
                )
                z = (z_raw - mu) if z_raw is not None else np.zeros(10, dtype=np.float32)
            else:
                z = z_raw if z_raw is not None else np.ones(10, dtype=np.float32) / 10.0
            return x, y, torch.from_numpy(z.astype(np.float32))
        return x, y


def compute_whitening_means(
    train_labels_df: pd.DataFrame,
    mst_df: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Calcula média de z_mst por grupo racial usando APENAS o conjunto de treino.

    O resultado é passado para ambos os datasets (treino e validação) para que
    o FiLM condicione em variação intra-grupo (z̃ = z − μ_r), não em
    informação entre grupos (que seria proxy do label de raça).
    """
    p_cols = [f"p_{i}" for i in range(1, 11)]
    merged = (
        train_labels_df[["file", "race"]]
        .rename(columns={"file": "path"})
        .merge(mst_df[["path"] + p_cols], on="path", how="inner")
    )
    means = merged.groupby("race")[p_cols].mean()
    result = {race: means.loc[race].values.astype(np.float32) for race in means.index}
    logger.info(
        "Whitening means computados para %d grupos raciais a partir de %d imagens",
        len(result), len(merged),
    )
    return result


def _eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def _train_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# --------------------------------------------------------------------------- #
# Model builder por configuração                                              #
# --------------------------------------------------------------------------- #
def build_model_for_config(config_id: str, num_classes: int = FAIRFACE_CLASSES) -> nn.Module:
    """A: ConvNeXt-T puro. B: ConvNeXt-T + FiLM(z_mst). C: CLIP ViT-B/16 + FiLM(z_mst)."""
    if config_id == "A":
        bb = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        bb.classifier[-1] = nn.Linear(bb.classifier[-1].in_features, num_classes)
        return bb
    if config_id == "B":
        bb = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        # Remover head original do backbone — nunca é chamado pelo wrapper FiLM
        bb.avgpool = nn.Identity()
        bb.classifier = nn.Identity()
        return wrap_convnext_with_film(bb, cond_dim=10, num_classes=num_classes)
    if config_id == "C":
        return CLIPViTWithFiLM(cond_dim=10, num_classes=num_classes)
    raise ValueError(f"config_id inválido: {config_id!r}. Use A, B ou C.")


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Loop de treino                                                              #
# --------------------------------------------------------------------------- #
EARLY_STOPPING_PATIENCE = 5


def train_one_config(
    config_id: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    max_epochs: int,
    lr_backbone: float,
    lr_head: float,
    weight_decay: float,
    seed: int,
    patience: int = EARLY_STOPPING_PATIENCE,
    clip_ensembler: Optional[CLIPPromptEnsembler] = None,
    head_dropout: float = 0.2,
    label_smoothing: float = 0.1,
    class_weights: Optional[torch.Tensor] = None,
) -> dict:
    _set_seed(seed)
    model = build_model_for_config(config_id)

    # Dropout na cabeça classificadora — regularização para fine-tuning
    # (Yu et al. CVPR 2024: InceptionNeXt usa p=0.5; aqui p=0.2 por dataset menor)
    if head_dropout > 0.0:
        if config_id == "A":
            in_f = model.classifier[-1].in_features
            model.classifier[-1] = nn.Sequential(
                nn.Dropout(p=head_dropout),
                nn.Linear(in_f, FAIRFACE_CLASSES),
            )
        elif config_id in ("B", "C"):
            head = getattr(model, "head", None)
            if isinstance(head, nn.Linear):
                # Config C: head é Linear(512→7) diretamente
                in_f = head.in_features
                out_f = head.out_features
                model.head = nn.Sequential(
                    nn.Dropout(p=head_dropout),
                    nn.Linear(in_f, out_f),
                )
            elif isinstance(head, nn.Sequential):
                # Config B: head é Sequential(AvgPool, Flatten, LayerNorm, Linear)
                # Inserir dropout antes do último Linear
                layers = list(head.children())
                last_linear_idx = max(
                    (i for i, lyr in enumerate(layers) if isinstance(lyr, nn.Linear)),
                    default=None,
                )
                if last_linear_idx is not None:
                    new_layers = (
                        layers[:last_linear_idx]
                        + [nn.Dropout(p=head_dropout)]
                        + layers[last_linear_idx:]
                    )
                    model.head = nn.Sequential(*new_layers)

    model = model.to(device)
    # Class weights — compensa desequilíbrio de classes (Kuznetsova et al. 2020)
    # Label smoothing — Müller, Kornblith & Hinton NeurIPS 2019 (ε=0.1)
    cw = class_weights.to(device) if class_weights is not None else None
    loss_fn = nn.CrossEntropyLoss(weight=cw, label_smoothing=label_smoothing)

    # ------------------------------------------------------------------ #
    # Sanity checks — executados uma única vez no início do treino         #
    # ------------------------------------------------------------------ #
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("SANITY cfg=%s seed=%d total_params=%d", config_id, seed, total_params)
    logger.info(
        "SANITY regularization: weight_decay=%.2e head_dropout=%.2f label_smoothing=%.2f class_weights=%s",
        weight_decay, head_dropout, label_smoothing,
        "yes" if class_weights is not None else "no",
    )

    if config_id in ("B", "C"):
        # 1) FiLM em init-identidade (γ≈1, β≈0)
        assert hasattr(model, "film_layer"), "ERRO: model não tem film_layer"
        is_id = model.film_layer.is_identity_at_init()
        logger.info("SANITY FiLM init-identity=%s (esperado True)", is_id)
        assert is_id, "ERRO: FiLM não iniciou como identidade"

        # 2) Verificar que z_mst flui: batch real com z≠0 → saída difere de z=0
        model.eval()
        with torch.inference_mode():
            sample_batch = next(iter(train_loader))
            x_s, _, z_s = sample_batch
            x_s, z_s = x_s[:4].to(device), z_s[:4].to(device)
            z_zero = torch.zeros_like(z_s)
            out_z    = model(x_s, z=z_s)
            out_zero = model(x_s, z=z_zero)
            diff = (out_z - out_zero).abs().mean().item()
        logger.info(
            "SANITY z_mst flow: |logits(z) - logits(0)|=%.6f "
            "(>0 confirma z chega ao FiLM; =0 no init é esperado, cresce com treino)",
            diff,
        )
        logger.info(
            "SANITY z_mst stats: mean=%.4f std=%.4f min=%.4f max=%.4f",
            z_s.mean().item(), z_s.std().item(), z_s.min().item(), z_s.max().item(),
        )
        model.train()

    if config_id == "A":
        # Head (classifier[-1]) usa lr_head — foi reinicializado aleatoriamente.
        # Backbone usa lr_backbone. Mesmo padrão de B/C para comparação justa.
        head_ids = {id(p) for p in model.classifier[-1].parameters()}
        head_params = [p for p in model.parameters() if id(p) in head_ids]
        backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": lr_backbone},
                {"params": head_params, "lr": lr_head},
            ],
            weight_decay=weight_decay,
        )
    else:
        film_ids = {id(p) for p in model.film_layer.parameters()}
        head_ids = {id(p) for p in model.head.parameters()}
        film_params = [p for p in model.parameters() if id(p) in film_ids]
        head_params = [p for p in model.parameters() if id(p) in head_ids]
        backbone_params = [
            p for p in model.parameters()
            if id(p) not in film_ids and id(p) not in head_ids
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": lr_backbone},
                {"params": film_params, "lr": lr_head},
                {"params": head_params, "lr": lr_head},
            ],
            weight_decay=weight_decay,
        )

    # Cosine annealing com warmup linear nos primeiros 5 % das épocas.
    warmup_epochs = max(1, int(0.05 * max_epochs))
    cosine_epochs = max(1, max_epochs - warmup_epochs)
    scheduler: torch.optim.lr_scheduler.LRScheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs),
            CosineAnnealingLR(optimizer, T_max=cosine_epochs, eta_min=1e-6),
        ],
        milestones=[warmup_epochs],
    )

    def _step(batch, training: bool) -> tuple[float, np.ndarray, np.ndarray]:
        if len(batch) == 3:
            x, y, z = batch
            z = z.to(device, non_blocking=True)
            # Config C: z é z_mst (10-dim) diretamente — sem projeção CLIP-text.
        else:
            x, y = batch
            z = None
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if config_id == "A":
            logits = model(x)
        else:
            logits = model(x, z=z)
        loss = loss_fn(logits, y)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        return float(loss.item()), logits.argmax(-1).detach().cpu().numpy(), y.cpu().numpy()

    history: list[dict] = []
    best_f1 = -1.0
    best_state: Optional[dict] = None
    patience_counter = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_acc, n = 0.0, 0
        for batch in train_loader:
            loss, _, _ = _step(batch, training=True)
            bs = batch[0].size(0)
            train_loss_acc += loss * bs
            n += bs
        train_loss = train_loss_acc / max(n, 1)

        model.eval()
        preds_list, tgts_list, val_loss_acc, n = [], [], 0.0, 0
        with torch.inference_mode():
            for batch in val_loader:
                loss, p, t = _step(batch, training=False)
                bs = batch[0].size(0)
                val_loss_acc += loss * bs
                n += bs
                preds_list.append(p)
                tgts_list.append(t)
        preds = np.concatenate(preds_list)
        tgts = np.concatenate(tgts_list)
        val_loss = val_loss_acc / max(n, 1)
        val_acc = float((preds == tgts).mean())

        # Métricas de fairness calculadas a cada época.
        per_f1 = per_class_f1(tgts, preds, FAIRFACE_CLASSES)
        val_f1_macro = float(np.nanmean(per_f1))
        valid_f1 = per_f1[~np.isnan(per_f1)]
        val_dr = float(valid_f1.min() / valid_f1.max()) if valid_f1.size >= 2 and valid_f1.max() > 0 else float("nan")
        val_worst_f1 = float(np.nanmin(per_f1))

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "val_f1_macro": round(val_f1_macro, 6),
            "val_disparity_ratio": round(val_dr, 6),
            "val_worst_class_f1": round(val_worst_f1, 6),
        })
        logger.info(
            "cfg=%s seed=%d ep=%d train_loss=%.4f val_loss=%.4f "
            "val_acc=%.4f val_f1=%.4f dr=%.4f worst_f1=%.4f",
            config_id, seed, epoch, train_loss, val_loss,
            val_acc, val_f1_macro, val_dr, val_worst_f1,
        )

        scheduler.step()

        # Checkpoint e early stopping por F1-macro.
        if val_f1_macro > best_f1:
            best_f1 = val_f1_macro
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(
                    "Early stopping: cfg=%s seed=%d ep=%d (patience=%d)",
                    config_id, seed, epoch, patience,
                )
                break

    return {"history": history, "best_val_f1_macro": best_f1, "best_state": best_state}


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Etapa 2 — treino ablation A/B/C.")
    p.add_argument("--config-id", choices=["A", "B", "C"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--train-labels", type=Path, required=True)
    p.add_argument("--val-labels", type=Path, required=True)
    p.add_argument("--mst-predictions", type=Path,
                   help="Parquet do pipeline 03 (necessário para B e C).")
    p.add_argument("--clip-cache", type=Path,
                   help="Cache .npy do prompt bank CLIP (Config C).")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-epochs", type=int, default=15)
    p.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE,
                   help="Paciência do early stopping. Use 999 para desativar.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr-backbone", type=float, default=1e-4)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-8,
                   help="Weight decay. Fine-tuning recipe: 1e-8 (Liu et al. CVPR 2022 App. A2).")
    p.add_argument("--head-dropout", type=float, default=0.2,
                   help="Dropout antes do Linear final (Yu et al. CVPR 2024).")
    p.add_argument("--label-smoothing", type=float, default=0.1,
                   help="Label smoothing no CrossEntropyLoss (Müller et al. NeurIPS 2019).")
    p.add_argument("--no-class-weights", action="store_true", default=False,
                   help="Desativar pesos de classe na loss (ativado por padrao).")
    p.add_argument("--use-whitening", action="store_true", default=False,
                   help="Centralizar z_mst por grupo racial (z̃ = z − μ_r). "
                        "Desativado por padrão: usa z_mst bruto por imagem (design original).")
    p.add_argument("--device", default="cuda")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    args = parse_args(argv)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    mst_df = None
    if args.config_id in {"B", "C"}:
        if args.mst_predictions is None or not args.mst_predictions.exists():
            logger.error("Configs B/C exigem --mst-predictions apontando para parquet válido.")
            return 2
        mst_df = pd.read_parquet(args.mst_predictions)

    train_labels = pd.read_csv(args.train_labels)
    val_labels = pd.read_csv(args.val_labels)

    # Whitening opcional (desativado por padrão).
    # Sem whitening: z_mst bruto por imagem — design original, tonalidade real de cada face.
    # Com --use-whitening: z̃ = z − μ_r — só variação intra-grupo (remove proxy de raça).
    whitening_means = None
    if mst_df is not None and args.use_whitening:
        whitening_means = compute_whitening_means(train_labels, mst_df)
    elif mst_df is not None:
        logger.info("Whitening desativado: usando z_mst bruto por imagem (design original).")

    train_ds = FairFaceMSTDataset(args.dataset_root, train_labels, mst_df, _train_transform(), whitening_means)
    val_ds = FairFaceMSTDataset(args.dataset_root, val_labels, mst_df, _eval_transform(), whitening_means)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=torch.cuda.is_available())

    clip_ensembler = None  # Config C agora usa z_mst direto; CLIPPromptEnsembler não é mais necessário.

    # Class weights: w_c = 1/freq_c, normalizado para média=1 (Kuznetsova et al. 2020)
    class_weights_tensor = None
    if not args.no_class_weights:
        class_names = sorted(train_labels["race"].unique().tolist())
        counts = np.array(
            [(train_labels["race"] == c).sum() for c in class_names], dtype=np.float32
        )
        w = 1.0 / counts
        w = w / w.sum() * len(w)  # normalizar: media=1, sem mudar escala da loss
        class_weights_tensor = torch.tensor(w, dtype=torch.float32)
        logger.info(
            "Class weights: %s",
            {c: round(float(ww), 3) for c, ww in zip(class_names, w)},
        )

    args.output.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    result = train_one_config(
        config_id=args.config_id,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        max_epochs=args.max_epochs,
        lr_backbone=args.lr_backbone,
        lr_head=args.lr_head,
        weight_decay=args.weight_decay,
        seed=args.seed,
        patience=args.patience,
        clip_ensembler=clip_ensembler,
        head_dropout=args.head_dropout,
        label_smoothing=args.label_smoothing,
        class_weights=class_weights_tensor,
    )
    elapsed = time.time() - t0

    ckpt = args.output / f"{args.config_id}_seed{args.seed}.pt"
    torch.save({
        "state_dict": result["best_state"],
        "config_id": args.config_id,
        "seed": args.seed,
        "best_val_f1_macro": result["best_val_f1_macro"],
    }, ckpt)
    (args.output / f"{args.config_id}_seed{args.seed}_history.json").write_text(
        json.dumps(result["history"], indent=2), encoding="utf-8"
    )
    logger.info(
        "config=%s seed=%d best_val_f1_macro=%.4f tempo=%.1fs ckpt=%s",
        args.config_id, args.seed, result["best_val_f1_macro"], elapsed, ckpt,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
