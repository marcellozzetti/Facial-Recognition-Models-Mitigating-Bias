"""
06_gradcam_audit.py — GradCAM audit para ablações B5+.

Gera heatmaps GradCAM (Config A/B: ConvNeXt-T Stage 4) ou Activation Norm
(Config C: ViT-B/16 patch tokens) sobre imagens de validação FairFace.
Cataloga cada predição como TP/FP/FN por classe racial com overlay visual
e JSON de metadados por run.

Uso mínimo (Config B):
    python pipelines/06_gradcam_audit.py \\
        --checkpoint outputs/etapa2/ablation_B5_lab_spatial/B5_lab_seed42.pt \\
        --dataset-root data/raw/bucket/fairface-img-margin125 \\
        --val-labels data/raw/fairface/val_labels.csv \\
        --output-dir outputs/gradcam/B5_seed42

Config A: GradCAM em model.features[7] (Stage 4, 7×7×768).
Config B: GradCAM em model.backbone.features[stage] (padrão stage=7).
Config C: Activation norm dos patch tokens do último bloco encoder.

Flags de arquitetura (devem corresponder ao treino do checkpoint):
  --film-stage-index INT   Índice Stage FiLM (padrão=7, B14 usa 5).
  --no-head-ln             Remove LayerNorm do head (B11).
  --use-multiscale         FiLM multi-escala (B4).
  --cond-dim INT           Dimensão do vetor z (padrão=10; B9=11, B16=3).
  --clip-film-block INT    Bloco transformer do FiLM para Config C (padrão=11).

Flags de condicionamento (z_mst durante a inferência GradCAM):
  --mst-predictions PATH   Parquet com colunas path, p_1..p_10.
  --z-mode {raw,lab_spatial,zeros}
      raw:         z_mst bruto do parquet (padrão para Config B).
      lab_spatial: ITA espacial 3-strips (usar para B16 / --cond-dim 3).
      zeros:       z=0 (ablação B1 / sem parquet).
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
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from face_bias.conditioning.injector import (
    CLIPViTWithFiLM,
    FiLMConditionedConvNeXt,
    MultiScaleFiLMConvNeXt,
    wrap_convnext_with_film,
    wrap_convnext_with_multiscale_film,
)

FAIRFACE_CLASSES = 7
FAIRFACE_RACE_CLASSES = [
    "Black",
    "East Asian",
    "Indian",
    "Latino_Hispanic",
    "Middle Eastern",
    "Southeast Asian",
    "White",
]
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Reconstrução do modelo a partir do checkpoint                               #
# --------------------------------------------------------------------------- #

def _build_model(
    config_id: str,
    cond_dim: int = 10,
    film_stage_index: int = 7,
    no_head_ln: bool = False,
    use_multiscale: bool = False,
    clip_film_block: int = 11,
    use_text_conditioning: bool = False,
) -> nn.Module:
    """Reconstrói o modelo SEM pesos pré-treinados (serão carregados do checkpoint)."""
    if config_id == "A":
        bb = convnext_tiny(weights=None)
        bb.classifier[-1] = nn.Linear(bb.classifier[-1].in_features, FAIRFACE_CLASSES)
        return bb
    if config_id == "B":
        bb = convnext_tiny(weights=None)
        bb.avgpool = nn.Identity()
        bb.classifier = nn.Identity()
        if use_multiscale:
            return wrap_convnext_with_multiscale_film(
                bb, cond_dim=cond_dim, num_classes=FAIRFACE_CLASSES, no_head_ln=no_head_ln
            )
        return wrap_convnext_with_film(
            bb,
            cond_dim=cond_dim,
            num_classes=FAIRFACE_CLASSES,
            no_head_ln=no_head_ln,
            film_stage_index=film_stage_index,
        )
    if config_id == "C":
        return CLIPViTWithFiLM(
            cond_dim=cond_dim,
            num_classes=FAIRFACE_CLASSES,
            film_block_index=clip_film_block,
            use_text_conditioning=use_text_conditioning,
        )
    raise ValueError(f"config_id inválido: {config_id!r}. Use A, B ou C.")


def _add_dropout_to_head(model: nn.Module, config_id: str, p: float = 0.2) -> nn.Module:
    """Espelha a inserção de dropout feita durante o treino (necessário para carregar state_dict)."""
    if config_id == "A":
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = nn.Sequential(
            nn.Dropout(p=p),
            nn.Linear(in_f, FAIRFACE_CLASSES),
        )
    elif config_id in ("B", "C"):
        head = getattr(model, "head", None)
        if isinstance(head, nn.Linear):
            in_f = head.in_features
            out_f = head.out_features
            model.head = nn.Sequential(nn.Dropout(p=p), nn.Linear(in_f, out_f))
        elif isinstance(head, nn.Sequential):
            layers = list(head.children())
            last_lin = max(
                (i for i, lyr in enumerate(layers) if isinstance(lyr, nn.Linear)),
                default=None,
            )
            if last_lin is not None:
                new_layers = layers[:last_lin] + [nn.Dropout(p=p)] + layers[last_lin:]
                model.head = nn.Sequential(*new_layers)
    return model


def load_model_from_checkpoint(
    ckpt_path: Path,
    config_id: str,
    cond_dim: int = 10,
    film_stage_index: int = 7,
    no_head_ln: bool = False,
    use_multiscale: bool = False,
    clip_film_block: int = 11,
    use_text_conditioning: bool = False,
    head_dropout: float = 0.2,
    device: torch.device = torch.device("cpu"),
) -> tuple[nn.Module, dict]:
    """Carrega checkpoint e retorna (model, ckpt_meta)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt["state_dict"]

    model = _build_model(
        config_id=config_id,
        cond_dim=cond_dim,
        film_stage_index=film_stage_index,
        no_head_ln=no_head_ln,
        use_multiscale=use_multiscale,
        clip_film_block=clip_film_block,
        use_text_conditioning=use_text_conditioning,
    )
    if head_dropout > 0.0:
        model = _add_dropout_to_head(model, config_id, p=head_dropout)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        logger.warning("Pesos ausentes no checkpoint: %s", missing)
    if unexpected:
        logger.warning("Pesos inesperados no checkpoint: %s", unexpected)

    model.eval().to(device)
    logger.info(
        "Checkpoint carregado: config=%s seed=%s best_f1=%.4f epoch=%d",
        ckpt.get("config_id", "?"),
        ckpt.get("seed", "?"),
        ckpt.get("best_val_f1_macro", float("nan")),
        ckpt.get("best_epoch", -1),
    )
    return model, ckpt


# --------------------------------------------------------------------------- #
# GradCAM (Config A/B — ConvNeXt-T)                                           #
# --------------------------------------------------------------------------- #

class _GradCAMExtractor:
    """GradCAM via hooks num único módulo alvo (feature map 2-D)."""

    def __init__(self, target_layer: nn.Module):
        self._layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

    def __call__(
        self,
        model: nn.Module,
        x: torch.Tensor,
        z: Optional[torch.Tensor],
        target_cls: int,
    ) -> np.ndarray:
        """Retorna heatmap GradCAM normalizado [0,1] no tamanho de x."""
        H, W = x.shape[-2], x.shape[-1]

        h_fwd = self._layer.register_forward_hook(self._fwd_hook)
        h_bwd = self._layer.register_full_backward_hook(self._bwd_hook)
        try:
            x_in = x.detach().requires_grad_(False)
            if z is not None and hasattr(model, "film_layer"):
                logits = model(x_in, z=z)
            else:
                logits = model(x_in)
            model.zero_grad()
            logits[0, target_cls].backward()
        finally:
            h_fwd.remove()
            h_bwd.remove()

        if self._activations is None or self._gradients is None:
            return np.zeros((H, W), dtype=np.float32)

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))  # (1, 1, h, w)
        cam = F.interpolate(cam, size=(H, W), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().float().numpy()

        lo, hi = cam.min(), cam.max()
        return ((cam - lo) / (hi - lo + 1e-8)).astype(np.float32)

    def _fwd_hook(self, module, inp, output):
        self._activations = output.detach()

    def _bwd_hook(self, module, grad_inp, grad_out):
        self._gradients = grad_out[0].detach()


def _get_gradcam_target_layer(model: nn.Module, config_id: str, film_stage_index: int) -> nn.Module:
    """Retorna o módulo alvo: Stage 4 (features[7]) do ConvNeXt-T."""
    if isinstance(model, (FiLMConditionedConvNeXt, MultiScaleFiLMConvNeXt)):
        return model.backbone.features[film_stage_index]
    # Config A: ConvNeXt-T puro
    return model.features[film_stage_index]


# --------------------------------------------------------------------------- #
# Activation Norm (Config C — ViT-B/16)                                       #
# --------------------------------------------------------------------------- #

def _vit_activation_norm(
    model: CLIPViTWithFiLM,
    x: torch.Tensor,
    z: Optional[torch.Tensor],
) -> np.ndarray:
    """
    Saliência dos patch tokens: norma L2 da saída do último bloco encoder.
    Retorna heatmap normalizado [0,1] no tamanho de x.
    """
    H, W = x.shape[-2], x.shape[-1]
    patch_acts: list[torch.Tensor] = []

    def _hook(module, inp, output):
        h = output[0] if isinstance(output, tuple) else output
        patch_acts.append(h.detach())

    handle = model.encoder.layers[-1].register_forward_hook(_hook)
    try:
        with torch.no_grad():
            if z is not None:
                model(x.detach(), z=z)
            else:
                model(x.detach())
    finally:
        handle.remove()

    if not patch_acts:
        return np.zeros((H, W), dtype=np.float32)

    acts = patch_acts[0]          # (B, 197, 768)
    patch_norms = acts[0, 1:, :].norm(dim=-1).cpu().float()  # (196,)
    n = patch_norms.shape[0]
    s = int(round(n ** 0.5))      # 14 para ViT-B/16 (14×14=196)
    cam = patch_norms.reshape(s, s).numpy()
    cam_t = torch.from_numpy(cam).unsqueeze(0).unsqueeze(0)
    cam_t = F.interpolate(cam_t, size=(H, W), mode="bilinear", align_corners=False)
    cam = cam_t.squeeze().numpy()
    lo, hi = cam.min(), cam.max()
    return ((cam - lo) / (hi - lo + 1e-8)).astype(np.float32)


# --------------------------------------------------------------------------- #
# Visualização: overlay heatmap sobre imagem original                          #
# --------------------------------------------------------------------------- #

def _heatmap_overlay(img_pil: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Sobrepõe heatmap colorido (jet) sobre a imagem original."""
    img_arr = np.asarray(img_pil.resize((IMAGE_SIZE, IMAGE_SIZE))).astype(np.float32)

    # Colormap jet: aplica manualmente sem matplotlib
    cam_uint8 = (cam * 255).clip(0, 255).astype(np.uint8)
    # Jet: azul→ciano→verde→amarelo→vermelho
    r = np.interp(cam_uint8, [0, 64, 128, 192, 255], [0, 0, 0, 255, 255]).astype(np.float32)
    g = np.interp(cam_uint8, [0, 64, 128, 192, 255], [0, 255, 255, 255, 0]).astype(np.float32)
    b = np.interp(cam_uint8, [0, 64, 128, 192, 255], [128, 255, 0, 0, 0]).astype(np.float32)
    heat = np.stack([r, g, b], axis=-1)

    blended = (1.0 - alpha) * img_arr + alpha * heat
    return Image.fromarray(blended.clip(0, 255).astype(np.uint8))


# --------------------------------------------------------------------------- #
# z_mst / condicionante por imagem                                             #
# --------------------------------------------------------------------------- #

def _build_mst_lookup(parquet_path: Path) -> dict[str, np.ndarray]:
    df = pd.read_parquet(parquet_path)
    lookup: dict[str, np.ndarray] = {}
    for _, row in df.iterrows():
        probs = np.array([row[f"p_{i}"] for i in range(1, 11)], dtype=np.float32)
        lookup[str(row["path"])] = probs
    return lookup


def _compute_lab_spatial_ita(img_pil: Image.Image) -> np.ndarray:
    """ITA em 3 strips horizontais → vetor 3-dim (reproduz pipeline de treino)."""
    img = np.asarray(img_pil, dtype=np.float32) / 255.0
    h = img.shape[0]
    strips = [img[: h // 3], img[h // 3 : 2 * h // 3], img[2 * h // 3 :]]
    _d3 = (6.0 / 29.0) ** 3

    def _f(t: np.ndarray, ref: float) -> np.ndarray:
        tn = t / ref
        return np.where(tn > _d3, np.cbrt(tn), tn / (3.0 * (6.0 / 29.0) ** 2) + 4.0 / 29.0)

    itas = []
    for s in strips:
        s_lin = np.where(s > 0.04045, ((s + 0.055) / 1.055) ** 2.4, s / 12.92)
        Y = 0.2126 * s_lin[:, :, 0] + 0.7152 * s_lin[:, :, 1] + 0.0722 * s_lin[:, :, 2]
        Z = 0.0193 * s_lin[:, :, 0] + 0.1192 * s_lin[:, :, 1] + 0.9505 * s_lin[:, :, 2]
        L = (116.0 * _f(Y, 1.0) - 16.0).mean()
        b = (200.0 * (_f(Y, 1.0) - _f(Z, 1.0888))).mean()
        ita = float(np.degrees(np.arctan2(L - 50.0, b))) if abs(b) > 1e-6 else 0.0
        itas.append(ita)
    return np.array(itas, dtype=np.float32)


def _get_z(
    img_pil: Image.Image,
    file_key: str,
    z_mode: str,
    cond_dim: int,
    mst_lookup: dict[str, np.ndarray],
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Retorna vetor de condicionamento z para uma imagem."""
    if z_mode == "zeros":
        return torch.zeros(1, cond_dim, device=device)
    if z_mode == "lab_spatial":
        z_arr = _compute_lab_spatial_ita(img_pil)
        return torch.from_numpy(z_arr).unsqueeze(0).to(device)
    # z_mode == "raw": z_mst bruto do parquet
    z_arr = mst_lookup.get(file_key)
    if z_arr is None:
        logger.debug("MST ausente para %s — usando zeros.", file_key)
        return torch.zeros(1, cond_dim, device=device)
    return torch.from_numpy(z_arr).unsqueeze(0).to(device)


# --------------------------------------------------------------------------- #
# Avaliação e catalogação TP/FP/FN                                             #
# --------------------------------------------------------------------------- #

def _eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def run_audit(
    model: nn.Module,
    config_id: str,
    val_labels: pd.DataFrame,
    dataset_root: Path,
    output_dir: Path,
    mst_lookup: dict[str, np.ndarray],
    z_mode: str,
    cond_dim: int,
    film_stage_index: int,
    n_samples: int,
    seed: int,
    ckpt_meta: dict,
    device: torch.device,
) -> dict:
    """
    Itera sobre a validação, computa heatmaps e salva amostras catalogadas.
    Retorna dicionário de métricas e caminhos de saída.
    """
    rng = np.random.default_rng(seed)
    transform = _eval_transform()

    # Mapeamento classe → índice (mesma lógica do FairFaceMSTDataset)
    class_names = sorted(val_labels["race"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    # GradCAM ou Activation Norm
    if config_id in ("A", "B"):
        target_layer = _get_gradcam_target_layer(model, config_id, film_stage_index)
        extractor = _GradCAMExtractor(target_layer)
    else:
        extractor = None  # Config C usa _vit_activation_norm

    # Catalogar por classe: listas de (file, outcome)
    per_class_pool: dict[int, dict[str, list[str]]] = {
        i: {"TP": [], "FP": [], "FN": []}
        for i in range(len(class_names))
    }

    n_total = len(val_labels)
    logger.info("Inferência em %d imagens de validação…", n_total)

    for idx_row, row in val_labels.iterrows():
        file_key = row["file"]
        img_path = dataset_root / file_key
        y_true = class_to_idx[row["race"]]

        try:
            with Image.open(img_path) as raw:
                img_pil = raw.convert("RGB")
        except (OSError, FileNotFoundError):
            logger.debug("Imagem não encontrada: %s", img_path)
            continue

        x = transform(img_pil).unsqueeze(0).to(device)
        z = _get_z(img_pil, file_key, z_mode, cond_dim, mst_lookup, device)

        with torch.no_grad():
            if z is not None and hasattr(model, "film_layer"):
                logits = model(x, z=z)
            else:
                logits = model(x)
        y_pred = int(logits.argmax(dim=1).item())

        if y_pred == y_true:
            per_class_pool[y_true]["TP"].append(file_key)
        else:
            per_class_pool[y_true]["FN"].append(file_key)
            per_class_pool[y_pred]["FP"].append(file_key)

    # Amostrar e gerar heatmaps
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    total_saved = 0

    for cls_idx, outcomes in per_class_pool.items():
        cls_name = idx_to_class[cls_idx]
        for outcome, files in outcomes.items():
            if not files:
                continue
            chosen = rng.choice(
                files,
                size=min(n_samples, len(files)),
                replace=False,
            ).tolist()

            out_subdir = output_dir / cls_name / outcome
            out_subdir.mkdir(parents=True, exist_ok=True)

            for file_key in chosen:
                img_path = dataset_root / file_key
                try:
                    with Image.open(img_path) as raw:
                        img_pil = raw.convert("RGB")
                except (OSError, FileNotFoundError):
                    continue

                x = transform(img_pil).unsqueeze(0).to(device)
                z = _get_z(img_pil, file_key, z_mode, cond_dim, mst_lookup, device)

                # Recalcula predição (confirma)
                with torch.no_grad():
                    if z is not None and hasattr(model, "film_layer"):
                        logits = model(x, z=z)
                    else:
                        logits = model(x)
                y_pred = int(logits.argmax(dim=1).item())
                probs = F.softmax(logits, dim=1).squeeze().cpu().tolist()

                # Heatmap
                if config_id in ("A", "B"):
                    z_cam = z if hasattr(model, "film_layer") else None
                    cam = extractor(model, x, z_cam, target_cls=cls_idx)
                else:
                    assert isinstance(model, CLIPViTWithFiLM)
                    cam = _vit_activation_norm(model, x, z)

                # Overlay
                img_pil_resized = img_pil.resize((IMAGE_SIZE, IMAGE_SIZE))
                overlay = _heatmap_overlay(img_pil_resized, cam)

                # Salva overlay e original lado a lado
                combined = Image.new("RGB", (IMAGE_SIZE * 2, IMAGE_SIZE))
                combined.paste(img_pil_resized, (0, 0))
                combined.paste(overlay, (IMAGE_SIZE, 0))
                stem = Path(file_key).stem
                out_png = out_subdir / f"{stem}.png"
                combined.save(out_png)

                record = {
                    "file": file_key,
                    "class_true": cls_name,
                    "class_pred": idx_to_class[y_pred],
                    "outcome": outcome,
                    "probs": {idx_to_class[i]: round(p, 4) for i, p in enumerate(probs)},
                    "gradcam_max": float(cam.max()),
                    "gradcam_mean": float(cam.mean()),
                    "saved_to": str(out_png.relative_to(output_dir)),
                }
                manifest.append(record)
                total_saved += 1

    logger.info("Heatmaps salvos: %d imagens em %s", total_saved, output_dir)

    # Métricas por classe
    per_class_metrics: dict[str, dict] = {}
    for cls_idx, outcomes in per_class_pool.items():
        cls_name = idx_to_class[cls_idx]
        tp = len(outcomes["TP"])
        fp = len(outcomes["FP"])
        fn = len(outcomes["FN"])
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        per_class_metrics[cls_name] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }

    summary = {
        "checkpoint": str(ckpt_meta.get("checkpoint", "?")),
        "config_id": config_id,
        "seed": ckpt_meta.get("seed"),
        "run_tag": ckpt_meta.get("run_tag"),
        "best_val_f1_macro": ckpt_meta.get("best_val_f1_macro"),
        "best_epoch": ckpt_meta.get("best_epoch"),
        "z_mode": z_mode,
        "film_stage_index": film_stage_index,
        "n_samples_per_class_outcome": n_samples,
        "total_heatmaps_saved": total_saved,
        "per_class": per_class_metrics,
        "manifest": manifest,
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Manifesto salvo: %s", manifest_path)
    return summary


# --------------------------------------------------------------------------- #
# CLI                                                                           #
# --------------------------------------------------------------------------- #

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="GradCAM audit sobre checkpoints de ablação FairFace.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Checkpoint / modelo
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="Caminho para o .pt do checkpoint (ex: outputs/etapa2/.../B5_seed42.pt)")
    p.add_argument("--config-id", choices=["A", "B", "C"], default=None,
                   help="Config A/B/C. Auto-detectado do checkpoint se omitido.")

    # Dataset
    p.add_argument("--dataset-root", type=Path, required=True,
                   help="Raiz das imagens FairFace (ex: data/raw/bucket/fairface-img-margin125)")
    p.add_argument("--val-labels", type=Path, required=True,
                   help="CSV de validação FairFace com colunas file, race.")
    p.add_argument("--mst-predictions", type=Path, default=None,
                   help="Parquet com z_mst (colunas path, p_1..p_10).")

    # Output
    p.add_argument("--output-dir", type=Path, required=True,
                   help="Diretório de saída para heatmaps e manifesto.")

    # Arquitetura (devem espelhar as flags usadas no treino)
    p.add_argument("--film-stage-index", type=int, default=7,
                   help="Índice Stage FiLM ConvNeXt-T (padrão=7 Stage 4). B14 usa 5.")
    p.add_argument("--no-head-ln", action="store_true",
                   help="Remove LayerNorm do head (B11).")
    p.add_argument("--use-multiscale", action="store_true",
                   help="FiLM multi-escala estágios 2+3+4 (B4).")
    p.add_argument("--cond-dim", type=int, default=10,
                   help="Dimensão do vetor z (10 padrão; B9=11, B16=3).")
    p.add_argument("--clip-film-block", type=int, default=11,
                   help="Bloco transformer FiLM para Config C (C1=11, C2=5).")
    p.add_argument("--use-text-conditioning", action="store_true",
                   help="Sinaliza Config C3 (z vem do CLIP text encoder, cond_dim=512).")
    p.add_argument("--head-dropout", type=float, default=0.2,
                   help="Dropout do head (p=0.2 no treino padrão).")

    # Condicionamento z durante inferência
    p.add_argument("--z-mode", choices=["raw", "lab_spatial", "zeros"], default="raw",
                   help="Modo do vetor z na inferência GradCAM.")

    # Amostragem
    p.add_argument("--n-samples", type=int, default=10,
                   help="Número de imagens a salvar por classe×outcome (TP/FP/FN).")
    p.add_argument("--seed", type=int, default=42,
                   help="Semente para amostragem de imagens.")

    return p.parse_args()


def main() -> int:
    args = _parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # Auto-detectar config_id do checkpoint quando não fornecido
    config_id = args.config_id
    if config_id is None:
        ckpt_peek = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        config_id = ckpt_peek.get("config_id", "B")
        logger.info("config_id auto-detectado: %s", config_id)
        del ckpt_peek

    model, ckpt_meta = load_model_from_checkpoint(
        ckpt_path=args.checkpoint,
        config_id=config_id,
        cond_dim=args.cond_dim,
        film_stage_index=args.film_stage_index,
        no_head_ln=args.no_head_ln,
        use_multiscale=args.use_multiscale,
        clip_film_block=args.clip_film_block,
        use_text_conditioning=args.use_text_conditioning,
        head_dropout=args.head_dropout,
        device=device,
    )

    # Carrega labels de validação
    val_labels = pd.read_csv(args.val_labels)

    # Carrega MST lookup (se disponível)
    mst_lookup: dict[str, np.ndarray] = {}
    if args.mst_predictions is not None:
        mst_lookup = _build_mst_lookup(args.mst_predictions)
        logger.info("MST lookup carregado: %d entradas", len(mst_lookup))
    elif args.z_mode == "raw":
        logger.warning(
            "--z-mode=raw mas --mst-predictions não fornecido. z=zeros será usado."
        )

    summary = run_audit(
        model=model,
        config_id=config_id,
        val_labels=val_labels,
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        mst_lookup=mst_lookup,
        z_mode=args.z_mode,
        cond_dim=args.cond_dim,
        film_stage_index=args.film_stage_index,
        n_samples=args.n_samples,
        seed=args.seed,
        ckpt_meta=ckpt_meta,
        device=device,
    )

    # Log por classe
    logger.info("=== Métricas por classe ===")
    for cls_name, m in summary["per_class"].items():
        logger.info(
            "  %-20s  F1=%.4f  P=%.4f  R=%.4f  (TP=%d FP=%d FN=%d)",
            cls_name, m["f1"], m["precision"], m["recall"],
            m["tp"], m["fp"], m["fn"],
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
