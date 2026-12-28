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
import torch.nn.functional as F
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
    MultiScaleFiLMConvNeXt,
    SigLIPWithFiLM,
    wrap_convnext_with_film,
    wrap_convnext_with_multiscale_film,
)
from face_bias.fairness.disparity_ratio import disparity_ratio, per_class_f1  # noqa: E402

logger = logging.getLogger("pipelines.05_train_ablation")

FAIRFACE_CLASSES = 7
FAIRFACE_RACE_CLASSES = ["Black", "East Asian", "Indian", "Latino_Hispanic", "Middle Eastern", "Southeast Asian", "White"]
IMAGE_SIZE = 224


class FocalLoss(nn.Module):
    """Focal Loss (Lin et al., ICCV 2017) com class weights e label smoothing.

    FL(p_t) = -(1 - p_t)^γ · CE(x, y).  γ=2 down-pesa exemplos fáceis,
    forçando o modelo a focar nos difíceis (provável minoria racial).
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self._ce = nn.CrossEntropyLoss(
            weight=weight, label_smoothing=label_smoothing, reduction="none"
        )

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = self._ce(input, target)
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()


# --------------------------------------------------------------------------- #
# B9 — ITA (Individual Typology Angle) helper                                 #
# --------------------------------------------------------------------------- #
def _compute_ita(img_pil) -> float:
    """ITA = arctan2(L*_mean − 50, b*_mean) em graus.

    Range típico pele humana: 10° (muito escuro) a 70° (muito claro).
    Referência: Del Bino et al. (2006), Ly et al. (2020).
    """
    img = np.asarray(img_pil, dtype=np.float32) / 255.0
    # sRGB → linear (IEC 61966-2-1)
    img_lin = np.where(img > 0.04045, ((img + 0.055) / 1.055) ** 2.4, img / 12.92)
    # linear RGB → CIE XYZ D65
    Y = 0.2126 * img_lin[:, :, 0] + 0.7152 * img_lin[:, :, 1] + 0.0722 * img_lin[:, :, 2]
    Z = 0.0193 * img_lin[:, :, 0] + 0.1192 * img_lin[:, :, 1] + 0.9505 * img_lin[:, :, 2]
    # XYZ → CIELAB (D65: Yn=1, Zn=1.0888)
    _d3 = (6.0 / 29.0) ** 3

    def _f(t: np.ndarray, ref: float) -> np.ndarray:
        tn = t / ref
        return np.where(tn > _d3, np.cbrt(tn), tn / (3.0 * (6.0 / 29.0) ** 2) + 4.0 / 29.0)

    Lstar = (116.0 * _f(Y, 1.0) - 16.0).mean()
    bstar = (200.0 * (_f(Y, 1.0) - _f(Z, 1.0888))).mean()
    if abs(bstar) < 1e-6:
        return 0.0
    return float(np.degrees(np.arctan2(Lstar - 50.0, bstar)))


# --------------------------------------------------------------------------- #
# B16 — ITA espacial: 3 strips horizontais do rosto → 3-dim condicionante     #
# --------------------------------------------------------------------------- #
def _compute_lab_spatial_ita(img_pil) -> np.ndarray:
    """ITA calculado em 3 strips horizontais (top/mid/bot) → vetor 3-dim.

    Hipótese: variação de ITA ao longo do eixo vertical do rosto discrimina
    East Asian vs Southeast Asian melhor que ITA global (B9).
    """
    img = np.asarray(img_pil, dtype=np.float32) / 255.0
    h = img.shape[0]
    strips = [img[:h // 3], img[h // 3: 2 * h // 3], img[2 * h // 3:]]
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


def compute_lab_spatial_norm_params(
    train_labels_df: "pd.DataFrame",
    images_root: "Path",
    sample_n: int = 2000,
    seed: int = 42,
) -> "tuple[np.ndarray, np.ndarray]":
    """Estima mu e sigma do ITA espacial 3-dim no conjunto de treino."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(train_labels_df), min(sample_n, len(train_labels_df)), replace=False)
    vals = []
    from PIL import Image as _PIL_Image
    for i in idx:
        path = images_root / train_labels_df.iloc[i]["file"]
        with _PIL_Image.open(path) as im:
            vals.append(_compute_lab_spatial_ita(im.convert("RGB")))
    vals_arr = np.array(vals, dtype=np.float32)
    return vals_arr.mean(axis=0), vals_arr.std(axis=0)


# --------------------------------------------------------------------------- #
# B8 — Group DRO loss (Sagawa et al. ICLR 2020)                               #
# --------------------------------------------------------------------------- #
class GroupDROLoss(nn.Module):
    """Minimiza a perda do PIOR grupo fotométrico por iteração.

    Grupos definidos por bins quantile do score MST — sem labels raciais.
    q_g ← q_g · exp(η · L_g) normalizado (EMA sobre os grupos).
    """

    def __init__(
        self,
        n_groups: int,
        eta: float = 0.01,
        label_smoothing: float = 0.0,
        weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.n_groups = n_groups
        self.eta = eta
        self._ce = nn.CrossEntropyLoss(
            weight=weight, label_smoothing=label_smoothing, reduction="none"
        )
        self.register_buffer("q", torch.ones(n_groups) / n_groups)

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        group_ids: torch.Tensor,
    ) -> torch.Tensor:
        loss_per = self._ce(logits, labels)                             # (N,)
        group_losses = torch.zeros(self.n_groups, device=logits.device)
        for g in range(self.n_groups):
            mask = group_ids == g
            if mask.sum() > 0:
                group_losses[g] = loss_per[mask].mean()
        with torch.no_grad():
            self.q = self.q * torch.exp(self.eta * group_losses.detach())
            self.q = self.q / self.q.sum()
        return (self.q.detach() * group_losses).sum()


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# Dataset com sinal MST opcional                                              #
# --------------------------------------------------------------------------- #
class FairFaceMSTDataset(Dataset):
    """FairFace com vetor MST 10-dim opcional (para configs B e C).

    Modos de normalização do z_mst (mutuamente exclusivos):
      - raw           : z bruto (softmax), sem normalização
      - whitening     : z̃ = z − μ_r  (subtrai média por grupo racial — requer labels) [B3]
      - global_norm   : z̃ = (z − μ) / σ  (Z-score global, SEM informação racial)     [B2]
      - kmeans_norm   : z̃ = z − μ_cluster  (k-means no espaço z, SEM labels raciais) [B4]
      - quantile_norm : z̃ = z − μ_bin(mst_score)  (quantis do score MST)             [B5]
    """

    def __init__(
        self,
        images_root: Path,
        labels_df: pd.DataFrame,
        mst_df: Optional[pd.DataFrame],
        transform: transforms.Compose,
        whitening_means: Optional[dict] = None,
        global_norm_params: Optional[tuple] = None,
        kmeans_norm_params: Optional[tuple] = None,
        quantile_norm_params: Optional[tuple] = None,
        ita_norm_params: Optional[tuple] = None,
        groupdro_bins: bool = False,
        lab_spatial_norm_params: Optional[tuple] = None,
        mtcnn_df: Optional[pd.DataFrame] = None,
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
        self.global_norm_params: Optional[tuple] = global_norm_params  # (mu, sigma) arrays shape (10,)
        self.kmeans_norm_params: Optional[tuple] = kmeans_norm_params  # (kmeans_model, cluster_means)
        self.quantile_norm_params: Optional[tuple] = quantile_norm_params  # (bin_edges, bin_means)
        self.ita_norm_params: Optional[tuple] = ita_norm_params          # (ita_mean, ita_std)
        self.groupdro_bins: bool = groupdro_bins
        self.lab_spatial_norm_params: Optional[tuple] = lab_spatial_norm_params  # (mu 3-dim, sigma 3-dim)
        # MTCNN bboxes (Model Guidance) — optional
        # dict: file_path → (x1, y1, x2, y2, detected) com coordenadas 224×224
        self.mtcnn_lookup: dict[str, tuple] = {}
        if mtcnn_df is not None:
            for _, row in mtcnn_df.iterrows():
                self.mtcnn_lookup[row["path"]] = (
                    int(row["x1"]), int(row["y1"]),
                    int(row["x2"]), int(row["y2"]),
                    bool(row["detected"]),
                )
            n_det = sum(1 for v in self.mtcnn_lookup.values() if v[4])
            logger.info(
                "MTCNN bboxes: %d/%d imagens com face detectada (%.1f%%)",
                n_det, len(self.mtcnn_lookup),
                100.0 * n_det / max(len(self.mtcnn_lookup), 1),
            )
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
        # B16: ITA espacial 3-strips substitui z_mst completamente
        if self.lab_spatial_norm_params is not None:
            z_raw_spatial = _compute_lab_spatial_ita(img)
            mu_sp, sigma_sp = self.lab_spatial_norm_params
            z_sp = ((z_raw_spatial - mu_sp) / np.maximum(sigma_sp, 1e-6)).astype(np.float32)
            return x, y, torch.from_numpy(z_sp)
        if self.mst_lookup:
            z_raw = self.mst_lookup.get(rel)
            bin_idx_dro = 0  # default para GroupDRO quando outro modo está ativo
            if self.quantile_norm_params is not None:
                # B5: z̃ = z − μ_bin  (bin pelo score MST escalar, sem labels raciais)
                bin_edges, bin_means = self.quantile_norm_params
                if z_raw is not None:
                    mst_score = float(np.dot(z_raw, np.arange(1, 11, dtype=np.float32)))
                    bin_idx_dro = int(np.searchsorted(bin_edges[1:-1], mst_score))
                    bin_idx_dro = max(0, min(len(bin_means) - 1, bin_idx_dro))
                    z = (z_raw - bin_means[bin_idx_dro]).astype(np.float32)
                else:
                    z = np.zeros(10, dtype=np.float32)
            elif self.kmeans_norm_params is not None:
                # B4: z̃ = z − μ_cluster  (k-means no espaço z, sem labels raciais)
                km, cluster_means = self.kmeans_norm_params
                if z_raw is not None:
                    cluster_id = int(km.predict(z_raw.reshape(1, -1))[0])
                    z = (z_raw - cluster_means[cluster_id]).astype(np.float32)
                else:
                    z = np.zeros(10, dtype=np.float32)
            elif self.global_norm_params is not None:
                # B2: z̃ = (z − μ) / σ  — Z-score global, sem informação racial
                mu, sigma = self.global_norm_params
                z = (z_raw - mu) / sigma if z_raw is not None else np.zeros(10, dtype=np.float32)
            elif self.whitening_means is not None:
                # B3: z̃ = z − μ_r  (apenas variação intra-grupo, requer label racial)
                mu = self.whitening_means.get(
                    self.races[idx], np.zeros(10, dtype=np.float32)
                )
                z = (z_raw - mu) if z_raw is not None else np.zeros(10, dtype=np.float32)
            else:
                z = z_raw if z_raw is not None else np.ones(10, dtype=np.float32) / 10.0

            # B9: ITA extension — appenda ITA normalizado ao z̃ (cond_dim +1)
            if self.ita_norm_params is not None:
                ita_raw = _compute_ita(img)
                ita_mean, ita_std = self.ita_norm_params
                ita_norm = np.array([(ita_raw - ita_mean) / max(ita_std, 1e-6)], dtype=np.float32)
                z = np.concatenate([z, ita_norm])

            z_tensor = torch.from_numpy(z.astype(np.float32))
            # B8: GroupDRO — retorna bin_idx como 4ª saída (apenas com quantile_norm)
            if self.groupdro_bins and self.quantile_norm_params is not None:
                result = (x, y, z_tensor, torch.tensor(bin_idx_dro, dtype=torch.long))
            else:
                result = (x, y, z_tensor)
            if self.mtcnn_lookup:
                result = result + (self._make_face_mask(rel),)
            return result
        result = (x, y)
        if self.mtcnn_lookup:
            result = result + (self._make_face_mask(rel),)
        return result

    def _make_face_mask(self, rel_path: str) -> torch.Tensor:
        """Face binary mask (1, 224, 224): 1 dentro do bbox MTCNN, 0 fora.
        Se face não detectada, retorna all-ones (sem penalizar nenhuma região)."""
        mask = torch.ones(1, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
        bbox = self.mtcnn_lookup.get(rel_path)
        if bbox is not None and bbox[4]:  # detected=True
            x1, y1, x2, y2, _ = bbox
            x1 = max(0, min(x1, IMAGE_SIZE))
            y1 = max(0, min(y1, IMAGE_SIZE))
            x2 = max(0, min(x2, IMAGE_SIZE))
            y2 = max(0, min(y2, IMAGE_SIZE))
            # 0 outside face, 1 inside — initializar com zeros e marcar bbox
            mask.zero_()
            mask[:, y1:y2, x1:x2] = 1.0
        return mask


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


def compute_global_norm_params(
    train_labels_df: pd.DataFrame,
    mst_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Z-score global: média e desvio padrão de z_mst sobre TODO o conjunto de treino.

    SEM segregação por grupo racial — normaliza pela distribuição global de tons de
    pele do FairFace. O FiLM condicionará em 'quão diferente desta imagem é o tom
    médio do dataset', de forma completamente independente do label de raça.

    Retorna (mu, sigma), ambos shape (10,), calculados APENAS no treino.
    sigma é clipado em 1e-6 para evitar divisão por zero.
    """
    p_cols = [f"p_{i}" for i in range(1, 11)]
    merged = (
        train_labels_df[["file"]]
        .rename(columns={"file": "path"})
        .merge(mst_df[["path"] + p_cols], on="path", how="inner")
    )
    mu = merged[p_cols].mean().values.astype(np.float32)
    sigma = merged[p_cols].std().values.astype(np.float32)
    sigma = np.clip(sigma, 1e-6, None)
    logger.info(
        "Global norm params: mu=[%s] sigma=[%s] (N=%d imagens, sem grupos raciais)",
        ", ".join(f"{v:.4f}" for v in mu),
        ", ".join(f"{v:.4f}" for v in sigma),
        len(merged),
    )
    return mu, sigma


def compute_kmeans_norm_params(
    train_labels_df: pd.DataFrame,
    mst_df: pd.DataFrame,
    k: int = 7,
) -> tuple:
    """K-means whitening: agrupa imagens por similaridade de tom (sem labels raciais).

    Ajusta k-means no espaço z_mst do conjunto de treino. Para cada cluster,
    calcula μ_cluster. Em inferência, z̃ = z − μ_cluster(imagem), onde o cluster
    é determinado pelo vizinho mais próximo no espaço z — sem nenhum label racial.

    Retorna (kmeans_model, cluster_means):
      - kmeans_model  : sklearn KMeans ajustado (usado em predict() no __getitem__)
      - cluster_means : np.ndarray shape (k, 10)
    """
    from sklearn.cluster import KMeans

    p_cols = [f"p_{i}" for i in range(1, 11)]
    merged = (
        train_labels_df[["file"]]
        .rename(columns={"file": "path"})
        .merge(mst_df[["path"] + p_cols], on="path", how="inner")
    )
    Z = merged[p_cols].values.astype(np.float32)

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(Z)

    cluster_means = np.zeros((k, 10), dtype=np.float32)
    for c in range(k):
        mask = labels == c
        cluster_means[c] = Z[mask].mean(axis=0)
        wt = float(np.dot(cluster_means[c], np.arange(1, 11)))
        logger.info(
            "KMeans cluster %d: n=%d tom_medio=%.2f mu=[%s]",
            c, int(mask.sum()), wt,
            ", ".join(f"{v:.3f}" for v in cluster_means[c]),
        )

    logger.info(
        "K-means whitening: k=%d clusters ajustados sobre %d imagens (sem labels raciais)",
        k, len(Z),
    )
    return km, cluster_means


def compute_quantile_norm_params(
    train_labels_df: pd.DataFrame,
    mst_df: pd.DataFrame,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """B5 — normalização por quantil do score MST. SEM labels raciais.

    Agrupa imagens pelo valor esperado de tom de pele
    E[MST] = Σ p_i·i (1-based) em n_bins quantis uniformes.
    Para cada bin, calcula μ_bin = média do vetor z_mst no bin.
    Em inferência: z̃ = z_mst − μ_{bin(imagem)}.

    Diferença de B3: agrupamento é pelo próprio sinal z_mst (fotométrico),
    sem qualquer label de raça. Aproxima a centralização intra-grupo de B3
    usando grupos definidos exclusivamente por similaridade de tom de pele.

    Retorna (bin_edges, bin_means):
      - bin_edges : np.ndarray shape (n_bins+1,) — limites dos quantis no score MST
      - bin_means : np.ndarray shape (n_bins, 10)
    """
    p_cols = [f"p_{i}" for i in range(1, 11)]
    merged = (
        train_labels_df[["file"]]
        .rename(columns={"file": "path"})
        .merge(mst_df[["path"] + p_cols], on="path", how="inner")
    )
    Z = merged[p_cols].values.astype(np.float32)
    mst_weights = np.arange(1, 11, dtype=np.float32)
    scores = Z @ mst_weights  # (N,) — score escalar MST por imagem

    # Quantis uniformes: n_bins bins de tamanho igual por contagem
    bin_edges = np.quantile(scores, np.linspace(0, 1, n_bins + 1)).astype(np.float32)
    bin_edges[0] -= 1e-4   # garante que o mínimo caia no bin 0
    bin_edges[-1] += 1e-4  # garante que o máximo caia no último bin

    bin_means = np.zeros((n_bins, 10), dtype=np.float32)
    for b in range(n_bins):
        mask = (scores >= bin_edges[b]) & (scores < bin_edges[b + 1])
        if mask.sum() > 0:
            bin_means[b] = Z[mask].mean(axis=0)
        wt = float(np.dot(bin_means[b], mst_weights))
        logger.info(
            "Quantile bin %d [%.2f, %.2f): n=%d tom_medio=%.2f",
            b, float(bin_edges[b]), float(bin_edges[b + 1]), int(mask.sum()), wt,
        )

    logger.info(
        "B5 quantile norm: %d bins / %d imagens. "
        "Score MST: min=%.2f p50=%.2f max=%.2f (sem labels raciais)",
        n_bins, len(Z), scores.min(), float(np.median(scores)), scores.max(),
    )
    return bin_edges, bin_means


def compute_ita_norm_params(
    train_labels_df: pd.DataFrame,
    images_root: Path,
    sample_n: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """B9: estima média e desvio do ITA sobre amostra do treino.

    ITA é computado em tempo de carregamento de imagem. Esta função
    amostra sample_n imagens do treino para obter estatísticas de normalização
    sem processar o conjunto completo (86 K imagens).
    """
    from PIL import Image as _PIL
    rng = np.random.RandomState(seed)
    sample = train_labels_df.sample(min(sample_n, len(train_labels_df)), random_state=rng)
    itas: list[float] = []
    for _, row in sample.iterrows():
        try:
            with _PIL.open(images_root / row["file"]) as img:
                itas.append(_compute_ita(img.convert("RGB")))
        except Exception:
            pass
    arr = np.array(itas, dtype=np.float32)
    mu, sigma = float(arr.mean()), float(arr.std())
    logger.info(
        "ITA norm params: mu=%.2f sigma=%.2f (n=%d amostras do treino)",
        mu, sigma, len(arr),
    )
    return mu, sigma


# --------------------------------------------------------------------------- #
# B6 — Gradient Reversal Layer + adversarial z_mst invariance               #
# --------------------------------------------------------------------------- #

class GradientReversalFunction(torch.autograd.Function):
    """Inverte gradiente com fator α durante backprop (Ganin et al. JMLR 2016)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.alpha * grad_output, None


class GradientReversalLayer(nn.Module):
    """Camada que inverte gradientes (α crescente durante treino)."""

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return GradientReversalFunction.apply(x, self.alpha)


class ZmstAdversarialHead(nn.Module):
    """B6: cabeça adversarial que tenta prever z_mst a partir de features backbone.

    Com GRL, o backbone aprende a NÃO codificar z_mst nas suas features —
    sem usar qualquer label de raça.

    Fluxo:
        features (768-dim) → GRL(α) → MLP → z_mst_pred (10-dim)
    Loss extra (MSE): força backbone a ser z_mst-invariante.
    """

    def __init__(
        self,
        feature_dim: int = 768,
        z_dim: int = 10,
        hidden_dim: int = 128,
        alpha: float = 1.0,
    ) -> None:
        super().__init__()
        self.grl = GradientReversalLayer(alpha=alpha)
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, z_dim),
        )
        nn.init.xavier_uniform_(self.mlp[0].weight)
        nn.init.zeros_(self.mlp[0].bias)
        nn.init.xavier_uniform_(self.mlp[3].weight)
        nn.init.zeros_(self.mlp[3].bias)

    def set_alpha(self, alpha: float) -> None:
        self.grl.alpha = alpha

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.grl(features))


# --------------------------------------------------------------------------- #
# Config C — whitening por protótipos aprendíveis (sem labels raciais)       #
# --------------------------------------------------------------------------- #
class PrototypeWhitening(nn.Module):
    """Whitening diferenciável por protótipos aprendíveis.

    z̃ = z − softmax(cosine_sim(z, P) / τ) @ P

    P ∈ ℝ^{k × z_dim} são nn.Parameter inicializados de k-means e
    atualizados por retropropagação — sem labels raciais em nenhuma etapa.
    Se pós-treino os protótipos alinharem com grupos raciais, é constatação
    empírica, não escolha de design.
    """

    def __init__(self, k: int = 7, z_dim: int = 10, tau: float = 0.1) -> None:
        super().__init__()
        self.tau = tau
        self.protos = nn.Parameter(torch.zeros(k, z_dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, z_dim)
        z_norm = F.normalize(z, dim=-1, eps=1e-8)
        p_norm = F.normalize(self.protos, dim=-1, eps=1e-8)
        sim = (z_norm @ p_norm.T) / self.tau   # (B, k)
        weights = torch.softmax(sim, dim=-1)   # (B, k)
        z_ref = weights @ self.protos          # (B, z_dim)
        return z - z_ref

    def init_from_centers(self, centers: np.ndarray) -> None:
        with torch.no_grad():
            self.protos.data.copy_(torch.from_numpy(centers.astype(np.float32)))
        logger.info(
            "PrototypeWhitening: %d protótipos inicializados de k-means (tau=%.3f)",
            self.protos.shape[0], self.tau,
        )


class ProtoFiLMWrapper(nn.Module):
    """Wrapper que insere PrototypeWhitening antes do modelo FiLM.

    z_raw → PrototypeWhitening → z̃ → FiLM MLP → γ,β → features do backbone.
    Expõe film_layer e head para que sanity checks e optimizer funcionem
    sem modificações no loop de treino.
    """

    def __init__(self, film_model: nn.Module, proto_whitening: PrototypeWhitening) -> None:
        super().__init__()
        self.proto_whitening = proto_whitening
        self.film_model = film_model

    def forward(self, x: torch.Tensor, z: Optional[torch.Tensor] = None) -> torch.Tensor:
        if z is not None:
            z = self.proto_whitening(z)
        return self.film_model(x, z=z)

    @property
    def film_layer(self) -> nn.Module:
        return self.film_model.film_layer

    @property
    def head(self) -> nn.Module:
        return self.film_model.head

    @head.setter
    def head(self, value: nn.Module) -> None:
        self.film_model.head = value

    def is_identity_at_init(self, tolerance: float = 1e-5) -> bool:
        return self.film_model.is_identity_at_init(tolerance)


# --------------------------------------------------------------------------- #
# Config D — Just Train Twice (JTT)                                          #
# --------------------------------------------------------------------------- #

def compute_per_sample_losses(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Computa loss per-sample no treino para identificar exemplos difíceis (JTT Stage 1).

    Liu, Haghgoo et al. ICML 2021 — "Just Train Twice".
    """
    model.eval()
    all_losses: list[float] = []
    _loss_fn = nn.CrossEntropyLoss(reduction="none")
    with torch.inference_mode():
        for batch in loader:
            if len(batch) == 3:
                x, y, z = batch
                x, y, z = x.to(device), y.to(device), z.to(device)
                logits = model(x, z=z)
            else:
                x, y = batch
                x, y = x.to(device), y.to(device)
                logits = model(x)
            all_losses.extend(_loss_fn(logits, y).cpu().tolist())
    model.train()
    return np.array(all_losses, dtype=np.float32)


def build_jtt_sampler(
    losses: np.ndarray,
    up_weight: float,
    top_pct: float = 0.3,
) -> torch.utils.data.WeightedRandomSampler:
    """WeightedRandomSampler que upsamplifica os top_pct% exemplos mais difíceis."""
    threshold = float(np.percentile(losses, (1.0 - top_pct) * 100))
    is_hard = losses >= threshold
    weights = np.where(is_hard, float(up_weight), 1.0)
    logger.info(
        "JTT: %d exemplos difíceis identificados (top %.0f%%, loss>=%.4f), up_weight=%.0fx",
        int(is_hard.sum()), top_pct * 100, threshold, up_weight,
    )
    return torch.utils.data.WeightedRandomSampler(
        weights=torch.from_numpy(weights).double(),
        num_samples=len(weights),
        replacement=True,
    )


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
def build_model_for_config(
    config_id: str,
    num_classes: int = FAIRFACE_CLASSES,
    cond_dim: int = 10,
    no_head_ln: bool = False,
    clip_film_block: int = 11,
    use_text_conditioning: bool = False,
    clip_model_id: str = "openai/clip-vit-base-patch16",
    siglip_model_id: str = "google/siglip-so400m-patch14-224",
    siglip_film_block: int = 26,
    use_siglip_film: bool = True,
) -> nn.Module:
    """A: ConvNeXt-T puro. B: ConvNeXt-T + FiLM. C: CLIP ViT + FiLM. D: SigLIP + FiLM.

    cond_dim=10 padrão; use 11 quando B9 (ITA extension) está ativo.
    no_head_ln=True remove LayerNorm do head — B11.
    clip_film_block: bloco 0-based do CLIP transformer onde FiLM é inserido (C2).
    use_text_conditioning: sinaliza que cond_dim=proj_dim e z vem do text encoder (C3).
    clip_model_id: backbone CLIP para Config C (default=ViT-B/16; C4=ViT-L/14).
    siglip_model_id: backbone SigLIP para Config D (default=SO400M-patch14-224).
    siglip_film_block: bloco 0-based do SigLIP encoder onde FiLM é inserido (D3/D4).
    use_siglip_film: D1/D2=False (baseline), D3/D4=True (proposta).
    """
    if config_id == "A":
        bb = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        bb.classifier[-1] = nn.Linear(bb.classifier[-1].in_features, num_classes)
        return bb
    if config_id == "B":
        bb = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        # Remover head original do backbone — nunca é chamado pelo wrapper FiLM
        bb.avgpool = nn.Identity()
        bb.classifier = nn.Identity()
        return wrap_convnext_with_film(bb, cond_dim=cond_dim, num_classes=num_classes,
                                       no_head_ln=no_head_ln)
    if config_id == "C":
        return CLIPViTWithFiLM(
            cond_dim=cond_dim,
            num_classes=num_classes,
            film_block_index=clip_film_block,
            use_text_conditioning=use_text_conditioning,
            clip_model_id=clip_model_id,
        )
    if config_id == "D":
        return SigLIPWithFiLM(
            cond_dim=cond_dim,
            num_classes=num_classes,
            film_block_index=siglip_film_block,
            siglip_model_id=siglip_model_id,
            use_film=use_siglip_film,
        )
    raise ValueError(f"config_id inválido: {config_id!r}. Use A, B, C ou D.")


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
    model: Optional[nn.Module] = None,
    use_focal_loss: bool = False,
    text_cond_embeddings: Optional[torch.Tensor] = None,
    adv_zmst_lambda: float = 0.0,
    adv_zmst_stage: int = 7,
    use_groupdro: bool = False,
    groupdro_bins: int = 10,
    groupdro_eta: float = 0.01,
    zero_z: bool = False,
    use_amp: bool = False,
    random_backbone: bool = False,
    guidance_lambda: float = 0.0,
) -> dict:
    _set_seed(seed)
    if model is None:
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
        elif config_id in ("B", "C", "D"):
            head = getattr(model, "head", None)
            if isinstance(head, nn.Linear):
                # Config C/D: head é Linear(512→7 ou 1152→7) diretamente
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

    # B6: cabeça adversarial z_mst — penaliza backbone por codificar tom de pele
    adv_head: Optional[ZmstAdversarialHead] = None
    adv_optimizer: Optional[torch.optim.Optimizer] = None
    # Dimensão de cada stage do ConvNeXt-T: features[idx] → channels
    _ADV_STAGE_DIMS: dict[int, int] = {5: 384, 6: 768, 7: 768}
    if adv_zmst_lambda > 0.0 and config_id in ("B", "C"):
        _feat_dim = _ADV_STAGE_DIMS.get(adv_zmst_stage, 768)
        adv_head = ZmstAdversarialHead(
            feature_dim=_feat_dim, z_dim=10, hidden_dim=128, alpha=adv_zmst_lambda
        ).to(device)
        adv_optimizer = torch.optim.AdamW(adv_head.parameters(), lr=lr_head, weight_decay=weight_decay)
        logger.info(
            "B6/B7 adversarial z_mst: lambda=%.4f | GRL α=%.4f | stage=features[%d] (%dch) | "
            "backbone aprende features z_mst-invariantes (sem labels raciais)",
            adv_zmst_lambda, adv_zmst_lambda, adv_zmst_stage, _feat_dim,
        )

    # Class weights — compensa desequilíbrio de classes (Kuznetsova et al. 2020)
    # Label smoothing — Müller, Kornblith & Hinton NeurIPS 2019 (ε=0.1)
    cw = class_weights.to(device) if class_weights is not None else None
    groupdro_loss_fn: Optional[GroupDROLoss] = None
    if use_groupdro:
        groupdro_loss_fn = GroupDROLoss(
            n_groups=groupdro_bins, eta=groupdro_eta,
            label_smoothing=label_smoothing, weight=cw,
        ).to(device)
        logger.info("LOSS: GroupDRO n_groups=%d eta=%.4f (bins MST)", groupdro_bins, groupdro_eta)

    if use_focal_loss:
        loss_fn = FocalLoss(gamma=2.0, weight=cw, label_smoothing=label_smoothing)
        logger.info("LOSS: FocalLoss γ=2.0 + label_smoothing=%.2f", label_smoothing)
    else:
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

    if config_id in ("B", "C") or (config_id == "D" and getattr(model, "use_film", False)):
        # 1) FiLM em init-identidade (γ≈1, β≈0)
        # Suporte a FiLM single (B/C/D) e multi-scale (B4): model.is_identity_at_init() preferido.
        _has_film = hasattr(model, "film_layer") or hasattr(model, "is_identity_at_init")
        assert _has_film, "ERRO: model não tem film_layer nem is_identity_at_init"
        if hasattr(model, "is_identity_at_init"):
            is_id = model.is_identity_at_init()
        else:
            is_id = model.film_layer.is_identity_at_init()
        logger.info("SANITY FiLM init-identity=%s (esperado True)", is_id)
        assert is_id, "ERRO: FiLM não iniciou como identidade"

        # 2) Verificar que z_mst flui: batch real com z≠0 → saída difere de z=0
        model.eval()
        with torch.inference_mode():
            sample_batch = next(iter(train_loader))
            # B8 GroupDRO returns 4-element batches (x, y, z, group_ids)
            x_s, _, z_s = sample_batch[0], sample_batch[1], sample_batch[2]
            x_s, z_s = x_s[:4].to(device), z_s[:4].to(device)
            # C3: converter z_mst (10-dim) para text embedding (512-dim) antes do sanity check
            z_s_sanity = z_s
            if text_cond_embeddings is not None:
                _tce = text_cond_embeddings.to(device)
                bin_idx = z_s.argmax(dim=-1)
                z_s_sanity = _tce[bin_idx]
            z_zero = torch.zeros_like(z_s_sanity)
            out_z    = model(x_s, z=z_s_sanity)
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
        _film_layer = getattr(model, "film_layer", None)
        film_ids = {id(p) for p in _film_layer.parameters()} if _film_layer is not None else set()
        head_ids = {id(p) for p in model.head.parameters()}
        # Proto params (ProtoFiLMWrapper) tratados como FiLM: mesma lr, mesmo papel
        proto_ids: set[int] = set()
        if hasattr(model, "proto_whitening"):
            proto_ids = {id(p) for p in model.proto_whitening.parameters()}
            logger.info(
                "SANITY proto_whitening: k=%d tau=%.3f trainable_params=%d",
                model.proto_whitening.protos.shape[0],
                model.proto_whitening.tau,
                model.proto_whitening.protos.numel(),
            )
        fast_ids = film_ids | head_ids | proto_ids
        film_params = [p for p in model.parameters() if id(p) in film_ids | proto_ids]
        head_params = [p for p in model.parameters() if id(p) in head_ids]
        backbone_params = [p for p in model.parameters() if id(p) not in fast_ids]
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

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    if use_amp:
        logger.info("AMP habilitado: GradScaler ativo (fp16 forward, fp32 gradientes)")

    def _step(batch, training: bool) -> tuple[float, np.ndarray, np.ndarray]:
        # Model Guidance: face_mask é o último elemento quando guidance_lambda > 0
        face_mask: Optional[torch.Tensor] = None
        if guidance_lambda > 0.0 and len(batch) >= 3:
            face_mask = batch[-1]
            batch = batch[:-1]

        group_ids: Optional[torch.Tensor] = None
        if len(batch) == 4:
            x, y, z, group_ids = batch
            z = z.to(device, non_blocking=True)
            group_ids = group_ids.to(device, non_blocking=True)
        elif len(batch) == 3:
            x, y, z = batch
            z = z.to(device, non_blocking=True)
        else:
            x, y = batch
            z = None
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        # C3: substituir z_mst (10-dim quantile) por text embedding do bin correspondente
        # O bin é o argmax de z (one-hot-like após quantile norm, argmax dá o bin dominante)
        if text_cond_embeddings is not None and z is not None:
            _tce = text_cond_embeddings.to(device)
            # z é 10-dim quantile; usar argmax para identificar o bin de cada amostra
            bin_idx = z.argmax(dim=-1)                    # (B,)
            z = _tce[bin_idx]                             # (B, 512)
        # B1: zerar z_mst — FiLM presente na arquitetura mas sem sinal real
        if zero_z and z is not None:
            z = torch.zeros_like(z)
        # B7: embaralha imagens dentro do batch, mantendo z e y intactos
        # Testa se FiLM domina o backbone: se F1(B7) ≈ F1(B3) → backbone irrelevante
        if random_backbone and training:
            perm = torch.randperm(x.size(0), device=x.device)
            x = x[perm]
        adv_loss_computed = False
        with torch.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            if config_id == "A":
                logits = model(x)
                if groupdro_loss_fn is not None and group_ids is not None:
                    loss = groupdro_loss_fn(logits, y, group_ids)
                else:
                    loss = loss_fn(logits, y)
            else:
                # Para B6: capturar features pré-head com hook temporário
                if adv_head is not None and training and z is not None:
                    _feats: list[torch.Tensor] = []
                    def _feat_hook(mod, inp, out):
                        if out.dim() == 4:
                            _feats.append(out.mean(dim=[2, 3]))
                        else:
                            _feats.append(out)
                    # adv_zmst_stage: 7=Stage4 (B6 default), 5=Stage3 inflection point (B7)
                    _h = model.backbone.features[adv_zmst_stage].register_forward_hook(_feat_hook)
                    logits = model(x, z=z)
                    _h.remove()
                    loss_cls = loss_fn(logits, y)
                    # Adversarial: prever z_mst a partir de Stage 4 features
                    # GRL inverte gradiente → backbone aprende a ser z_mst-invariante
                    feats_s4 = _feats[0] if _feats else None
                    if feats_s4 is not None:
                        adv_optimizer.zero_grad(set_to_none=True)
                        z_pred = adv_head(feats_s4)
                        loss_adv = F.mse_loss(z_pred, z)
                        loss = loss_cls + loss_adv
                        adv_loss_computed = True
                    else:
                        loss = loss_cls
                else:
                    logits = model(x, z=z)
                    # B8: GroupDRO substitui loss padrão quando ativo
                    if groupdro_loss_fn is not None and group_ids is not None:
                        loss = groupdro_loss_fn(logits, y, group_ids)
                    else:
                        loss = loss_fn(logits, y)
        # Model Guidance (Opção A: CNN / Opção B: ViT)
        # Ref: Ross & Ghassemi 2017 "Right for the Right Reasons" (gradient input regularization)
        # Penaliza saliência fora da região do rosto (bbox MTCNN).
        # create_graph=True para gradiente de 2ª ordem — somente configs pequenas (A/B: 28M params).
        if training and guidance_lambda > 0.0 and face_mask is not None:
            face_mask_dev = face_mask.to(device=device, non_blocking=True)
            x_g = x.detach().requires_grad_(True)
            with torch.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                logits_g = model(x_g) if config_id == "A" else model(x_g, z=z)
            ce_g = F.cross_entropy(logits_g.float(), y)
            # create_graph=True: retém Hessiano para backpropagar pelo gradiente de entrada
            grad_x = torch.autograd.grad(ce_g, x_g, create_graph=True)[0]
            # Saliência fora da face deve ser zero
            l_guide = (grad_x * (1.0 - face_mask_dev.float())).pow(2).mean()
            loss = loss + guidance_lambda * l_guide
        if training:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            if adv_loss_computed:
                adv_optimizer.step()
        return float(loss.item()), logits.argmax(-1).detach().cpu().numpy(), y.cpu().numpy()

    history: list[dict] = []
    best_f1 = -1.0
    best_epoch = 0
    best_per_class: dict = {}
    best_state: Optional[dict] = None
    patience_counter = 0

    _LOG_EVERY = 100  # log de batch a cada N steps

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_acc, n = 0.0, 0
        n_train_batches = len(train_loader)
        t_epoch = time.time()
        for batch_idx, batch in enumerate(train_loader, 1):
            loss, _, _ = _step(batch, training=True)
            bs = batch[0].size(0)
            train_loss_acc += loss * bs
            n += bs
            if batch_idx % _LOG_EVERY == 0 or batch_idx == n_train_batches:
                elapsed = time.time() - t_epoch
                eta = elapsed / batch_idx * (n_train_batches - batch_idx)
                logger.info(
                    "TRAIN cfg=%s seed=%d ep=%d [%d/%d] loss=%.4f "
                    "elapsed=%.0fs ETA=%.0fs",
                    config_id, seed, epoch,
                    batch_idx, n_train_batches, loss, elapsed, eta,
                )
        train_loss = train_loss_acc / max(n, 1)

        model.eval()
        preds_list, tgts_list, val_loss_acc, n = [], [], 0.0, 0
        n_val_batches = len(val_loader)
        with torch.inference_mode():
            for batch_idx, batch in enumerate(val_loader, 1):
                loss, p, t = _step(batch, training=False)
                bs = batch[0].size(0)
                val_loss_acc += loss * bs
                n += bs
                preds_list.append(p)
                tgts_list.append(t)
                if batch_idx % _LOG_EVERY == 0 or batch_idx == n_val_batches:
                    logger.info(
                        "VAL   cfg=%s seed=%d ep=%d [%d/%d]",
                        config_id, seed, epoch, batch_idx, n_val_batches,
                    )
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

        per_class_dict = {
            FAIRFACE_RACE_CLASSES[i]: round(float(per_f1[i]), 6) if not np.isnan(per_f1[i]) else None
            for i in range(len(FAIRFACE_RACE_CLASSES))
        }
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
            "val_f1_macro": round(val_f1_macro, 6),
            "val_disparity_ratio": round(val_dr, 6),
            "val_worst_class_f1": round(val_worst_f1, 6),
            "val_f1_per_class": per_class_dict,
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
            best_epoch = epoch
            best_per_class = per_class_dict.copy()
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

    return {
        "history": history,
        "best_val_f1_macro": best_f1,
        "best_epoch": best_epoch,
        "best_per_class": best_per_class,
        "best_state": best_state,
    }


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Etapa 2 — treino ablation A/B/C.")
    p.add_argument("--config-id", choices=["A", "B", "C", "D"], required=True)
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
    p.add_argument("--focal-loss", action="store_true", default=False,
                   help="Usar Focal Loss (Lin et al., ICCV 2017) γ=2 em vez de CrossEntropy. "
                        "Down-pesa exemplos fáceis, forçando atenção a grupos difíceis.")
    p.add_argument("--amp", action="store_true", default=False, dest="use_amp",
                   help="Habilitar Automatic Mixed Precision (AMP/fp16). "
                        "Acelera treino ~2-3x em GPU com minima perda de precisao.")
    p.add_argument("--zero-z", action="store_true", default=False,
                   help="B1: zerar o vetor z_mst antes de passar ao FiLM. "
                        "Ablacao: FiLM presente na arquitetura mas sem sinal de entrada. "
                        "Separa o efeito da arquitetura FiLM do efeito do sinal z_mst.")
    p.add_argument("--use-whitening", action="store_true", default=False,
                   help="Centralizar z_mst por grupo racial (z̃ = z − μ_r). "
                        "Requer label de raça — proxy racial. Use --use-global-norm como alternativa isenta.")
    p.add_argument("--use-global-norm", action="store_true", default=False,
                   help="Z-score global: z̃ = (z − μ) / σ computados sobre TODO o treino, "
                        "SEM segregação racial. Alternativa científica ao whitening por grupo.")
    p.add_argument("--use-kmeans-norm", action="store_true", default=False,
                   help="K-means whitening: z̃ = z − μ_cluster onde clusters emergem do "
                        "espaço z_mst (sem labels raciais). Use --kmeans-k para definir k.")
    p.add_argument("--kmeans-k", type=int, default=7,
                   help="Número de clusters para --use-kmeans-norm (default=7).")
    p.add_argument("--use-proto-norm", action="store_true", default=False,
                   help="Config C: PrototypeWhitening aprendível — protótipos como nn.Parameter "
                        "inicializados de k-means e atualizados por retropropagação. "
                        "Sem labels raciais. z_raw entra no modelo; z̃ = z − softmax(sim/τ)@P.")
    p.add_argument("--proto-k", type=int, default=7,
                   help="Número de protótipos para --use-proto-norm (default=7).")
    p.add_argument("--proto-tau", type=float, default=0.1,
                   help="Temperatura τ do softmax de atribuição aos protótipos (default=0.1).")
    # Config B5 — normalização por quantil do score MST (label-free)
    p.add_argument("--use-quantile-norm", action="store_true", default=False,
                   help="B5: centralização por quantil do score MST. z̃ = z − μ_bin onde bins são "
                        "quantis de E[MST]=Σp_i·i. SEM labels raciais — agrupa por similaridade fotométrica.")
    p.add_argument("--quantile-bins", type=int, default=10,
                   help="B5: número de bins de quantil (default=10).")
    # Config B8 — Group DRO (Sagawa et al. ICLR 2020)
    p.add_argument("--use-groupdro", action="store_true", default=False,
                   help="B8: GroupDRO com grupos definidos por bins quantile MST (label-free). "
                        "Minimiza perda do PIOR grupo fotométrico por iteração.")
    p.add_argument("--groupdro-eta", type=float, default=0.01,
                   help="B8: step size EMA para atualização de pesos q_g (default=0.01).")
    p.add_argument("--groupdro-bins", type=int, default=10,
                   help="B8: número de grupos fotométricos para GroupDRO (default=10, idem B5).")
    # Config B9 — z estendido com ITA (label-free)
    p.add_argument("--use-ita-ext", action="store_true", default=False,
                   help="B9: appenda ITA (Individual Typology Angle) ao z̃ → cond_dim=11. "
                        "ITA = arctan2(L*−50, b*) no espaço CIELAB. Sem labels raciais.")
    p.add_argument("--ita-sample-n", type=int, default=2000,
                   help="B9: imagens para estimar parâmetros de normalização do ITA (default=2000).")
    # Config B6 — adversarial z_mst invariance via GRL (label-free)
    p.add_argument("--use-adversarial-zmst", action="store_true", default=False,
                   help="B6: Gradient Reversal Layer + cabeça adversarial z_mst. Backbone aprende "
                        "features que NÃO predizem o tom de pele — sem labels raciais. "
                        "Ganin et al. JMLR 2016 (domain adaptation via GRL).")
    p.add_argument("--adv-zmst-lambda", type=float, default=0.1,
                   help="B6/B7: peso da loss adversarial MSE(z_mst_pred, z_mst_true). "
                        "λ crescente: GRL α=λ. Default=0.1.")
    p.add_argument("--adv-zmst-stage", type=int, default=7,
                   help="B6/B7: índice do stage do backbone onde o GRL é aplicado. "
                        "7=Stage4 768ch (B6, default), 5=Stage3 384ch (B7, ponto de inflexão racial). "
                        "Referência: Yin et al. AAAI 2025 (MABR).")
    # Config B4 — multi-scale FiLM
    p.add_argument("--use-multiscale-film", action="store_true", default=False,
                   help="Config B4: FiLM nos estágios 2, 3 e 4 do ConvNeXt-T (192/384/768ch). "
                        "Perez et al. AAAI 2018 — multi-estágio é o uso canônico do FiLM.")
    # Config B11 — remover LayerNorm do head (testa se LN cancela beta do FiLM)
    p.add_argument("--no-head-layernorm", action="store_true", default=False,
                   help="B11: remove LayerNorm do head classificador (AvgPool→Flatten→[LN]→Linear). "
                        "LN re-centra os canais após FiLM, cancelando o efeito de beta. "
                        "Hipótese: remover LN aumenta efetividade do FiLM e quebra o plateau.")
    # Config B14 — FiLM no Stage 3 (ponto de inflexão racial)
    p.add_argument("--film-backbone-stage", type=int, choices=[3, 4], default=4,
                   help="B14: stage do ConvNeXt onde FiLM é aplicado. "
                        "4=Stage4 768ch (padrão), 3=Stage3 384ch (inflection point per auditoria).")
    # Config B15 — conditioning encoder MLP antes do FiLM
    p.add_argument("--use-cond-encoder", action="store_true", default=False,
                   help="B15: MLP encoder (cond_dim→64→32) projeta z antes do FiLM. "
                        "Dá ao sinal condicionante mais capacidade representacional.")
    # Config B16 — ITA espacial (3 strips) como sinal condicionante
    p.add_argument("--use-lab-spatial", action="store_true", default=False,
                   help="B16: substitui z_mst por ITA calculado em 3 strips horizontais do rosto "
                        "(top/mid/bot) → vetor 3-dim. Hipótese: variação espacial de ITA "
                        "discrimina East Asian vs Southeast Asian melhor que ITA global.")
    # Config C2 — CLIP com FiLM em bloco intermediário
    p.add_argument("--clip-film-block", type=int, default=11,
                   help="C2: índice 0-based do bloco transformer CLIP onde FiLM é aplicado. "
                        "11=após bloco 12 (padrão, C baseline), 5=após bloco 6 (intervenção precoce).")
    # Config C4 — backbone CLIP alternativo (ex: ViT-L/14)
    p.add_argument("--clip-model-id", default="openai/clip-vit-base-patch16",
                   help="ID do modelo CLIP para Config C. "
                        "openai/clip-vit-base-patch16 (padrão, C1/C2/C3), "
                        "openai/clip-vit-large-patch14 (C4, 307M params).")
    # Config C3 — CLIP com text conditioning (z_text via CLIP text encoder)
    p.add_argument("--use-text-conditioning", action="store_true", default=False,
                   help="C3: usa CLIP text encoder para gerar embeddings de tom de pele (512d) "
                        "como sinal condicionante em vez de z_mst escalar. "
                        "10 templates MST → text embeddings pré-computados na startup.")
    # Config D — SigLIP-SO400M (backbone do SOTA FaceScanPaliGemma 2026)
    p.add_argument("--siglip-model-id", default="google/siglip-so400m-patch14-224",
                   help="ID do modelo SigLIP para Config D. "
                        "google/siglip-so400m-patch14-224 (padrão, SO400M 400M params).")
    p.add_argument("--siglip-film-block", type=int, default=26,
                   help="D3/D4: índice 0-based do bloco SigLIP encoder onde FiLM é inserido. "
                        "26=último bloco de 27 (SO400M). D1/D2 ignoram este parâmetro.")
    p.add_argument("--use-siglip-film", action="store_true", default=False,
                   help="D3/D4: habilita FiLM(z_mst) no SigLIP. "
                        "Sem este flag: Config D é SigLIP puro (D1/D2, replica SOTA baseline).")
    # B7 — backbone com imagem aleatória (testa dominância FiLM vs backbone)
    p.add_argument("--random-backbone-input", action="store_true", default=False,
                   help="B7: embaralha imagens dentro de cada batch durante treino, "
                        "mantendo z_mst e labels intactos. "
                        "Se F1(B7)≈F1(B3) → FiLM domina; se F1 colapsa → backbone essencial.")
    # Model Guidance — saliência de gradiente de entrada (Ross & Ghassemi 2017)
    p.add_argument("--model-guidance", type=float, default=0.0, dest="guidance_lambda",
                   help="Fator λ da guidance loss (gradiente de entrada). "
                        "0=desativado (padrão). Requer --mtcnn-bboxes. "
                        "Opção A (CNN): penaliza saliência fora do rosto (bbox MTCNN). "
                        "Memória intensiva (gradiente 2ª ordem) — usar com Config A/B.")
    p.add_argument("--mtcnn-bboxes", type=Path, default=None,
                   help="Parquet com bboxes MTCNN pré-computados (pipelines/09_precompute_mtcnn.py). "
                        "Colunas: path, x1, y1, x2, y2, detected. "
                        "Requerido quando --model-guidance > 0.")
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
    # Config D sem FiLM (D1/D2): não usa z_mst, MST não obrigatório
    # GroupDRO e quantile-norm também precisam do MST independente do config_id
    _needs_mst = args.config_id in {"B", "C"} or (
        args.config_id == "D" and getattr(args, "use_siglip_film", False)
    ) or getattr(args, "use_groupdro", False) or getattr(args, "use_quantile_norm", False)
    if _needs_mst:
        if args.mst_predictions is None or not args.mst_predictions.exists():
            logger.error("Configs B/C/D3/D4 e GroupDRO/quantile-norm exigem --mst-predictions apontando para parquet válido.")
            return 2
        mst_df = pd.read_parquet(args.mst_predictions)

    train_labels = pd.read_csv(args.train_labels)
    val_labels = pd.read_csv(args.val_labels)

    # Normalização do z_mst — cinco modos mutuamente exclusivos:
    #   raw               : z bruto — contraste baixo, FiLM pouco efetivo      [B1]
    #   --use-whitening   : z̃ = z − μ_raça — efetivo mas usa label racial     [B3]
    #   --use-global-norm : z̃ = (z − μ) / σ — sem info racial                [B2]
    #   --use-kmeans-norm : z̃ = z − μ_cluster — k-means, sem labels          [B4]
    #   --use-quantile-norm: z̃ = z − μ_bin(mst_score) — quantis MST, label-free [B5]
    n_norm_flags = sum([
        args.use_whitening, args.use_global_norm, args.use_kmeans_norm,
        args.use_proto_norm, getattr(args, "use_quantile_norm", False),
    ])
    if n_norm_flags > 1:
        logger.error(
            "--use-whitening, --use-global-norm, --use-kmeans-norm, "
            "--use-proto-norm e --use-quantile-norm são mutuamente exclusivos."
        )
        return 2
    # Config D (SigLIP): não usa proto_norm nem multiscale — aviso se combinado acidentalmente
    if args.config_id == "D" and (args.use_proto_norm or args.use_multiscale_film):
        logger.warning("Config D (SigLIP) não suporta --use-proto-norm ou --use-multiscale-film; flags ignorados.")

    # B9: cond_dim aumenta em 1 quando ITA extension está ativa
    use_ita_ext: bool = getattr(args, "use_ita_ext", False)
    # B16: ITA espacial 3-strips substitui z_mst → cond_dim=3
    use_lab_spatial: bool = getattr(args, "use_lab_spatial", False)
    if use_lab_spatial:
        cond_dim: int = 3
    elif use_ita_ext:
        cond_dim = 11
    else:
        cond_dim = 10

    # B11: remover LayerNorm do head para preservar efeito de beta do FiLM
    no_head_ln: bool = getattr(args, "no_head_layernorm", False)

    # B14: FiLM no Stage3 (features[5]=384ch) em vez de Stage4 (features[7]=768ch)
    _film_bb_stage = getattr(args, "film_backbone_stage", 4)
    film_stage_index: int = 5 if _film_bb_stage == 3 else 7

    # B15: conditioning encoder MLP projeta z antes do FiLM
    use_cond_encoder: bool = getattr(args, "use_cond_encoder", False)

    # C2: FiLM em bloco intermediário do CLIP transformer (default=11=último bloco)
    clip_film_block: int = getattr(args, "clip_film_block", 11)
    # C4: backbone CLIP alternativo
    clip_model_id: str = getattr(args, "clip_model_id", "openai/clip-vit-base-patch16")
    # Config D: SigLIP backbone
    siglip_model_id: str = getattr(args, "siglip_model_id", "google/siglip-so400m-patch14-224")
    siglip_film_block: int = getattr(args, "siglip_film_block", 26)
    use_siglip_film: bool = getattr(args, "use_siglip_film", False)
    # B7: random backbone input
    random_backbone: bool = getattr(args, "random_backbone_input", False)
    if random_backbone:
        logger.info("B7 random backbone: imagens embaralhadas no batch durante treino (z e labels intactos)")
    # Model Guidance
    guidance_lambda: float = getattr(args, "guidance_lambda", 0.0)
    mtcnn_df: Optional[pd.DataFrame] = None
    if guidance_lambda > 0.0:
        mtcnn_path = getattr(args, "mtcnn_bboxes", None)
        if mtcnn_path is None or not Path(mtcnn_path).exists():
            logger.error("--model-guidance requer --mtcnn-bboxes apontando para parquet válido.")
            return 2
        mtcnn_df = pd.read_parquet(mtcnn_path)
        logger.info(
            "Model Guidance λ=%.4f | MTCNN bboxes: %d entradas de '%s'",
            guidance_lambda, len(mtcnn_df), mtcnn_path,
        )

    # C3: text conditioning via CLIP text encoder (z_text 512-dim)
    use_text_conditioning: bool = getattr(args, "use_text_conditioning", False)
    text_cond_embeddings: Optional[torch.Tensor] = None  # (10, 512) pré-computado na startup
    if use_text_conditioning and args.config_id == "C":
        cond_dim = 512  # substitui o z_mst escalar

    # B8: GroupDRO precisa de --use-quantile-norm para definir grupos
    use_groupdro: bool = getattr(args, "use_groupdro", False)
    groupdro_bins_n: int = getattr(args, "groupdro_bins", 10)
    groupdro_eta: float = getattr(args, "groupdro_eta", 0.01)
    if use_groupdro and not getattr(args, "use_quantile_norm", False):
        logger.error("--use-groupdro requer --use-quantile-norm para definir os grupos.")
        return 2

    whitening_means = None
    global_norm_params = None
    kmeans_norm_params = None
    quantile_norm_params = None
    ita_norm_params = None
    lab_spatial_norm_params = None
    if mst_df is not None:
        if args.use_whitening:
            whitening_means = compute_whitening_means(train_labels, mst_df)
        elif args.use_global_norm:
            global_norm_params = compute_global_norm_params(train_labels, mst_df)
        elif args.use_kmeans_norm:
            kmeans_norm_params = compute_kmeans_norm_params(train_labels, mst_df, k=args.kmeans_k)
        elif getattr(args, "use_quantile_norm", False):
            quantile_norm_params = compute_quantile_norm_params(
                train_labels, mst_df, n_bins=getattr(args, "quantile_bins", 10)
            )
        elif args.use_proto_norm:
            logger.info(
                "Normalização z_mst: modo PROTO (PrototypeWhitening aprendível, "
                "z_raw bruto entra no Dataset; whitening feito dentro do modelo)."
            )
        else:
            logger.info("Normalização z_mst: modo RAW (bruto por imagem, sem normalização).")

    # B16: LAB spatial norm params (amostra do treino, 3-dim ITA strips)
    if use_lab_spatial:
        lab_spatial_norm_params = compute_lab_spatial_norm_params(
            train_labels, args.dataset_root,
            sample_n=getattr(args, "ita_sample_n", 2000),
        )
        logger.info(
            "B16 LAB spatial ITA: cond_dim=3 | mu=%s sigma=%s",
            lab_spatial_norm_params[0].tolist(), lab_spatial_norm_params[1].tolist(),
        )

    # B9: ITA norm params (amostra do treino)
    if use_ita_ext:
        ita_norm_params = compute_ita_norm_params(
            train_labels, args.dataset_root,
            sample_n=getattr(args, "ita_sample_n", 2000),
        )
        logger.info(
            "B9 ITA extension: cond_dim=%d | ITA mu=%.2f sigma=%.2f",
            cond_dim, ita_norm_params[0], ita_norm_params[1],
        )

    # C3: pré-computar text embeddings CLIP para os 10 bins MST
    if use_text_conditioning and args.config_id == "C":
        try:
            from transformers import CLIPTokenizer, CLIPTextModel  # type: ignore
            _mst_templates = [
                "a face with extremely light skin tone",
                "a face with very light skin tone",
                "a face with light skin tone",
                "a face with light to medium skin tone",
                "a face with medium skin tone",
                "a face with medium to dark skin tone",
                "a face with dark skin tone",
                "a face with very dark skin tone",
                "a face with extremely dark skin tone",
                "a face with the darkest skin tone",
            ]
            _tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch16")
            _txt_enc = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch16")
            _txt_enc.eval()
            with torch.no_grad():
                _inputs = _tok(_mst_templates, return_tensors="pt", padding=True, truncation=True)
                _out = _txt_enc(**_inputs)
                # pooled output: (10, 512)
                text_cond_embeddings = torch.nn.functional.normalize(
                    _out.pooler_output, dim=-1
                )
            logger.info("C3 text conditioning: pré-computados %d embeddings MST (512-dim)", len(_mst_templates))
            del _tok, _txt_enc
        except Exception as e:
            logger.error("C3: falha ao pré-computar text embeddings: %s", e)
            return 2

    adv_zmst_lambda = getattr(args, "adv_zmst_lambda", 0.0) if getattr(args, "use_adversarial_zmst", False) else 0.0
    adv_zmst_stage = getattr(args, "adv_zmst_stage", 7)
    if adv_zmst_lambda > 0.0:
        logger.info("B6/B7 adversarial z_mst: λ=%.4f | stage=features[%d] (GRL ativo)", adv_zmst_lambda, adv_zmst_stage)

    # Construção de modelo para configs B+variantes / D
    # proto_centers é compartilhado entre B4+Proto e C (ProtoFiLM)
    proto_centers: Optional[np.ndarray] = None
    if args.use_proto_norm and mst_df is not None:
        _km, proto_centers = compute_kmeans_norm_params(train_labels, mst_df, k=args.proto_k)

    def _make_b_model() -> nn.Module:
        """Constrói instância fresca do modelo B/B4/B4+Proto/C para o config atual."""
        _bb = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        _bb.avgpool = nn.Identity()
        _bb.classifier = nn.Identity()
        if args.use_multiscale_film:
            _base = wrap_convnext_with_multiscale_film(_bb, cond_dim=cond_dim, num_classes=FAIRFACE_CLASSES,
                                                       no_head_ln=no_head_ln)
        else:
            _base = wrap_convnext_with_film(_bb, cond_dim=cond_dim, num_classes=FAIRFACE_CLASSES,
                                            no_head_ln=no_head_ln,
                                            film_stage_index=film_stage_index,
                                            use_cond_encoder=use_cond_encoder)
        if args.use_proto_norm and proto_centers is not None:
            _pw = PrototypeWhitening(k=args.proto_k, z_dim=cond_dim, tau=args.proto_tau)
            _pw.init_from_centers(proto_centers)
            return ProtoFiLMWrapper(_base, _pw)
        return _base

    def _make_c_model() -> nn.Module:
        return build_model_for_config(
            "C",
            cond_dim=cond_dim,
            num_classes=FAIRFACE_CLASSES,
            clip_film_block=clip_film_block,
            use_text_conditioning=use_text_conditioning,
            clip_model_id=clip_model_id,
        )

    def _make_d_model() -> nn.Module:
        return build_model_for_config(
            "D",
            cond_dim=cond_dim,
            num_classes=FAIRFACE_CLASSES,
            siglip_model_id=siglip_model_id,
            siglip_film_block=siglip_film_block,
            use_siglip_film=use_siglip_film,
        )

    proto_model: Optional[nn.Module] = None
    _needs_custom_b = (args.use_proto_norm or args.use_multiscale_film or use_ita_ext
                       or no_head_ln or use_lab_spatial or film_stage_index != 7 or use_cond_encoder)
    _needs_custom_c = (clip_film_block != 11 or use_text_conditioning
                       or clip_model_id != "openai/clip-vit-base-patch16")
    if args.config_id == "B" and _needs_custom_b:
        pass  # handled below
    elif args.config_id == "C" and _needs_custom_c:
        proto_model = _make_c_model()
        logger.info("Config C2/C3: clip_film_block=%d text_cond=%s total_trainable=%d",
                    clip_film_block, use_text_conditioning,
                    sum(p.numel() for p in proto_model.parameters() if p.requires_grad))
    elif args.config_id == "D":
        proto_model = _make_d_model()
        film_sfx = f"+FiLM bloco {siglip_film_block}" if use_siglip_film else " baseline (sem FiLM)"
        logger.info("Config D (SigLIP %s%s): total_trainable=%d",
                    siglip_model_id.split("/")[-1], film_sfx,
                    sum(p.numel() for p in proto_model.parameters() if p.requires_grad))
    if args.config_id in ("B", "C") and (args.use_proto_norm or args.use_multiscale_film or use_ita_ext or no_head_ln or use_lab_spatial or film_stage_index != 7 or use_cond_encoder):
        if args.use_proto_norm and mst_df is None:
            logger.error("--use-proto-norm exige --mst-predictions.")
            return 2
        proto_model = _make_b_model()
        ms_tag = " MultiScale" if args.use_multiscale_film else ""
        proto_tag = f" ProtoWhitening k={args.proto_k} tau={args.proto_tau:.3f}" if args.use_proto_norm else ""
        ita_tag = f" ITA(cond_dim={cond_dim})" if use_ita_ext else ""
        logger.info(
            "Config B4%s%s%s: total_trainable=%d",
            ms_tag, proto_tag, ita_tag,
            sum(p.numel() for p in proto_model.parameters() if p.requires_grad),
        )

    train_ds = FairFaceMSTDataset(
        args.dataset_root, train_labels, mst_df, _train_transform(),
        whitening_means, global_norm_params, kmeans_norm_params,
        quantile_norm_params=quantile_norm_params,
        ita_norm_params=ita_norm_params,
        groupdro_bins=use_groupdro,
        lab_spatial_norm_params=lab_spatial_norm_params,
        mtcnn_df=mtcnn_df if guidance_lambda > 0.0 else None,
    )
    val_ds = FairFaceMSTDataset(
        args.dataset_root, val_labels, mst_df, _eval_transform(),
        whitening_means, global_norm_params, kmeans_norm_params,
        quantile_norm_params=quantile_norm_params,
        ita_norm_params=ita_norm_params,
        groupdro_bins=False,  # val set nunca retorna bin_idx
        lab_spatial_norm_params=lab_spatial_norm_params,
        # val set não usa guidance (inferência apenas)
    )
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

    _common_kwargs = dict(
        val_loader=val_loader,
        device=device,
        lr_backbone=args.lr_backbone,
        lr_head=args.lr_head,
        weight_decay=args.weight_decay,
        seed=args.seed,
        head_dropout=args.head_dropout,
        label_smoothing=args.label_smoothing,
        class_weights=class_weights_tensor,
        use_focal_loss=args.focal_loss,
        adv_zmst_lambda=adv_zmst_lambda,
        adv_zmst_stage=adv_zmst_stage,
        use_groupdro=use_groupdro,
        groupdro_bins=groupdro_bins_n,
        groupdro_eta=groupdro_eta,
        zero_z=args.zero_z,
        use_amp=getattr(args, "use_amp", False),
        random_backbone=random_backbone,
        guidance_lambda=guidance_lambda,
    )

    result = train_one_config(
        config_id=args.config_id,
        train_loader=train_loader,
        max_epochs=args.max_epochs,
        patience=args.patience,
        clip_ensembler=clip_ensembler,
        model=proto_model,
        text_cond_embeddings=text_cond_embeddings,
        **_common_kwargs,
    )
    ms_sfx = "_ms" if args.use_multiscale_film else ""
    proto_sfx = "_proto" if args.use_proto_norm else ""
    focal_sfx = "_focal" if args.focal_loss else ""
    q_sfx = f"_q{getattr(args,'quantile_bins',10)}" if getattr(args, "use_quantile_norm", False) else ""
    adv_sfx = f"_adv{str(adv_zmst_lambda).replace('.','p')}" if adv_zmst_lambda > 0 else ""
    dro_sfx = f"_dro{groupdro_bins_n}" if use_groupdro else ""
    ita_sfx = "_ita" if use_ita_ext else ""
    noln_sfx = "_noln" if no_head_ln else ""
    rnd_sfx = "_rndbb" if random_backbone else ""
    guide_sfx = f"_guide{str(guidance_lambda).replace('.','p')}" if guidance_lambda > 0 else ""
    # Sufixo de backbone CLIP apenas quando diferente do padrão B/16
    _clip_sfx_map = {
        "openai/clip-vit-large-patch14": "_vl14",
        "openai/clip-vit-large-patch14-336": "_vl14_336",
        "openai/clip-vit-base-patch32": "_vb32",
    }
    clip_sfx = _clip_sfx_map.get(clip_model_id, "") if args.config_id == "C" else ""
    # Sufixo Config D: film ou baseline
    if args.config_id == "D":
        d_sfx = "_film" if use_siglip_film else "_base"
        run_tag = "D" + d_sfx + guide_sfx
    else:
        run_tag = args.config_id + ms_sfx + proto_sfx + focal_sfx + q_sfx + adv_sfx + dro_sfx + ita_sfx + noln_sfx + clip_sfx + rnd_sfx + guide_sfx

    elapsed = time.time() - t0

    # Git hash para rastreabilidade total
    try:
        import subprocess
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        git_hash = "unknown"

    ckpt = args.output / f"{run_tag}_seed{args.seed}.pt"
    torch.save({
        "state_dict": result["best_state"],
        "config_id": args.config_id,
        "run_tag": run_tag,
        "seed": args.seed,
        "best_val_f1_macro": result["best_val_f1_macro"],
        "best_epoch": result["best_epoch"],
        "best_per_class": result["best_per_class"],
        "git_hash": git_hash,
    }, ckpt)
    (args.output / f"{run_tag}_seed{args.seed}_history.json").write_text(
        json.dumps(result["history"], indent=2), encoding="utf-8"
    )

    # Metadata JSON completo para auditoria da dissertação
    import datetime
    metadata = {
        "config_id": args.config_id,
        "run_tag": run_tag,
        "seed": args.seed,
        "git_hash": git_hash,
        "timestamp": datetime.datetime.now().isoformat(),
        "dataset": str(getattr(args, "dataset_root", "unknown")),
        "margin": "125" if "margin125" in str(getattr(args, "dataset_root", "")) else "025",
        "backbone": (
            clip_model_id.split("/")[-1].upper().replace("-", "_")
            if args.config_id == "C"
            else siglip_model_id.split("/")[-1]
            if args.config_id == "D"
            else "ConvNeXt-T"
        ),
        "hyperparameters": {
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "lr_backbone": args.lr_backbone,
            "lr_head": args.lr_head,
            "weight_decay": args.weight_decay,
            "head_dropout": args.head_dropout,
            "label_smoothing": args.label_smoothing,
            "use_quantile_norm": getattr(args, "use_quantile_norm", False),
            "quantile_bins": getattr(args, "quantile_bins", None),
            "use_text_conditioning": getattr(args, "use_text_conditioning", False),
            "clip_film_block": getattr(args, "clip_film_block", None),
        },
        "results": {
            "best_val_f1_macro": result["best_val_f1_macro"],
            "best_epoch": result["best_epoch"],
            "best_per_class_f1": result["best_per_class"],
            "total_epochs_run": len(result["history"]),
            "elapsed_seconds": round(elapsed, 1),
        },
        "checkpoint": str(ckpt),
    }
    (args.output / f"{run_tag}_seed{args.seed}_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    logger.info(
        "config=%s run_tag=%s seed=%d best_val_f1_macro=%.4f best_epoch=%d tempo=%.1fs git=%s ckpt=%s",
        args.config_id, run_tag, args.seed, result["best_val_f1_macro"],
        result["best_epoch"], elapsed, git_hash, ckpt,
    )
    logger.info(
        "best_f1_per_class: %s",
        " ".join(f"{k}={v:.4f}" for k, v in result["best_per_class"].items() if v is not None),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
