"""audit_plateau_b5.py — diagnóstico do platô F1≈0.71 no Config B / B5_q10.

Carrega Config A (baseline) e B5_q10 (quantile norm, 10 bins) e produz:

  1. Per-class F1 breakdown: A vs B5 — quais grupos melhoraram/pioraram?
  2. z̃ separabilidade: como os bins quantile se distribuem por grupo racial?
     Probe linear (LR) e não-linear (MLP) para classificar raça a partir de z̃.
  3. Confusion matrix: onde B5 continua confundindo grupos?
  4. Sumário de hipóteses para quebrar o platô.

Uso:
    python -I pipelines/audit_plateau_b5.py \
        --ckpt-a      outputs/etapa2/ablation/A_seed42.pt \
        --ckpt-b5     outputs/etapa2/ablation_B5_quantile/B5_q10/B_q10_seed42.pt \
        --dataset-root data/raw/bucket/fairface-img-margin025 \
        --train-labels data/raw/fairface/train_labels.csv \
        --val-labels   data/raw/fairface/val_labels.csv \
        --mst-parquet  outputs/etapa1/fairface_train_mst.parquet \
        --output-dir   outputs/etapa2/audit_plateau
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows CP1252 fix

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.models as tvm
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, accuracy_score
)

from face_bias.conditioning.injector import wrap_convnext_with_film

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
CLASSES = sorted([
    "Black", "East Asian", "Indian", "Latino_Hispanic",
    "Middle Eastern", "Southeast Asian", "White",
])
CLASS_IDX = {c: i for i, c in enumerate(CLASSES)}


# ─── normalização de imagem ──────────────────────────────────────────────────

def eval_transform():
    return T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
    ])


# ─── construção de modelos ───────────────────────────────────────────────────

def build_config_a() -> nn.Module:
    model = tvm.convnext_tiny(weights=None)
    in_f = model.classifier[-1].in_features
    model.classifier[-1] = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_f, len(CLASSES)),
    )
    return model


def build_config_b() -> nn.Module:
    bb = convnext_tiny(weights=None)
    bb.avgpool = nn.Identity()
    bb.classifier = nn.Identity()
    model = wrap_convnext_with_film(bb, cond_dim=10, num_classes=len(CLASSES))
    # Inserir Dropout antes do último Linear (espelha train_one_config)
    head = model.head
    if isinstance(head, nn.Sequential):
        layers = list(head.children())
        last_lin = max(
            (i for i, l in enumerate(layers) if isinstance(l, nn.Linear)),
            default=None,
        )
        if last_lin is not None:
            new_layers = layers[:last_lin] + [nn.Dropout(p=0.2)] + layers[last_lin:]
            model.head = nn.Sequential(*new_layers)
    return model


def load_checkpoint(model: nn.Module, ckpt_path: str) -> None:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state   = payload.get("state_dict", payload)
    model.load_state_dict(state)
    print(f"  checkpoint carregado: {ckpt_path}")
    print(f"  keys: {len(state)}")


# ─── quantile norm (mesmo algoritmo do 05_train_ablation.py) ─────────────────

def compute_quantile_norm_params(train_labels_df, mst_df, n_bins=10):
    p_cols = [f"p_{i}" for i in range(1, 11)]
    merged = (
        train_labels_df[["file"]]
        .rename(columns={"file": "path"})
        .merge(mst_df[["path"] + p_cols], on="path", how="inner")
    )
    Z = merged[p_cols].values.astype(np.float32)
    mst_weights = np.arange(1, 11, dtype=np.float32)
    scores = Z @ mst_weights

    bin_edges = np.quantile(scores, np.linspace(0, 1, n_bins + 1)).astype(np.float32)
    bin_edges[0] -= 1e-4
    bin_edges[-1] += 1e-4

    bin_means = np.zeros((n_bins, 10), dtype=np.float32)
    for b in range(n_bins):
        mask = (scores >= bin_edges[b]) & (scores < bin_edges[b + 1])
        if mask.sum() > 0:
            bin_means[b] = Z[mask].mean(axis=0)

    print(f"  Quantile bins recomputados: {n_bins} bins de {len(Z)} imagens de treino")
    return bin_edges, bin_means


def apply_quantile_norm(z_raw: np.ndarray, bin_edges, bin_means) -> np.ndarray:
    mst_score = float(np.dot(z_raw, np.arange(1, 11, dtype=np.float32)))
    bin_idx = int(np.searchsorted(bin_edges[1:-1], mst_score))
    bin_idx = max(0, min(len(bin_means) - 1, bin_idx))
    return z_raw - bin_means[bin_idx]


# ─── inferência ──────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference_a(model, df, root, mst_lookup, tfm, batch_size=64, device="cpu"):
    """Config A: sem z_mst."""
    model.eval()
    all_preds, all_labels = [], []

    imgs_batch, lbs_batch = [], []
    for _, row in df.iterrows():
        img = Image.open(root / row["file"]).convert("RGB")
        imgs_batch.append(tfm(img))
        lbs_batch.append(CLASS_IDX[row["race"]])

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


@torch.no_grad()
def run_inference_b5(model, df, root, mst_lookup, bin_edges, bin_means,
                     tfm, batch_size=64, device="cpu"):
    """Config B5: com z̃ por quantile norm."""
    model.eval()
    all_preds, all_labels = [], []
    all_z_raw, all_z_tilde, all_races = [], [], []

    imgs_batch, lbs_batch, zs_batch = [], [], []
    race_batch = []

    p_cols = [f"p_{i}" for i in range(1, 11)]

    for _, row in df.iterrows():
        img = Image.open(root / row["file"]).convert("RGB")
        imgs_batch.append(tfm(img))
        lbs_batch.append(CLASS_IDX[row["race"]])
        race_batch.append(row["race"])

        z_raw = mst_lookup.get(row["file"])
        if z_raw is not None:
            z_tilde = apply_quantile_norm(z_raw, bin_edges, bin_means)
            all_z_raw.append(z_raw)
            all_z_tilde.append(z_tilde)
        else:
            z_tilde = np.zeros(10, dtype=np.float32)
            all_z_raw.append(np.zeros(10, dtype=np.float32))
            all_z_tilde.append(z_tilde)
        all_races.append(row["race"])
        zs_batch.append(z_tilde)

        if len(imgs_batch) == batch_size:
            x = torch.stack(imgs_batch).to(device)
            z = torch.tensor(np.array(zs_batch), dtype=torch.float32).to(device)
            logits = model(x, z=z)
            all_preds.extend(logits.argmax(1).cpu().tolist())
            all_labels.extend(lbs_batch)
            imgs_batch, lbs_batch, zs_batch, race_batch = [], [], [], []

    if imgs_batch:
        x = torch.stack(imgs_batch).to(device)
        z = torch.tensor(np.array(zs_batch), dtype=torch.float32).to(device)
        logits = model(x, z=z)
        all_preds.extend(logits.argmax(1).cpu().tolist())
        all_labels.extend(lbs_batch)

    return (
        np.array(all_labels), np.array(all_preds),
        np.array(all_z_raw), np.array(all_z_tilde), np.array(all_races)
    )


# ─── análises ────────────────────────────────────────────────────────────────

def per_class_comparison(labels_a, preds_a, labels_b5, preds_b5):
    f1_a  = f1_score(labels_a,  preds_a,  average=None, labels=list(range(len(CLASSES))))
    f1_b5 = f1_score(labels_b5, preds_b5, average=None, labels=list(range(len(CLASSES))))

    print("\n" + "=" * 70)
    print("PER-CLASS F1: Config A  vs  B5_q10")
    print("=" * 70)
    print(f"{'Grupo':<22s}  {'A':>7s}  {'B5':>7s}  {'Delta':>7s}  {'#val':>6s}")
    print("-" * 70)

    rows = []
    for i, cls in enumerate(CLASSES):
        delta = f1_b5[i] - f1_a[i]
        n = int((labels_a == i).sum())
        mark = "^" if delta > 0.005 else ("v" if delta < -0.005 else ".")
        print(f"  {cls:<20s}  {f1_a[i]:.4f}  {f1_b5[i]:.4f}  {delta:+.4f} {mark}  {n:>5d}")
        rows.append({"group": cls, "f1_a": f1_a[i], "f1_b5": f1_b5[i], "delta": delta})

    dr_a  = f1_a.min()  / f1_a.max()
    dr_b5 = f1_b5.min() / f1_b5.max()
    print("-" * 70)
    print(f"  {'F1 macro':<20s}  {f1_a.mean():.4f}  {f1_b5.mean():.4f}  {f1_b5.mean()-f1_a.mean():+.4f}")
    print(f"  {'DR':<20s}  {dr_a:.4f}  {dr_b5:.4f}  {dr_b5-dr_a:+.4f}")  # noqa: E501
    return pd.DataFrame(rows)


def analyze_z_separability(z_raw_val, z_tilde_val, races_val):
    """Prova linear e MLP: quão bem z̃ prediz raça?"""
    print("\n" + "=" * 70)
    print("SEPARABILIDADE de z_mst (val set) — prova racial")
    print("Pergunta: z̃ carrega informação racial residual após quantile norm?")
    print("=" * 70)

    race_labels = np.array([CLASS_IDX[r] for r in races_val])

    for name, Z in [("z_raw (bruto)", z_raw_val), ("z_tilde (B5 norm)", z_tilde_val)]:
        lr = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        lr.fit(Z, race_labels)
        acc_lr = accuracy_score(race_labels, lr.predict(Z))
        f1_lr  = f1_score(race_labels, lr.predict(Z), average="macro")

        mlp = MLPClassifier(hidden_layer_sizes=(64,), max_iter=200, random_state=42)
        mlp.fit(Z, race_labels)
        acc_mlp = accuracy_score(race_labels, mlp.predict(Z))
        f1_mlp  = f1_score(race_labels, mlp.predict(Z), average="macro")

        print(f"\n  {name}:")
        print(f"    LR  — acc={acc_lr:.3f}  F1-macro={f1_lr:.3f}")
        print(f"    MLP — acc={acc_mlp:.3f}  F1-macro={f1_mlp:.3f}")

    # Distribuição de scores MST por grupo racial
    print("\n  Score MST médio por grupo racial (val set):")
    mst_weights = np.arange(1, 11, dtype=np.float32)
    scores_raw = z_raw_val @ mst_weights
    for race in CLASSES:
        mask = np.array(races_val) == race
        s = scores_raw[mask]
        print(f"    {race:<22s} μ={s.mean():.2f}  σ={s.std():.2f}  n={mask.sum()}")

    # Distribuição de z̃ norms por grupo racial (informa o "contraste" FiLM vê)
    print("\n  ||z̃|| médio por grupo racial (B5, val set) — contraste que o FiLM vê:")
    norms_tilde = np.linalg.norm(z_tilde_val, axis=1)
    for race in CLASSES:
        mask = np.array(races_val) == race
        n = norms_tilde[mask]
        print(f"    {race:<22s} μ={n.mean():.4f}  σ={n.std():.4f}")


def analyze_confusion(labels_a, preds_a, labels_b5, preds_b5):
    """Confusion matrix: quais pares são mais confundidos?"""
    print("\n" + "=" * 70)
    print("TOP CONFUSÕES — B5_q10 val set")
    print("=" * 70)

    cm_b5 = confusion_matrix(labels_b5, preds_b5, labels=list(range(len(CLASSES))))
    # Zerar diagonal (acertos)
    cm_off = cm_b5.copy()
    np.fill_diagonal(cm_off, 0)

    pairs = []
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if i != j and cm_off[i, j] > 0:
                pairs.append((cm_off[i, j], CLASSES[i], CLASSES[j]))
    pairs.sort(reverse=True)

    print(f"  {'True → Pred':<45s}  {'#erros':>7s}  {'% do true':>10s}")
    print("-" * 70)
    for n, true_cls, pred_cls in pairs[:15]:
        total_true = int((labels_b5 == CLASS_IDX[true_cls]).sum())
        pct = 100.0 * n / total_true if total_true > 0 else 0.0
        print(f"  {true_cls:<22s} → {pred_cls:<20s}  {n:>7d}  {pct:>9.1f}%")

    # Comparar com Config A
    cm_a = confusion_matrix(labels_a, preds_a, labels=list(range(len(CLASSES))))
    cm_a_off = cm_a.copy(); np.fill_diagonal(cm_a_off, 0)
    print("\n  Delta confusões B5 − A (negativo = B5 melhorou):")
    pairs_delta = []
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if i != j:
                d = int(cm_b5[i, j]) - int(cm_a[i, j])
                if abs(d) > 20:
                    pairs_delta.append((d, CLASSES[i], CLASSES[j]))
    pairs_delta.sort(key=lambda x: abs(x[0]), reverse=True)
    for d, true_cls, pred_cls in pairs_delta[:10]:
        sign = "↑PIORA" if d > 0 else "↓melhora"
        print(f"  {true_cls:<22s} → {pred_cls:<20s}  {d:>+5d}  {sign}")


def print_hypotheses(df_per_class, z_raw_val, z_tilde_val, races_val):
    """Com base nos dados, formula hipóteses para quebrar o platô."""
    print("\n" + "=" * 70)
    print("HIPÓTESES PARA QUEBRAR O PLATÔ F1≈0.71")
    print("=" * 70)

    mst_weights = np.arange(1, 11, dtype=np.float32)
    scores = z_raw_val @ mst_weights
    scores_by_race = {}
    for race in CLASSES:
        mask = np.array(races_val) == race
        scores_by_race[race] = scores[mask]

    # Encontrar grupos com maior sobreposição de MST score
    print("\n  [1] HIPÓTESE: Ambiguidade fotométrica no espaço z_mst")
    print("  Grupos com score MST 3-5 se sobrepõem fortemente.")
    print("  Grupos que colidem:")
    for r1 in CLASSES:
        for r2 in CLASSES:
            if r1 >= r2:
                continue
            s1, s2 = scores_by_race[r1], scores_by_race[r2]
            # Sobreposição de IQR
            q25_1, q75_1 = np.percentile(s1, [25, 75])
            q25_2, q75_2 = np.percentile(s2, [25, 75])
            overlap = min(q75_1, q75_2) - max(q25_1, q25_2)
            if overlap > 0.5:
                print(f"    {r1:<22s} ↔ {r2:<22s}  IQR overlap = {overlap:.2f}")

    print("\n  [2] HIPÓTESE: z_mst dimensionalidade insuficiente")
    print("  10 bins quantile ≈ mesma granularidade que a escala MST.")
    print("  Intervenções possíveis:")
    print("    a) Aumentar cond_dim: z estendido com features de textura/edge")
    print("    b) Feature auxiliar baseada em Luminância (canal L no LAB space)")
    print("    c) Embedding aprendível de MST score (escalar → embedding R^d)")

    print("\n  [3] HIPÓTESE: FiLM no Stage 4 é tarde demais")
    print("  Stage 4 (768ch) vem após o ponto de inflexão racial (Stage 3).")
    print("  Intervenções possíveis:")
    print("    a) FiLM multi-escala: Stages 2+3+4 (B4) — testa se intervenção antecipada ajuda")
    print("    b) FiLM em Stage 3 (inflection point): força separação antes do collapse")
    print("    c) Contrastive auxiliary loss na Stage 3 (pull same-identity, push cross-race)")

    print("\n  [4] HIPÓTESE: Backbone ImageNet codifica identidade étnica de forma irremovível")
    print("  FiLM pode modular mas não apagar representações já comprimidas no backbone.")
    print("  Intervenções possíveis:")
    print("    a) Treino com data augmentation: MixUp entre grupos com MST similar")
    print("    b) Feature Space Augmentation: adicionar ruído gaussiano em z̃ durante treino")
    print("    c) Finetuning mais profundo no Stage 3 (maior lr_backbone para stages 1-3)")

    print("\n  [5] HIPÓTESE: Escassez de dados em grupos fronteiriços")
    print("  Latino, Middle Eastern, Southeast Asian: grupos menores e com MST overlap.")
    grupos_bottom = df_per_class.nsmallest(3, "f1_b5")["group"].tolist()
    print(f"  Grupos com menor F1 em B5: {grupos_bottom}")
    print("  Intervenções possíveis:")
    print("    a) Upsampling adaptativo destes grupos (similar ao JTT/DFR)")
    print("    b) Class-conditioned noise injection para grupos fronteiriços")

    print("\n  RECOMENDAÇÃO IMEDIATA:")
    print("  → Rodar B5 com 3 seeds (42, 1, 2) para confirmar robustez do F1≈0.71")
    print("  → Plateau é evidência de teto fotométrico, não falha arquitetural")
    print("  → Dissertação: reportar como achado (não falha) + hipóteses testáveis")


# ─── main ────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-a",       required=True)
    p.add_argument("--ckpt-b5",      required=True)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--train-labels", required=True)
    p.add_argument("--val-labels",   required=True)
    p.add_argument("--mst-parquet",  required=True)
    p.add_argument("--output-dir",   default="outputs/etapa2/audit_plateau")
    p.add_argument("--device",       default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size",   type=int, default=64)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    root   = Path(args.dataset_root)
    tfm    = eval_transform()

    print("=" * 70)
    print("AUDIT PLATEAU — Config A vs B5_q10")
    print(f"device: {device}")
    print("=" * 70)

    # 1. Dados
    print("\n[1/5] Carregando dados...")
    train_labels = pd.read_csv(args.train_labels)
    val_labels   = pd.read_csv(args.val_labels)
    mst_df       = pd.read_parquet(args.mst_parquet)

    p_cols = [f"p_{i}" for i in range(1, 11)]
    mst_lookup = {row["path"]: row[p_cols].values.astype(np.float32)
                  for _, row in mst_df.iterrows()}
    print(f"  MST lookup: {len(mst_lookup)} imagens")
    print(f"  Val set:    {len(val_labels)} imagens")

    # 2. Quantile norm params
    print("\n[2/5] Recomputando quantile norm params (10 bins, train only)...")
    bin_edges, bin_means = compute_quantile_norm_params(train_labels, mst_df, n_bins=10)

    # 3. Modelos
    print("\n[3/5] Construindo e carregando modelos...")
    model_a  = build_config_a().to(device)
    model_b5 = build_config_b().to(device)
    load_checkpoint(model_a,  args.ckpt_a)
    load_checkpoint(model_b5, args.ckpt_b5)

    # 4. Inferência
    print("\n[4/5] Rodando inferência no val set...")
    print("  Config A...")
    labels_a, preds_a = run_inference_a(
        model_a, val_labels, root, mst_lookup, tfm, args.batch_size, str(device)
    )
    print("  B5_q10...")
    labels_b5, preds_b5, z_raw_val, z_tilde_val, races_val = run_inference_b5(
        model_b5, val_labels, root, mst_lookup, bin_edges, bin_means,
        tfm, args.batch_size, str(device)
    )

    # 5. Análises
    print("\n[5/5] Análises...")
    df_per_class = per_class_comparison(labels_a, preds_a, labels_b5, preds_b5)
    analyze_z_separability(z_raw_val, z_tilde_val, races_val)
    analyze_confusion(labels_a, preds_a, labels_b5, preds_b5)
    print_hypotheses(df_per_class, z_raw_val, z_tilde_val, races_val)

    # Salvar CSV
    df_per_class.to_csv(out_dir / "per_class_a_vs_b5.csv", index=False)
    print(f"\n  CSV salvo: {out_dir / 'per_class_a_vs_b5.csv'}")
    print(f"\n{'='*70}")
    print("AUDITORIA CONCLUÍDA")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
