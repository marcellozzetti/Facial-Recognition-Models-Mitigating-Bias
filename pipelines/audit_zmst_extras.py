"""Gráficos complementares para auditoria z_mst.

Gera:
  tomedio_violin.png   — violin de tom_medio por grupo (distribuição contínua)
  intragroup_std.png   — heatmap de std(p_dim) por grupo (variação intra-grupo)
  tsne_zmst.png        — t-SNE 2D do espaço z_mst (10k subsample)

Uso:
    python -I pipelines/audit_zmst_extras.py \
        --parquet outputs/etapa1/fairface_train_mst.parquet \
        --labels  data/raw/fairface/train_labels.csv \
        --output  outputs/etapa1/zmst_audit_deep
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("pipelines.audit_zmst_extras")

RACE_ORDER = [
    "Black", "Indian", "Latino_Hispanic",
    "Southeast Asian", "East Asian", "Middle Eastern", "White",
]
RACE_SHORT = {
    "Black": "Black", "Indian": "Indian", "Middle Eastern": "M.East.",
    "Latino_Hispanic": "Latino", "Southeast Asian": "SE Asian",
    "East Asian": "E Asian", "White": "White",
}
RACE_COLORS = {
    "Black":          "#E07A38",
    "Indian":         "#5B8FD4",
    "Latino_Hispanic":"#2E9460",
    "Southeast Asian":"#A96FCC",
    "East Asian":     "#E06060",
    "Middle Eastern": "#4A7BBE",
    "White":          "#C9A227",
}
P_COLS = [f"p_{i}" for i in range(1, 11)]


def load_data(parquet: Path, labels: Path) -> pd.DataFrame:
    mst = pd.read_parquet(parquet)
    lbl = pd.read_csv(labels)
    mst = mst.rename(columns={"path": "file"}) if "path" in mst.columns else mst
    df  = lbl[["file", "race"]].merge(mst[["file"] + P_COLS], on="file", how="inner")
    Z   = df[P_COLS].values.astype(np.float64)
    df["tom_medio"] = (Z * np.arange(1, 11)).sum(axis=1)
    return df


def fig_violin(df: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    races  = [r for r in RACE_ORDER if r in df["race"].unique()]
    data   = [df.loc[df["race"] == r, "tom_medio"].values for r in races]
    labels = [RACE_SHORT[r] for r in races]
    colors = [RACE_COLORS[r] for r in races]

    fig, ax = plt.subplots(figsize=(10, 5))
    parts = ax.violinplot(data, positions=range(1, len(races)+1),
                          showmedians=True, showextrema=True, widths=0.7)
    for pc, c in zip(parts["bodies"], colors):
        pc.set_facecolor(c)
        pc.set_alpha(0.65)
        pc.set_edgecolor("#333")
        pc.set_linewidth(0.8)
    parts["cmedians"].set_color("#111")
    parts["cmedians"].set_linewidth(2)
    parts["cbars"].set_linewidth(0.8)
    parts["cmaxes"].set_linewidth(0.8)
    parts["cmins"].set_linewidth(0.8)

    # medians annotation
    for i, d in enumerate(data):
        med = np.median(d)
        ax.text(i+1, med + 0.08, f"{med:.2f}", ha="center", va="bottom",
                fontsize=8, fontweight="bold", color="#111")

    ax.set_xticks(range(1, len(labels)+1))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_yticks(range(1, 11))
    ax.set_ylabel("Tom médio previsto (escala Monk 1–10)", fontsize=10)
    ax.set_title("Distribuição contínua do tom de pele previsto por grupo racial\n"
                 "(largura do violin = densidade; linha central = mediana)", fontsize=11)
    ax.set_ylim(0.5, 10.5)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(out / "tomedio_violin.png", dpi=130, bbox_inches="tight")
    import matplotlib.pyplot as _plt; _plt.close(fig)
    logger.info("tomedio_violin.png salvo")


def fig_intragroup_std(df: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    races  = [r for r in RACE_ORDER if r in df["race"].unique()]
    matrix = np.zeros((len(races), 10))
    for i, r in enumerate(races):
        Z_r = df.loc[df["race"] == r, P_COLS].values.astype(np.float64)
        matrix[i] = Z_r.std(axis=0)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    im = ax.imshow(matrix, aspect="auto", cmap="Blues", vmin=0)
    ax.set_xticks(range(10))
    ax.set_xticklabels([f"p_{i}" for i in range(1, 11)], fontsize=9)
    ax.set_yticks(range(len(races)))
    ax.set_yticklabels([RACE_SHORT[r] for r in races], fontsize=10)
    ax.set_xlabel("Dimensão do vetor z_mst", fontsize=10)
    ax.set_title("Desvio-padrão intra-grupo de z_mst por dimensão\n"
                 "(valores maiores = mais variação de tom de pele dentro do grupo)", fontsize=11)

    for i in range(len(races)):
        for j in range(10):
            v = matrix[i, j]
            ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                    fontsize=7.5, color="white" if v > matrix.max()*0.6 else "#222")

    plt.colorbar(im, ax=ax, label="Std intra-grupo")
    fig.tight_layout()
    fig.savefig(out / "intragroup_std.png", dpi=130, bbox_inches="tight")
    import matplotlib.pyplot as _plt; _plt.close(fig)
    logger.info("intragroup_std.png salvo")


def fig_tsne(df: pd.DataFrame, out: Path, n_sample: int = 8000) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA

    races = [r for r in RACE_ORDER if r in df["race"].unique()]
    # subsample equilibrado por grupo
    per_group = n_sample // len(races)
    parts = []
    for r in races:
        sub = df[df["race"] == r].sample(min(per_group, (df["race"] == r).sum()),
                                          random_state=42)
        parts.append(sub)
    sample = pd.concat(parts, ignore_index=True)

    Z = sample[P_COLS].values.astype(np.float64)
    # PCA para 5 dims (acelera t-SNE)
    pca5 = PCA(n_components=5, random_state=42).fit_transform(Z)
    logger.info("PCA 5D pronto, rodando t-SNE...")
    tsne = TSNE(n_components=2, perplexity=40, n_iter=600, random_state=42,
                n_jobs=1, learning_rate="auto", init="pca")
    emb  = tsne.fit_transform(pca5)
    logger.info("t-SNE concluído")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # painel esquerdo: colorido por grupo racial
    for r in races:
        mask = sample["race"] == r
        axes[0].scatter(emb[mask, 0], emb[mask, 1],
                        s=4, alpha=0.4, color=RACE_COLORS[r],
                        label=RACE_SHORT[r], linewidths=0)
    axes[0].set_title("t-SNE do z_mst — cor por grupo racial", fontsize=11)
    axes[0].legend(markerscale=3, fontsize=9, loc="best")
    axes[0].set_xticks([]); axes[0].set_yticks([])
    axes[0].set_xlabel("t-SNE 1"); axes[0].set_ylabel("t-SNE 2")

    # painel direito: colorido por tom médio (escalar)
    tom = sample["tom_medio"].values
    sc  = axes[1].scatter(emb[:, 0], emb[:, 1],
                          s=4, alpha=0.5, c=tom,
                          cmap="YlOrBr", vmin=1, vmax=10, linewidths=0)
    plt.colorbar(sc, ax=axes[1], label="Tom médio previsto")
    axes[1].set_title("t-SNE do z_mst — cor por tom médio previsto", fontsize=11)
    axes[1].set_xticks([]); axes[1].set_yticks([])
    axes[1].set_xlabel("t-SNE 1"); axes[1].set_ylabel("t-SNE 2")

    fig.suptitle(f"Projeção t-SNE do espaço z_mst (10 dims → 2D, {len(sample):,} amostras)",
                 fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(out / "tsne_zmst.png", dpi=120, bbox_inches="tight")
    import matplotlib.pyplot as _plt; _plt.close(fig)
    logger.info("tsne_zmst.png salvo")


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="outputs/etapa1/fairface_train_mst.parquet")
    ap.add_argument("--labels",  default="data/raw/fairface/train_labels.csv")
    ap.add_argument("--output",  default="outputs/etapa1/zmst_audit_deep")
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    logger.info("Carregando dados...")
    df = load_data(Path(args.parquet), Path(args.labels))
    logger.info("  %d imagens, %d grupos", len(df), df["race"].nunique())

    logger.info("1/3 Violin tom_medio...")
    fig_violin(df, out)

    logger.info("2/3 Std intra-grupo...")
    fig_intragroup_std(df, out)

    logger.info("3/3 t-SNE (8 k amostras)...")
    fig_tsne(df, out)

    logger.info("Concluído → %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
