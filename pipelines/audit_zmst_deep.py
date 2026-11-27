"""Auditoria aprofundada do vetor z_mst — confiabilidade do extrator MST.

Análises:
  1. Entropia de Shannon por grupo (H alto = vetor difuso/pouco informativo)
  2. Tom dominante (argmax) por grupo — distribuição esperada vs observada
  3. Confiança max(z) por grupo — o modelo tem certeza?
  4. Cobertura por tom (1-10) — toms escuros são subrepresentados?
  5. Casos atípicos: imagens com tom previsto extremo para o grupo

Saídas: outputs/etapa1/zmst_audit_deep/
  entropy_by_group.png
  argmax_heatmap.png
  maxprob_by_group.png
  tone_coverage.png
  atypical_grid.png
  audit_stats.csv

Uso:
    python -I pipelines/audit_zmst_deep.py \
        --parquet  outputs/etapa1/fairface_train_mst.parquet \
        --labels   data/raw/fairface/train_labels.csv \
        --images   data/raw/bucket/fairface-img-margin025 \
        --output   outputs/etapa1/zmst_audit_deep
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

logger = logging.getLogger("pipelines.audit_zmst_deep")

RACE_ORDER = [
    "Black", "Indian", "Middle Eastern", "Latino_Hispanic",
    "Southeast Asian", "East Asian", "White",
]
RACE_SHORT = {
    "Black": "Black", "Indian": "Indian", "Middle Eastern": "M.East.",
    "Latino_Hispanic": "Latino", "Southeast Asian": "SE Asian",
    "East Asian": "E Asian", "White": "White",
}
P_COLS = [f"p_{i}" for i in range(1, 11)]

MST_COLORS = [
    "#F6D9C4", "#F2C9A8", "#E8B990", "#D4A070",
    "#C08050", "#A06030", "#804820", "#603010",
    "#401808", "#200808",
]

# Para cada grupo, faixa "esperada" de toms (baseada na literatura)
# Usada apenas para identificar casos atípicos — NÃO é ground truth
EXPECTED_RANGE: dict[str, tuple[int, int]] = {
    "White":          (1, 4),
    "East Asian":     (1, 4),
    "Southeast Asian":(2, 5),
    "Latino_Hispanic":(2, 6),
    "Middle Eastern": (2, 5),
    "Indian":         (3, 7),
    "Black":          (5, 10),
}


def load_data(parquet: Path, labels: Path) -> pd.DataFrame:
    mst = pd.read_parquet(parquet)
    lbl = pd.read_csv(labels)
    # harmonize path key
    mst = mst.rename(columns={"path": "file"}) if "path" in mst.columns else mst
    df = lbl[["file", "race"]].merge(mst[["file"] + P_COLS], on="file", how="inner")
    Z = df[P_COLS].values.astype(np.float64)
    df["argmax_tone"] = Z.argmax(axis=1) + 1          # 1-10
    df["max_prob"]    = Z.max(axis=1)
    # Shannon entropy (bits)
    eps = 1e-12
    df["entropy"] = -(Z * np.log2(Z + eps)).sum(axis=1)
    df["tom_medio"] = (Z * np.arange(1, 11)).sum(axis=1)
    return df


def fig_entropy(df: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    fig, ax = plt.subplots(figsize=(9, 4.5))
    races = [r for r in RACE_ORDER if r in df["race"].unique()]
    data  = [df.loc[df["race"] == r, "entropy"].values for r in races]
    labels = [RACE_SHORT[r] for r in races]

    bp = ax.boxplot(data, patch_artist=True, medianprops=dict(color="#1F4E8C", linewidth=2),
                    whiskerprops=dict(linewidth=1.2), capprops=dict(linewidth=1.2),
                    flierprops=dict(marker=".", markersize=2, alpha=0.3, color="#888"))
    colors = ["#E07A38", "#5B8FD4", "#2E9460", "#A96FCC", "#E06060", "#4A7BBE", "#C9A227"]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Entropia de Shannon (bits)", fontsize=10)
    ax.set_title("Entropia do z_mst por grupo racial\n(H baixo = vetor peaky/confiante; H alto = difuso)", fontsize=11)
    ax.set_ylim(bottom=0)
    ax.axhline(np.log2(10), color="#aaa", linestyle="--", linewidth=1, label="máx (uniforme)")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "entropy_by_group.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info("entropy_by_group.png salvo")


def fig_argmax_heatmap(df: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    races  = [r for r in RACE_ORDER if r in df["race"].unique()]
    matrix = np.zeros((len(races), 10), dtype=float)
    for i, r in enumerate(races):
        sub = df.loc[df["race"] == r, "argmax_tone"]
        for t in range(1, 11):
            matrix[i, t - 1] = (sub == t).sum()
        matrix[i] /= matrix[i].sum()   # proporção

    fig, ax = plt.subplots(figsize=(11, 4))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrBr", vmin=0, vmax=matrix.max())
    ax.set_xticks(range(10))
    ax.set_xticklabels([str(i) for i in range(1, 11)], fontsize=10)
    ax.set_yticks(range(len(races)))
    ax.set_yticklabels([RACE_SHORT[r] for r in races], fontsize=10)
    ax.set_xlabel("Tom dominante previsto (argmax p_i)", fontsize=10)
    ax.set_title("Distribuição do tom dominante previsto (argmax) por grupo racial\n(proporção de imagens)", fontsize=11)

    for i in range(len(races)):
        for j in range(10):
            v = matrix[i, j]
            ax.text(j, i, f"{v:.2f}" if v >= 0.03 else "", ha="center", va="center",
                    fontsize=8, color="white" if v > 0.4 else "#333")

    plt.colorbar(im, ax=ax, label="Proporção")
    fig.tight_layout()
    fig.savefig(out / "argmax_heatmap.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info("argmax_heatmap.png salvo")


def fig_maxprob(df: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    races  = [r for r in RACE_ORDER if r in df["race"].unique()]
    data   = [df.loc[df["race"] == r, "max_prob"].values for r in races]
    labels = [RACE_SHORT[r] for r in races]

    bp = ax.boxplot(data, patch_artist=True, medianprops=dict(color="#1F4E8C", linewidth=2),
                    whiskerprops=dict(linewidth=1.2), capprops=dict(linewidth=1.2),
                    flierprops=dict(marker=".", markersize=2, alpha=0.3, color="#888"))
    colors = ["#E07A38", "#5B8FD4", "#2E9460", "#A96FCC", "#E06060", "#4A7BBE", "#C9A227"]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("max(z) — probabilidade do tom dominante", fontsize=10)
    ax.set_title("Confiança do extrator MST por grupo racial\n(max(z) alto = extrator mais certo)", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.axhline(0.5, color="#aaa", linestyle="--", linewidth=1, label="max=0.5")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "maxprob_by_group.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info("maxprob_by_group.png salvo")


def fig_tone_coverage(df: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = df["argmax_tone"].value_counts().sort_index()
    tones  = range(1, 11)
    vals   = [counts.get(t, 0) for t in tones]
    total  = sum(vals)

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(tones, vals, color=MST_COLORS, edgecolor="#555", linewidth=0.6)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 150,
                f"{v/total*100:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(list(tones))
    ax.set_xlabel("Tom dominante previsto (Monk 1–10)", fontsize=10)
    ax.set_ylabel("Nº de imagens (treino)", fontsize=10)
    ax.set_title("Cobertura do dataset por tom dominante previsto\n(distribuição agregada, 86 744 imagens)", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "tone_coverage.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info("tone_coverage.png salvo")


def find_atypical(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for race, (lo, hi) in EXPECTED_RANGE.items():
        sub = df[df["race"] == race].copy()
        # casos abaixo do mínimo esperado
        below = sub[sub["argmax_tone"] < lo].sort_values("max_prob", ascending=False).head(6)
        below["atypical_dir"] = "abaixo"
        # casos acima do máximo esperado
        above = sub[sub["argmax_tone"] > hi].sort_values("max_prob", ascending=False).head(6)
        above["atypical_dir"] = "acima"
        rows.extend([below, above])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def fig_atypical_grid(df_at: pd.DataFrame, images_root: Path, out: Path) -> None:
    if df_at.empty:
        logger.info("Nenhum caso atípico encontrado — sem grid")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    sample = df_at.sample(min(24, len(df_at)), random_state=42).reset_index(drop=True)
    ncols  = 6
    nrows  = int(np.ceil(len(sample) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.2, nrows * 2.6))
    axes = np.array(axes).reshape(-1)

    for i, (_, row) in enumerate(sample.iterrows()):
        ax = axes[i]
        img_path = images_root / row["file"]
        try:
            img = Image.open(img_path).convert("RGB")
            ax.imshow(img)
        except Exception:
            ax.set_facecolor("#ddd")
        dom = int(row["argmax_tone"])
        mxp = float(row["max_prob"])
        race = RACE_SHORT.get(row["race"], row["race"])
        exp_lo, exp_hi = EXPECTED_RANGE[row["race"]]
        ax.set_title(f"{race}\ntom={dom} (esp {exp_lo}-{exp_hi})\nmax={mxp:.2f}",
                     fontsize=7.5, pad=3)
        ax.axis("off")
        # borda colorida por direção
        color = "#E06060" if row["atypical_dir"] == "abaixo" else "#2E9460"
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2)
            spine.set_visible(True)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Casos atípicos — tom previsto fora da faixa esperada para o grupo\n"
                 "(verde = tom mais escuro que esperado; vermelho = mais claro que esperado)",
                 fontsize=10, y=1.01)
    fig.tight_layout()
    fig.savefig(out / "atypical_grid.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("atypical_grid.png salvo (%d casos)", len(sample))


def save_stats(df: pd.DataFrame, out: Path) -> None:
    races = [r for r in RACE_ORDER if r in df["race"].unique()]
    rows  = []
    for r in races:
        sub = df[df["race"] == r]
        rows.append({
            "race":           r,
            "n":              len(sub),
            "entropy_mean":   sub["entropy"].mean(),
            "entropy_median": sub["entropy"].median(),
            "max_prob_mean":  sub["max_prob"].mean(),
            "max_prob_median":sub["max_prob"].median(),
            "tom_medio_mean": sub["tom_medio"].mean(),
            "argmax_mode":    int(sub["argmax_tone"].mode()[0]),
            "pct_peaky":      float((sub["max_prob"] >= 0.5).mean()),  # fração com max≥0.5
        })
    stats = pd.DataFrame(rows)
    stats.to_csv(out / "audit_stats.csv", index=False, float_format="%.4f")
    logger.info("audit_stats.csv salvo")
    # log resumo
    logger.info("\n%s", stats.to_string(index=False))


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet",  default="outputs/etapa1/fairface_train_mst.parquet")
    ap.add_argument("--labels",   default="data/raw/fairface/train_labels.csv")
    ap.add_argument("--images",   default="data/raw/bucket/fairface-img-margin025")
    ap.add_argument("--output",   default="outputs/etapa1/zmst_audit_deep")
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    logger.info("Carregando dados...")
    df = load_data(Path(args.parquet), Path(args.labels))
    logger.info("  %d imagens carregadas, %d grupos", len(df), df["race"].nunique())

    logger.info("1/5 Entropia por grupo...")
    fig_entropy(df, out)

    logger.info("2/5 Heatmap argmax...")
    fig_argmax_heatmap(df, out)

    logger.info("3/5 Confiança max(z)...")
    fig_maxprob(df, out)

    logger.info("4/5 Cobertura por tom...")
    fig_tone_coverage(df, out)

    logger.info("5/5 Grid de casos atípicos...")
    df_at = find_atypical(df)
    fig_atypical_grid(df_at, Path(args.images), out)

    logger.info("Salvando estatísticas...")
    save_stats(df, out)

    logger.info("Auditoria concluída → %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
