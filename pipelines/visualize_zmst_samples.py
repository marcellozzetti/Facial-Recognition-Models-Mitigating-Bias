"""Visualização de amostras z_mst por imagem — auditoria do MST Extrator.

Gera um grid PNG mostrando, para cada grupo racial do FairFace, uma amostra
de faces com seu respectivo vetor z_mst (tom de pele mais claro e mais escuro
dentro do grupo). O objetivo é demonstrar que o extrator captura variação
INTRA-grupo, não apenas distingue entre grupos.

Saídas:
    outputs/etapa1/zmst_audit/zmst_grid_per_race.png   — grid principal
    outputs/etapa1/zmst_audit/zmst_dist_heatmap.png    — heatmap grupo × tom
    outputs/etapa1/zmst_audit/samples/                 — PNGs individuais p/ HTML

Uso:
    python -I pipelines/visualize_zmst_samples.py \\
        --parquet  outputs/etapa1/fairface_train_mst.parquet \\
        --labels   data/raw/fairface/val_labels.csv \\
        --images   data/raw/bucket/fairface-img-margin025 \\
        --output   outputs/etapa1/zmst_audit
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

logger = logging.getLogger("pipelines.visualize_zmst_samples")

MST_LABELS = [str(i) for i in range(1, 11)]
RACE_ORDER = [
    "Black", "White", "East Asian", "Southeast Asian",
    "Indian", "Middle Eastern", "Latino_Hispanic",
]
# Paleta de tons MST: escala de pele do mais claro ao mais escuro
MST_COLORS = [
    "#F6D9C4", "#F2C9A8", "#E8B990", "#D4A070",
    "#C08050", "#A06030", "#804820", "#603010",
    "#401808", "#200808",
]
RACE_DISPLAY = {
    "Latino_Hispanic": "Latino/Hispanic",
    "Southeast Asian": "Southeast Asian",
    "Middle Eastern": "Middle Eastern",
    "East Asian": "East Asian",
}


def _dom_tone(row: pd.Series) -> int:
    """Índice (1-10) do tom dominante (argmax do softmax)."""
    probs = np.array([row[f"p_{i}"] for i in range(1, 11)])
    return int(np.argmax(probs)) + 1


def _weighted_tone(row: pd.Series) -> float:
    """Tom médio ponderado pelas probabilidades."""
    probs = np.array([row[f"p_{i}"] for i in range(1, 11)], dtype=float)
    return float(np.dot(probs, np.arange(1, 11)))


def load_data(parquet_path: Path, labels_path: Path) -> pd.DataFrame:
    mst = pd.read_parquet(parquet_path)
    labels = pd.read_csv(labels_path)
    # labels.file = "val/00001.jpg", mst.path = "val/00001.jpg"
    merged = labels.merge(mst, left_on="file", right_on="path", how="inner")
    merged["dom_tone"] = merged.apply(_dom_tone, axis=1)
    merged["weighted_tone"] = merged.apply(_weighted_tone, axis=1)
    logger.info("Merged: %d imagens com z_mst", len(merged))
    return merged


def pick_samples(df: pd.DataFrame, race: str, n_per_extreme: int = 3) -> pd.DataFrame:
    """Seleciona n_per_extreme amostras de tom mais claro e n_per_extreme de tom mais escuro
    dentro do grupo racial, para demonstrar variação intra-grupo."""
    sub = df[df["race"] == race].copy()
    sub = sub.sort_values("weighted_tone")
    n = min(n_per_extreme, len(sub) // 3)
    light = sub.head(n)
    dark = sub.tail(n)
    return pd.concat([light, dark]).drop_duplicates()


def make_sample_panel(
    img_path: Path,
    z_probs: np.ndarray,
    race: str,
    weighted_tone: float,
    dom_tone: int,
    panel_w: int = 320,
    panel_h: int = 200,
) -> "np.ndarray":
    """Cria um painel combinado: imagem (esquerda) + barras z_mst (direita)."""
    from PIL import Image, ImageDraw, ImageFont

    face_size = panel_h - 20
    bar_area_w = panel_w - face_size - 10
    bar_area_h = panel_h - 30

    # --- face ---
    img = Image.open(img_path).convert("RGB")
    img = img.resize((face_size, face_size), Image.LANCZOS)
    canvas = Image.new("RGB", (panel_w, panel_h), (248, 248, 248))
    canvas.paste(img, (5, 10))

    draw = ImageDraw.Draw(canvas)

    # --- barras z_mst ---
    bar_x0 = face_size + 12
    bar_max_w = bar_area_w - 30
    bar_h = max(10, (bar_area_h - 10) // 10 - 2)
    for i, (p, color) in enumerate(zip(z_probs, MST_COLORS)):
        y = 10 + i * (bar_h + 2)
        bw = max(2, int(p * bar_max_w))
        r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
        is_dom = (i + 1 == dom_tone)
        draw.rectangle([bar_x0, y, bar_x0 + bw, y + bar_h], fill=(r, g, b))
        if is_dom:
            draw.rectangle([bar_x0 - 1, y - 1, bar_x0 + bw + 1, y + bar_h + 1],
                           outline=(30, 30, 30), width=2)
        # tom label
        draw.text((bar_x0 - 10, y + bar_h // 2 - 4), str(i + 1),
                  fill=(80, 80, 80))

    # --- caption ---
    caption = f"Tom médio: {weighted_tone:.1f} · Dom: {dom_tone}"
    draw.text((5, panel_h - 16), caption, fill=(60, 60, 60))

    return np.array(canvas)


def build_grid(df: pd.DataFrame, images_root: Path, out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.gridspec import GridSpec

    races = [r for r in RACE_ORDER if r in df["race"].unique()]
    n_races = len(races)
    # 2 extremos × 3 amostras = 6 colunas por grupo, mas usaremos apenas 4 colunas (2 claros + 2 escuros)
    n_cols = 4
    fig_w = n_cols * 3.2
    fig_h = n_races * 2.4

    fig, axes = plt.subplots(n_races, n_cols, figsize=(fig_w, fig_h))
    if n_races == 1:
        axes = [axes]

    fig.suptitle(
        "Auditoria z_mst — variação intra-grupo de tonalidade de pele\n"
        "(2 imagens mais claras  ←→  2 imagens mais escuras dentro de cada grupo racial)",
        fontsize=11, fontweight="bold", y=0.995
    )

    out_samples = out_dir / "samples"
    out_samples.mkdir(parents=True, exist_ok=True)

    for ri, race in enumerate(races):
        sub = df[df["race"] == race].copy().sort_values("weighted_tone")
        samples = pd.concat([sub.head(2), sub.tail(2)]).drop_duplicates().reset_index(drop=True)

        for ci, (_, row) in enumerate(samples.iterrows()):
            ax = axes[ri][ci]
            img_path = images_root / row["file"]
            if not img_path.exists():
                ax.axis("off")
                ax.text(0.5, 0.5, "imagem\nnão encontrada",
                        ha="center", va="center", transform=ax.transAxes, fontsize=7)
                continue

            from PIL import Image
            img = Image.open(img_path).convert("RGB").resize((112, 112))
            ax.imshow(img)
            ax.axis("off")

            z = np.array([row[f"p_{i}"] for i in range(1, 11)])
            dom = int(np.argmax(z)) + 1
            wt = float(row["weighted_tone"])

            # Barra de tons embaixo da imagem (como inset)
            ax_bar = ax.inset_axes([0, -0.38, 1, 0.3])
            for ti, (p, col) in enumerate(zip(z, MST_COLORS)):
                r, g, b = int(col[1:3], 16) / 255, int(col[3:5], 16) / 255, int(col[5:7], 16) / 255
                bar = ax_bar.bar(ti, p, color=(r, g, b), width=0.9,
                                 edgecolor="black" if (ti + 1 == dom) else "none",
                                 linewidth=1.5 if (ti + 1 == dom) else 0)
            ax_bar.set_xlim(-0.5, 9.5)
            ax_bar.set_ylim(0, max(z) * 1.3)
            ax_bar.set_xticks(range(10))
            ax_bar.set_xticklabels([str(i) for i in range(1, 11)], fontsize=6)
            ax_bar.set_yticks([])
            ax_bar.spines[:].set_visible(False)
            ax_bar.set_title(f"Tom={dom} · μ={wt:.1f}", fontsize=7, pad=1)

            # Salva PNG individual
            sample_name = f"{race.replace(' ', '_').replace('/', '_')}_ci{ci}_dom{dom}.png"
            from PIL import Image as PILImage
            img.save(out_samples / sample_name)

        race_lbl = RACE_DISPLAY.get(race, race)
        # set_ylabel não funciona com axis("off") — usa fig.text com posição manual
        row_center_y = 1.0 - (ri + 0.55) / n_races
        fig.text(0.01, row_center_y, race_lbl, ha="left", va="center",
                 fontsize=9, fontweight="bold", color="#1a1a2e",
                 rotation=90, transform=fig.transFigure)

    # Cabeçalhos de coluna
    col_labels = ["Mais claro A", "Mais claro B", "Mais escuro A", "Mais escuro B"]
    for ci, lbl in enumerate(col_labels):
        axes[0][ci].set_title(lbl, fontsize=8, color="#444", pad=4)

    plt.tight_layout(rect=[0.08, 0, 1, 0.97])
    out_path = out_dir / "zmst_grid_per_race.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    logger.info("Grid salvo: %s", out_path)


def build_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    """Heatmap: grupo racial × tom MST dominante — mostra sobreposição entre grupos."""
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    races = [r for r in RACE_ORDER if r in df["race"].unique()]
    p_cols = [f"p_{i}" for i in range(1, 11)]

    # Média de cada prob por grupo
    matrix = np.zeros((len(races), 10))
    for ri, race in enumerate(races):
        sub = df[df["race"] == race]
        matrix[ri] = sub[p_cols].mean().values

    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrBr", vmin=0)
    ax.set_xticks(range(10))
    ax.set_xticklabels([f"Tom {i}" for i in range(1, 11)], rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(races)))
    ax.set_yticklabels([RACE_DISPLAY.get(r, r) for r in races], fontsize=9)
    ax.set_title("Média do vetor z_mst por grupo racial\n"
                 "(cada linha soma 1,0 — mostra qual tom é mais frequente dentro do grupo)",
                 fontsize=10, pad=8)

    # Valores nas células
    for ri in range(len(races)):
        for ci in range(10):
            v = matrix[ri, ci]
            if v > 0.03:
                ax.text(ci, ri, f"{v:.2f}", ha="center", va="center",
                        fontsize=7, color="black" if v < 0.35 else "white")

    plt.colorbar(im, ax=ax, label="Prob. média", fraction=0.03, pad=0.02)
    plt.tight_layout()
    out_path = out_dir / "zmst_dist_heatmap.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    logger.info("Heatmap salvo: %s", out_path)


def build_within_group_spread(df: pd.DataFrame, out_dir: Path) -> None:
    """Boxplot de tom ponderado por grupo — evidencia variação intra-grupo."""
    import matplotlib.pyplot as plt

    races = [r for r in RACE_ORDER if r in df["race"].unique()]
    data = [df[df["race"] == r]["weighted_tone"].values for r in races]
    labels = [RACE_DISPLAY.get(r, r) for r in races]

    fig, ax = plt.subplots(figsize=(9, 4))
    bp = ax.boxplot(data, labels=labels, patch_artist=True, notch=False,
                    medianprops=dict(color="black", linewidth=2),
                    whiskerprops=dict(linewidth=1.2),
                    flierprops=dict(marker=".", markersize=2, alpha=0.3))

    for patch, race in zip(bp["boxes"], races):
        # Colorir pelo tom médio
        mean_tone = df[df["race"] == race]["weighted_tone"].mean()
        idx = min(9, max(0, int(mean_tone) - 1))
        col = MST_COLORS[idx]
        r, g, b = int(col[1:3], 16) / 255, int(col[3:5], 16) / 255, int(col[5:7], 16) / 255
        patch.set_facecolor((r, g, b, 0.7))

    ax.set_ylabel("Tom ponderado z_mst (1=claro, 10=escuro)", fontsize=9)
    ax.set_title("Distribuição de tonalidade por grupo racial\n"
                 "(variação intra-grupo → FiLM condiciona em tom real de cada imagem, não na raça)",
                 fontsize=10, pad=8)
    ax.set_ylim(0.5, 10.5)
    ax.set_yticks(range(1, 11))
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    plt.xticks(rotation=15, ha="right", fontsize=8)
    plt.tight_layout()
    out_path = out_dir / "zmst_within_group_spread.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    logger.info("Spread salvo: %s", out_path)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Auditoria visual z_mst por imagem.")
    p.add_argument("--parquet", type=Path, default=Path("outputs/etapa1/fairface_train_mst.parquet"))
    p.add_argument("--labels", type=Path, default=Path("data/raw/fairface/val_labels.csv"),
                   help="CSV de labels FairFace (val recomendado — menor, mais rápido).")
    p.add_argument("--images", type=Path, default=Path("data/raw/bucket/fairface-img-margin025"))
    p.add_argument("--output", type=Path, default=Path("outputs/etapa1/zmst_audit"))
    p.add_argument("--n-samples", type=int, default=2,
                   help="Amostras de cada extremo (claro/escuro) por grupo racial.")
    return p.parse_args(argv)


def main(argv=None):
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    args = parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=True)

    logger.info("Carregando parquet + labels…")
    df = load_data(args.parquet, args.labels)
    logger.info("Grupos: %s", df["race"].value_counts().to_dict())

    logger.info("Gerando grid de amostras por grupo…")
    build_grid(df, args.images, args.output)

    logger.info("Gerando heatmap grupo × tom…")
    build_heatmap(df, args.output)

    logger.info("Gerando spread intra-grupo…")
    build_within_group_spread(df, args.output)

    logger.info("Concluído. Arquivos em %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
