"""Pré-computa bounding boxes MTCNN para todas as imagens FairFace.

Uso:
    python -I pipelines/09_precompute_mtcnn.py \\
        --dataset-root data/raw/bucket/fairface-img-margin125 \\
        --train-labels data/raw/fairface/train_labels.csv \\
        --val-labels   data/raw/fairface/val_labels.csv \\
        --output       outputs/etapa2/mtcnn_bboxes.parquet

Saída (parquet):
    path      : str  — mesmo formato de key do mst_df (relativo a dataset_root)
    x1, y1    : int  — canto superior esquerdo do bbox (coords 224x224)
    x2, y2    : int  — canto inferior direito do bbox (coords 224x224)
    detected  : bool — True se MTCNN encontrou ao menos um rosto

Dependência:
    pip install facenet-pytorch

Notas:
  - Imagens FairFace margin125/margin025 já estão em 224×224, então as
    coordenadas do bbox são diretamente utilizáveis pelo Dataset.
  - Se MTCNN não detectar rosto: detected=False, coordenadas = [0,0,0,0].
    O Dataset retorna face_mask = all-ones nesses casos (sem penalização).
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

logger = logging.getLogger("pipelines.09_precompute_mtcnn")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Pré-computação MTCNN bboxes para FairFace")
    p.add_argument("--dataset-root", type=Path, required=True,
                   help="Raiz das imagens FairFace (ex: data/raw/bucket/fairface-img-margin125)")
    p.add_argument("--train-labels", type=Path, required=True,
                   help="CSV de labels de treino (coluna 'file')")
    p.add_argument("--val-labels", type=Path, required=True,
                   help="CSV de labels de validação (coluna 'file')")
    p.add_argument("--output", type=Path, default=Path("outputs/etapa2/mtcnn_bboxes.parquet"),
                   help="Caminho do parquet de saída")
    p.add_argument("--batch-size", type=int, default=32,
                   help="Batch size para MTCNN (default=32)")
    p.add_argument("--device", default="cuda",
                   help="Dispositivo (cuda/cpu)")
    p.add_argument("--min-face-size", type=int, default=20,
                   help="Tamanho mínimo de rosto para MTCNN (default=20px)")
    return p.parse_args(argv)


def process_batch(
    mtcnn,
    paths: list[Path],
    batch_size: int = 32,
) -> list[tuple[bool, int, int, int, int]]:
    """Detecta rostos em um lote de imagens com MTCNN.

    Returns:
        Lista de (detected, x1, y1, x2, y2) para cada caminho.
    """
    from PIL import Image  # type: ignore

    results = []
    for i in range(0, len(paths), batch_size):
        chunk = paths[i: i + batch_size]
        imgs = []
        for p in chunk:
            try:
                with Image.open(p) as raw:
                    imgs.append(raw.convert("RGB"))
            except Exception:
                imgs.append(None)

        boxes_batch, _ = mtcnn.detect(
            [img for img in imgs if img is not None]
        )

        idx_valid = 0
        for img in imgs:
            if img is None:
                results.append((False, 0, 0, 0, 0))
                continue
            boxes = boxes_batch[idx_valid] if boxes_batch is not None else None
            idx_valid += 1
            if boxes is None or len(boxes) == 0:
                results.append((False, 0, 0, 0, 0))
            else:
                # Usar o bbox com maior confiança (primeiro retornado pelo MTCNN)
                x1, y1, x2, y2 = boxes[0]
                results.append((True, int(x1), int(y1), int(x2), int(y2)))

    return results


def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    args = parse_args(argv)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    try:
        from facenet_pytorch import MTCNN  # type: ignore
    except ImportError:
        logger.error("facenet-pytorch não instalado. Execute: pip install facenet-pytorch")
        return 1

    logger.info("Inicializando MTCNN (device=%s, min_face_size=%d)", device, args.min_face_size)
    mtcnn = MTCNN(
        image_size=224,
        margin=0,
        min_face_size=args.min_face_size,
        thresholds=[0.6, 0.7, 0.7],
        factor=0.709,
        post_process=False,
        keep_all=False,  # apenas o rosto com maior confiança
        device=device,
    )

    train_df = pd.read_csv(args.train_labels)
    val_df = pd.read_csv(args.val_labels)
    all_files = train_df["file"].tolist() + val_df["file"].tolist()
    logger.info("Total de imagens a processar: %d (treino=%d val=%d)",
                len(all_files), len(train_df), len(val_df))

    all_paths = [args.dataset_root / f for f in all_files]

    t0 = time.time()
    logger.info("Detectando rostos com MTCNN...")

    records = []
    batch_size = args.batch_size
    for i in range(0, len(all_files), batch_size):
        chunk_files = all_files[i: i + batch_size]
        chunk_paths = all_paths[i: i + batch_size]

        from PIL import Image
        imgs_ok = []
        imgs_ok_idx = []
        for j, p in enumerate(chunk_paths):
            try:
                with Image.open(p) as raw:
                    imgs_ok.append(raw.convert("RGB"))
                    imgs_ok_idx.append(j)
            except Exception:
                pass

        boxes_all, probs_all = mtcnn.detect(imgs_ok) if imgs_ok else (None, None)

        ok_ptr = 0
        for j, fpath in enumerate(chunk_files):
            if j not in imgs_ok_idx:
                records.append({
                    "path": fpath, "x1": 0, "y1": 0, "x2": 0, "y2": 0, "detected": False,
                })
                continue
            boxes = boxes_all[ok_ptr] if boxes_all is not None else None
            ok_ptr += 1
            if boxes is None or len(boxes) == 0:
                records.append({
                    "path": fpath, "x1": 0, "y1": 0, "x2": 0, "y2": 0, "detected": False,
                })
            else:
                x1, y1, x2, y2 = boxes[0]
                # Clip to [0, 224]
                x1 = max(0, min(int(x1), 224))
                y1 = max(0, min(int(y1), 224))
                x2 = max(0, min(int(x2), 224))
                y2 = max(0, min(int(y2), 224))
                records.append({
                    "path": fpath, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "detected": True,
                })

        if (i // batch_size + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (i + len(chunk_files)) / elapsed
            eta = (len(all_files) - i - len(chunk_files)) / rate
            n_det = sum(1 for r in records if r["detected"])
            logger.info(
                "[%d/%d] %.1f%% detectado | %.1f img/s | ETA %.0fs",
                i + len(chunk_files), len(all_files),
                100.0 * n_det / len(records),
                rate, eta,
            )

    out_df = pd.DataFrame(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.output, index=False)

    n_detected = out_df["detected"].sum()
    elapsed = time.time() - t0
    logger.info(
        "CONCLUÍDO: %d/%d rostos detectados (%.1f%%) em %.0fs → %s",
        n_detected, len(out_df),
        100.0 * n_detected / max(len(out_df), 1),
        elapsed, args.output,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
