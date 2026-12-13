"""Pipeline — Auditoria de execução detalhada C1 (CLIP ViT-B/16 + FiLM).

Registra passo a passo para cada amostra do conjunto selecionado:
  - z_mst vetor de entrada ao FiLM (10-dim quantile normalizado)
  - gamma/beta gerados pelo MLPFilmGenerator (768-dim → stats: mean, std, min, max)
  - [CLS] token antes e depois do FiLM (768-dim → norma L2)
  - Logits finais (7 classes) + softmax + predição + loss

Uso:
    python pipelines/08_trace_c1.py \\
        --checkpoint outputs/etapa2/ablation_C1_baseline/C_q10_seed42.pt \\
        --val-labels data/raw/fairface/val_labels.csv \\
        --dataset-root data/raw/bucket/fairface-img-margin125 \\
        --mst-predictions outputs/etapa1/fairface_train_mst.parquet \\
        --output outputs/traces/c1_trace_seed42

    # Para auditar o split de treino (z_mst real disponível):
    python pipelines/08_trace_c1.py \\
        --checkpoint outputs/etapa2/ablation_C1_baseline/C_q10_seed42.pt \\
        --val-labels data/raw/fairface/train_labels.csv \\
        --dataset-root data/raw/bucket/fairface-img-margin125 \\
        --mst-predictions outputs/etapa1/fairface_train_mst.parquet \\
        --output outputs/traces/c1_trace_train_seed42 \\
        --n-samples 2000 --split-name train

Saída (em --output/):
  trace_<split>.jsonl  — um JSON por amostra com todos os valores capturados
  summary_<split>.json — stats agregadas por classe racial e por bin MST
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from face_bias.conditioning import CLIPViTWithFiLM  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("pipelines.08_trace_c1")

RACE_CLASSES = [
    "Black", "East Asian", "Indian", "Latino_Hispanic",
    "Middle Eastern", "Southeast Asian", "White",
]
RACE_TO_IDX = {r: i for i, r in enumerate(RACE_CLASSES)}
IMAGE_SIZE = 224


# --------------------------------------------------------------------------- #
# Dataset mínimo para trace                                                    #
# --------------------------------------------------------------------------- #
class _TraceDataset(Dataset):
    """Dataset simples para inferência — carrega imagem + z_mst do parquet."""

    def __init__(
        self,
        root: Path,
        labels_df: pd.DataFrame,
        mst_lookup: dict[str, np.ndarray],
        transform,
        quantile_edges: np.ndarray | None,
        quantile_means: np.ndarray | None,
    ):
        self.root = root
        self.files = labels_df["file"].tolist()
        self.labels = [RACE_TO_IDX[r] for r in labels_df["race"].tolist()]
        self.mst_lookup = mst_lookup
        self.transform = transform
        self.q_edges = quantile_edges
        self.q_means = quantile_means

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        from PIL import Image  # lazy import
        path = self.root / self.files[idx]
        with Image.open(path) as im:
            x = self.transform(im.convert("RGB"))

        rel = self.files[idx]
        z_raw = self.mst_lookup.get(rel)
        z_mst_has_signal = z_raw is not None

        if z_raw is not None and self.q_edges is not None and self.q_means is not None:
            scalar = float(np.dot(z_raw, np.arange(1, 11)))
            bin_idx = int(np.searchsorted(self.q_edges, scalar, side="right"))
            bin_idx = max(0, min(bin_idx, len(self.q_means) - 1))
            z_norm = (z_raw - self.q_means[bin_idx]).astype(np.float32)
        elif z_raw is not None:
            z_norm = z_raw
        else:
            z_norm = np.zeros(10, dtype=np.float32)
            bin_idx = -1

        return (
            x,
            int(self.labels[idx]),
            torch.from_numpy(z_norm),
            bool(z_mst_has_signal),
        )


# --------------------------------------------------------------------------- #
# Startup audit — prova absoluta de que FiLM está ativo                       #
# --------------------------------------------------------------------------- #
def _startup_film_audit(model: CLIPViTWithFiLM, device: torch.device) -> None:
    """Roda ANTES de qualquer dado real. Prova que FiLM está ativo.

    Falha explícita se FiLM for bypassed ou se hooks não dispararem.
    """
    SEP = "=" * 70
    logger.info(SEP)
    logger.info("STARTUP AUDIT — verificacao FiLM (certeza absoluta)")
    logger.info(SEP)

    # --- Estrutura do modelo -------------------------------------------------
    logger.info("[ARCH] tipo: %s", type(model).__name__)
    logger.info("[ARCH] clip_model_id: %s", getattr(model, "clip_model_id", "?"))
    logger.info("[ARCH] film_block_index: %d  (bloco onde FiLM e aplicado)",
                model.film_block_index)
    logger.info("[ARCH] _vit_hidden: %d  (dim CLS token recebida pelo FiLM)",
                model._vit_hidden)
    logger.info("[ARCH] _clip_proj_dim: %d  (dim do visual_projection)",
                model._clip_proj_dim)
    logger.info("[ARCH] film_layer.cond_dim: %d  (dim z_mst recebida)",
                model.film_layer.cond_dim)
    logger.info("[ARCH] film_layer.feature_channels: %d  (dim gamma/beta gerados)",
                model.film_layer.feature_channels)

    n_total = sum(p.numel() for p in model.parameters())
    n_film  = sum(p.numel() for p in model.film_layer.parameters())
    n_head  = sum(p.numel() for p in model.head.parameters())
    n_back  = n_total - n_film - n_head
    logger.info("[ARCH] params — backbone: %d | FiLM: %d | head: %d | total: %d",
                n_back, n_film, n_head, n_total)

    # --- Frozen vs trainable layers -----------------------------------------
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen    = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    logger.info("[ARCH] params treinaveis: %d | congelados: %d", n_trainable, n_frozen)
    logger.info("[ARCH] Layers chave (TRAINABLE/FROZEN):")
    key_prefixes = ("film_layer", "head", "visual_projection", "clip.vision_model.encoder.layers.11",
                    "clip.vision_model.encoder.layers.10", "clip.vision_model.encoder.layers.9")
    seen_keys: set = set()
    for name, param in model.named_parameters():
        prefix = next((kp for kp in key_prefixes if name.startswith(kp)), None)
        if prefix and prefix not in seen_keys:
            seen_keys.add(prefix)
            status = "TRAINABLE" if param.requires_grad else "FROZEN"
            logger.info("  [%s] %s ...", status, prefix)

    # --- Verificação de identidade com z=0 ----------------------------------
    captured: dict = {}

    def _gen_audit_hook(module, inputs, outputs):
        z_in = inputs[0]
        gamma, beta = outputs
        key = "z0" if float(z_in.abs().max()) < 1e-7 else "zr"
        captured[key] = {
            "gamma_mean": float(gamma.mean()),
            "gamma_std":  float(gamma.std()),
            "beta_mean":  float(beta.mean()),
            "beta_std":   float(beta.std()),
        }

    h = model.film_layer.generator.register_forward_hook(_gen_audit_hook)
    model.eval()
    x_dummy = torch.randn(2, 3, 224, 224, device=device)
    z_zero  = torch.zeros(2, model.film_layer.cond_dim, device=device)
    z_rand  = torch.randn(2, model.film_layer.cond_dim, device=device)

    with torch.no_grad():
        out_zero = model(x_dummy, z_zero)
        out_rand = model(x_dummy, z_rand)
    h.remove()

    # CHECK 1 — hook disparou?
    if "z0" not in captured and "zr" not in captured:
        logger.error("[FAIL] CHECK 1: hooks NAO dispararam — FiLM BYPASSED no forward!")
        logger.error("  Verifique se model.film_layer esta no caminho de execucao.")
    else:
        logger.info("[OK]   CHECK 1: hooks dispararam corretamente.")

    # CHECK 2 — identidade com z=0 (gamma deve ser ~1, beta deve ser ~0)
    if "z0" in captured:
        g0 = captured["z0"]
        ok_gamma = abs(g0["gamma_mean"] - 1.0) < 0.05
        ok_beta  = abs(g0["beta_mean"]) < 0.05
        status = "OK" if (ok_gamma and ok_beta) else "DESVIO — FiLM nao parte de identidade!"
        logger.info("[%s] CHECK 2 (z=0): gamma_mean=%.5f (esperado~1.0), beta_mean=%.5f (esperado~0.0)",
                    "OK" if (ok_gamma and ok_beta) else "WARN", g0["gamma_mean"], g0["beta_mean"])
        if not ok_gamma:
            logger.warning("  gamma_mean=%.5f DISTANTE de 1.0 — FiLM nao inicializado como identidade?",
                           g0["gamma_mean"])

    # CHECK 3 — FiLM modula saída com z≠0
    if "zr" in captured:
        gr = captured["zr"]
        active = abs(gr["gamma_mean"] - 1.0) > 1e-4 or abs(gr["beta_mean"]) > 1e-4
        logger.info("[%s] CHECK 3 (z!=0): gamma_mean=%.5f, gamma_std=%.5f, beta_mean=%.5f",
                    "OK" if active else "WARN", gr["gamma_mean"], gr["gamma_std"], gr["beta_mean"])
        if not active:
            logger.warning("  gamma e beta IDENTICOS com z!=0 — FiLM pode estar sem gradiente/travado.")

    # CHECK 4 — saída difere com z=0 vs z≠0?
    diff = float((out_rand - out_zero).abs().mean())
    film_active = diff > 1e-6
    logger.info("[%s] CHECK 4: |logits(z!=0) - logits(z=0)|_mean = %.7f  -> FiLM %s",
                "OK" if film_active else "FAIL",
                diff,
                "ATIVO (saidas diferentes)" if film_active else "BYPASSED (saidas identicas!)")
    if not film_active:
        logger.error("  FiLM NAO esta afetando a saida! Verifique o forward() de CLIPViTWithFiLM.")

    logger.info(SEP)


# --------------------------------------------------------------------------- #
# Hook manager                                                                 #
# --------------------------------------------------------------------------- #
class _FiLMHooks:
    """Coleta gamma/beta e CLS antes/depois do FiLM via forward hooks.

    Inclui contadores de disparos para detectar bypass silencioso.
    """

    def __init__(self, model: CLIPViTWithFiLM):
        self._buf: dict = {}
        self._handles = []
        self.fire_counts = {"gen": 0, "pre": 0, "post": 0}

        def _gen_hook(module, inputs, outputs):
            self.fire_counts["gen"] += 1
            z_in = inputs[0].detach().cpu().numpy()      # (B, cond_dim)
            gamma, beta = outputs
            self._buf["z_to_film"] = z_in
            self._buf["gamma"] = gamma.detach().cpu().numpy()  # (B, hidden)
            self._buf["beta"] = beta.detach().cpu().numpy()    # (B, hidden)

        self._handles.append(
            model.film_layer.generator.register_forward_hook(_gen_hook)
        )

        def _pre_hook(module, inputs):
            self.fire_counts["pre"] += 1
            self._buf["cls_before"] = inputs[0].detach().cpu().numpy()

        self._handles.append(
            model.film_layer.register_forward_pre_hook(_pre_hook)
        )

        def _post_hook(module, inputs, output):
            self.fire_counts["post"] += 1
            self._buf["cls_after"] = output.detach().cpu().numpy()

        self._handles.append(
            model.film_layer.register_forward_hook(_post_hook)
        )

    def hook_fired(self) -> bool:
        """True se todos os hooks dispararam neste batch."""
        return all(v > 0 for v in self.fire_counts.values())

    def get(self) -> dict:
        return dict(self._buf)

    def clear(self):
        self._buf.clear()
        self.fire_counts = {"gen": 0, "pre": 0, "post": 0}

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []


# --------------------------------------------------------------------------- #
# Funções auxiliares                                                           #
# --------------------------------------------------------------------------- #
def _arr_stats(arr: np.ndarray) -> dict:
    return {
        "mean": round(float(arr.mean()), 5),
        "std":  round(float(arr.std()),  5),
        "min":  round(float(arr.min()),  5),
        "max":  round(float(arr.max()),  5),
    }


def _load_quantile_params(
    mst_df: pd.DataFrame,
    n_bins: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Recalcula bin_edges e bin_means do mesmo modo que o pipeline principal."""
    p_cols = [f"p_{i}" for i in range(1, 11)]
    scalars = mst_df[p_cols].values @ np.arange(1, 11)
    bin_edges = np.quantile(scalars, np.linspace(0, 1, n_bins + 1)[1:-1])
    bin_ids = np.searchsorted(bin_edges, scalars, side="right")
    bin_means = np.array(
        [mst_df[p_cols].values[bin_ids == b].mean(axis=0)
         if (bin_ids == b).any() else mst_df[p_cols].values.mean(axis=0)
         for b in range(n_bins)],
        dtype=np.float32,
    )
    return bin_edges.astype(np.float32), bin_means


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def main(argv=None):
    p = argparse.ArgumentParser(description="08_trace_c1 — auditoria detalhada Config C1.")
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="Caminho para o .pt do checkpoint C1 (ex: C_q10_seed42.pt).")
    p.add_argument("--val-labels", type=Path, required=True,
                   help="CSV de labels (pode ser train_labels.csv para ver z_mst real).")
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--mst-predictions", type=Path, required=True,
                   help="Parquet da etapa1 (fairface_train_mst.parquet).")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n-samples", type=int, default=0,
                   help="Se >0, usa subconjunto aleatório (seed=42) dessa quantidade.")
    p.add_argument("--split-name", default="val",
                   help="Nome do split para os arquivos de saída (default: val).")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    # ── Carregar checkpoint ──────────────────────────────────────────────────
    logger.info("Carregando checkpoint: %s", args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt["state_dict"]

    model = CLIPViTWithFiLM(cond_dim=10, num_classes=7, film_block_index=11)

    # O pipeline wrapa o head em Sequential(Dropout, Linear) durante o treino.
    # Detectar pela presença de "head.1.weight" no checkpoint.
    if "head.1.weight" in state:
        in_f = model.head.in_features
        out_f = model.head.out_features
        model.head = nn.Sequential(nn.Dropout(p=0.0), nn.Linear(in_f, out_f))

    model.load_state_dict(state)
    model.eval().to(device)

    # Log completo do checkpoint
    ckpt_keys = [k for k in ckpt.keys() if k != "state_dict"]
    logger.info("[CKPT] Chaves (exceto state_dict): %s", ckpt_keys)
    logger.info("[CKPT] best_val_f1_macro=%.4f  best_epoch=%d  run_tag=%s  seed=%s  config_id=%s",
                ckpt.get("best_val_f1_macro", 0), ckpt.get("best_epoch", -1),
                ckpt.get("run_tag", "?"), ckpt.get("seed", "?"), ckpt.get("config_id", "?"))
    logger.info("[CKPT] head_key: %s",
                "head.1.weight (Sequential wrappado)" if "head.1.weight" in state else "head.weight (Linear direto)")
    logger.info("[CKPT] n_state_dict_keys: %d", len(state))

    # Auditoria de startup — PROVA que FiLM esta ativo
    _startup_film_audit(model, device)

    # ── MST lookup + quantile params ────────────────────────────────────────
    logger.info("Carregando MST parquet: %s", args.mst_predictions)
    mst_df = pd.read_parquet(args.mst_predictions)
    mst_lookup: dict[str, np.ndarray] = {
        row["path"]: np.array(
            [row[f"p_{i}"] for i in range(1, 11)], dtype=np.float32
        )
        for _, row in mst_df.iterrows()
    }
    q_edges, q_means = _load_quantile_params(mst_df, n_bins=10)

    # ── Dataset ─────────────────────────────────────────────────────────────
    labels_df = pd.read_csv(args.val_labels)
    if args.n_samples > 0:
        labels_df = labels_df.sample(
            min(args.n_samples, len(labels_df)), random_state=42
        ).reset_index(drop=True)
        logger.info("Subconjunto: %d amostras", len(labels_df))

    transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    ds = _TraceDataset(
        args.dataset_root, labels_df, mst_lookup,
        transform, q_edges, q_means,
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    logger.info("Dataset: %d amostras | %d batches", len(ds), len(loader))

    # Composição por classe antes da inferência
    class_counts = labels_df["race"].value_counts().to_dict()
    logger.info("[DATA] Composicao por classe: %s", class_counts)
    logger.info("[DATA] dataset_root: %s", args.dataset_root)
    logger.info("[DATA] transform: Resize(224)->CenterCrop(224)->ToTensor->Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])")

    # ── Hooks + inferência ───────────────────────────────────────────────────
    hooks = _FiLMHooks(model)
    records = []
    batches_ok = 0

    with torch.no_grad():
        for batch_idx, (imgs, labels, z, has_z) in enumerate(loader):
            imgs = imgs.to(device)
            z_dev = z.to(device)
            hooks.clear()

            logits = model(imgs, z_dev)

            # Validação por batch — detecta bypass silencioso
            if not hooks.hook_fired():
                logger.error("[FAIL] batch %d: hooks NAO dispararam — FiLM BYPASSED!", batch_idx)
            else:
                batches_ok += 1

            # Primeiro batch: auditoria de z_mst e FiLM ao vivo
            if batch_idx == 0:
                z_np = z.numpy()
                z_norms = np.linalg.norm(z_np, axis=1)
                logger.info("[BATCH0] z_norm min=%.4f max=%.4f mean=%.4f | n_zero=%d/%d",
                            z_norms.min(), z_norms.max(), z_norms.mean(),
                            int((z_norms < 1e-6).sum()), len(z_norms))
                buf0 = hooks.get()
                g0 = buf0.get("gamma", np.zeros((1, 1)))
                b0 = buf0.get("beta", np.zeros((1, 1)))
                logger.info("[BATCH0] FiLM gamma mean=%.5f std=%.5f | beta mean=%.5f std=%.5f",
                            float(g0.mean()), float(g0.std()), float(b0.mean()), float(b0.std()))
                cls_b0 = buf0.get("cls_before", np.zeros((1, 1)))
                cls_a0 = buf0.get("cls_after", np.zeros((1, 1)))
                logger.info("[BATCH0] CLS antes norm=%.4f | apos norm=%.4f | delta norm=%.4f",
                            float(np.linalg.norm(cls_b0[0])), float(np.linalg.norm(cls_a0[0])),
                            float(np.linalg.norm(cls_a0[0] - cls_b0[0])))

            probs_np = F.softmax(logits, dim=1).cpu().numpy()
            preds_np = logits.argmax(dim=1).cpu().numpy()
            labels_np = labels.numpy()
            loss_np = F.cross_entropy(
                logits, labels.to(device), reduction="none"
            ).cpu().numpy()

            buf = hooks.get()
            z_arr = buf.get("z_to_film", np.zeros((len(labels_np), 10)))
            gamma_arr = buf.get("gamma", np.zeros((len(labels_np), model._vit_hidden)))
            beta_arr = buf.get("beta",  np.zeros((len(labels_np), model._vit_hidden)))
            cls_b = buf.get("cls_before", np.zeros((len(labels_np), model._vit_hidden)))
            cls_a = buf.get("cls_after",  np.zeros((len(labels_np), model._vit_hidden)))

            for i in range(len(labels_np)):
                z_norm_i = float(np.linalg.norm(z_arr[i]))
                gamma_m_i = float(gamma_arr[i].mean())
                if not hooks.hook_fired():
                    film_status = "BYPASSED"
                elif z_norm_i < 0.01:
                    film_status = "IDENTITY_z0"
                elif abs(gamma_m_i - 1.0) > 0.005:
                    film_status = "ACTIVE"
                else:
                    film_status = "IDENTITY_z0"

                records.append({
                    "sample_idx": batch_idx * args.batch_size + i,
                    "split": args.split_name,
                    "film_status": film_status,
                    "true_label": RACE_CLASSES[labels_np[i]],
                    "pred_label": RACE_CLASSES[preds_np[i]],
                    "correct": bool(preds_np[i] == labels_np[i]),
                    "loss": round(float(loss_np[i]), 5),
                    "has_z_mst": bool(has_z[i].item()),
                    "z_mst": [round(float(v), 4) for v in z_arr[i]],
                    "z_norm_l2": round(z_norm_i, 4),
                    "logits": [round(float(v), 4) for v in logits[i].cpu().numpy()],
                    "probs":  [round(float(v), 4) for v in probs_np[i]],
                    "top2_pred": RACE_CLASSES[int(np.argsort(probs_np[i])[-2])],
                    "gamma": _arr_stats(gamma_arr[i]),
                    "beta":  _arr_stats(beta_arr[i]),
                    "cls_before_norm": round(float(np.linalg.norm(cls_b[i])), 4),
                    "cls_after_norm":  round(float(np.linalg.norm(cls_a[i])), 4),
                    "cls_delta_norm":  round(float(np.linalg.norm(cls_a[i] - cls_b[i])), 4),
                })

            if (batch_idx + 1) % 20 == 0:
                logger.info("  batch %d/%d", batch_idx + 1, len(loader))

    hooks.remove()
    logger.info("[HOOKS] batches com hooks OK: %d/%d", batches_ok, len(loader))
    if batches_ok < len(loader):
        logger.error("[FAIL] %d batches sem hooks — FiLM foi BYPASSED!", len(loader) - batches_ok)
    else:
        logger.info("[OK]   Todos os batches passaram pela validacao de hooks.")

    # Resumo de film_status
    status_counts = {}
    for rec in records:
        status_counts[rec["film_status"]] = status_counts.get(rec["film_status"], 0) + 1
    logger.info("[FILM_STATUS] Distribuicao: %s", status_counts)

    # ── Salvar trace records ──────────────────────────────────────────────────
    trace_path = args.output / f"trace_{args.split_name}.jsonl"
    with open(trace_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info("Trace salvo: %s (%d registros)", trace_path, len(records))

    # ── Summary por classe e por bin MST ─────────────────────────────────────
    summary: dict = {
        "split": args.split_name,
        "total": len(records),
        "checkpoint": str(args.checkpoint),
        "batches_hooks_ok": batches_ok,
        "batches_total": len(loader),
        "film_status_distribution": status_counts,
        "per_class": {},
        "film_global": {},
        "has_z_mst": {"n_with": 0, "n_without": 0},
    }

    recs_arr = {k: [r[k] for r in records] for k in
                ["true_label", "pred_label", "correct", "loss",
                 "has_z_mst", "z_norm_l2", "cls_delta_norm"]}

    summary["has_z_mst"]["n_with"]    = sum(recs_arr["has_z_mst"])
    summary["has_z_mst"]["n_without"] = len(records) - sum(recs_arr["has_z_mst"])

    for cls_name in RACE_CLASSES:
        mask = [r == cls_name for r in recs_arr["true_label"]]
        if not any(mask):
            continue
        cls_preds  = [recs_arr["pred_label"][i] for i, m in enumerate(mask) if m]
        cls_losses = [recs_arr["loss"][i]        for i, m in enumerate(mask) if m]
        cls_deltas = [recs_arr["cls_delta_norm"][i] for i, m in enumerate(mask) if m]
        summary["per_class"][cls_name] = {
            "n":            sum(mask),
            "accuracy":     round(sum(p == cls_name for p in cls_preds) / sum(mask), 4),
            "mean_loss":    round(float(np.mean(cls_losses)), 4),
            "mean_cls_delta": round(float(np.mean(cls_deltas)), 4),
            "top_errors":   {
                ec: cnt for ec, cnt in sorted(
                    {p: cls_preds.count(p) for p in set(cls_preds) if p != cls_name}.items(),
                    key=lambda x: -x[1]
                )
            },
        }

    # FiLM stats globais
    all_gamma_means = [r["gamma"]["mean"] for r in records]
    all_beta_means  = [r["beta"]["mean"]  for r in records]
    all_deltas      = recs_arr["cls_delta_norm"]
    summary["film_global"] = {
        "gamma_mean_over_samples": round(float(np.mean(all_gamma_means)), 5),
        "gamma_std_over_samples":  round(float(np.std(all_gamma_means)),  5),
        "beta_mean_over_samples":  round(float(np.mean(all_beta_means)),  5),
        "beta_std_over_samples":   round(float(np.std(all_beta_means)),   5),
        "cls_delta_mean": round(float(np.mean(all_deltas)), 4),
        "cls_delta_std":  round(float(np.std(all_deltas)),  4),
    }

    summary_path = args.output / f"summary_{args.split_name}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    logger.info("Summary salvo: %s", summary_path)

    # ── Print rápido no terminal ──────────────────────────────────────────────
    print("\n=== RESUMO ===")
    print(f"Split: {args.split_name}  |  Total: {len(records)}")
    print(f"Com z_mst: {summary['has_z_mst']['n_with']}  |  Sem (z=0): {summary['has_z_mst']['n_without']}")
    print(f"\n{'Classe':<20} {'N':>6} {'Acurácia':>10} {'Loss médio':>12} {'CLS delta':>12}")
    print("-" * 65)
    for cls_name, s in summary["per_class"].items():
        print(f"{cls_name:<20} {s['n']:>6} {s['accuracy']:>10.4f} {s['mean_loss']:>12.4f} {s['mean_cls_delta']:>12.4f}")
    print(f"\nFiLM gamma médio: {summary['film_global']['gamma_mean_over_samples']:.5f} "
          f"± {summary['film_global']['gamma_std_over_samples']:.5f}")
    print(f"FiLM beta médio:  {summary['film_global']['beta_mean_over_samples']:.5f} "
          f"± {summary['film_global']['beta_std_over_samples']:.5f}")
    print(f"CLS delta médio:  {summary['film_global']['cls_delta_mean']:.4f} "
          f"± {summary['film_global']['cls_delta_std']:.4f}")
    print(f"\nHooks OK: {batches_ok}/{len(loader)} batches")
    print(f"film_status: {status_counts}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
