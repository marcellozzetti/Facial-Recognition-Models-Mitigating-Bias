"""Integração FiLM ↔ ConvNeXt-T e CLIP ViT-B/16 (Etapa 2).

Cap. 4 §4.5 e §4.6. Duas variantes de backbone com FiLM:

  FiLMConditionedConvNeXt — única camada FiLM após Stage 4 do ConvNeXt-T
      (feature map 7×7×768). Overhead ≈14 000 params (<0,1% dos 28M do backbone).

  CLIPViTWithFiLM — FiLM aplicado ao token [CLS] após o último bloco do
      CLIP ViT-B/16, condicionado em z_mst (10-dim). Backbone CLIP pré-treinado
      (86M params) + FiLM + head Linear(512→7).

Configurações do ablation (Cap. 4 §4.7):
    A (baseline) — ConvNeXt-T puro, sem FiLM
    B (proposta principal) — ConvNeXt-T + FiLM(z_mst, 10-dim) no Stage 4
    C (CLIP+FiLM) — CLIP ViT-B/16 + FiLM(z_mst, 10-dim) no [CLS] token
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from face_bias.conditioning.film import FiLMLayer

CONVNEXT_TINY_STAGE_CHANNELS = (96, 192, 384, 768)
# torchvision ConvNeXt: backbone.features é Sequential de 8 elementos
# (stem+downsample, stage, downsample, stage, ...). Stage 4 está no índice 7.
_STAGE4_INDEX = 7

# features[index] → canais para stages suportados
_STAGE_CHANNELS: dict[int, int] = {3: 192, 5: 384, 7: 768}


class FiLMConditionedConvNeXt(nn.Module):
    """ConvNeXt-T com única camada FiLM inserida após Stage escolhido.

    O ``forward`` aceita ``z`` opcional:
      - ``z=None`` → comportamento retrocompatível (backbone puro).
      - ``z`` presente → modulação FiLM aplicada após o stage configurado.

    Parâmetros
    ----------
    backbone:
        Instância de ``torchvision.models.convnext_tiny``. Não é clonada;
        o wrapper toma posse.
    cond_dim:
        Dimensão do sinal condicionante (10 para MST, 512 para CLIP-text).
    hidden_dim:
        Dimensão oculta do MLP gerador de γ/β.
    gated:
        Se True, aplica porta sigmoide (variante de implementação da Config B).
    num_classes:
        Se > 0, adiciona head linear no final para classificação.
        Se None ou 0, retorna features globais (para uso com head externo).
    film_stage_index:
        Índice em backbone.features onde FiLM é aplicado.
        7=Stage4 768ch (padrão), 5=Stage3 384ch (B14).
    use_cond_encoder:
        B15: aplica MLP encoder em z antes do FiLM (cond_enc_hidden → cond_enc_out).
    """

    def __init__(
        self,
        backbone: nn.Module,
        cond_dim: int = 10,
        hidden_dim: int = 128,
        gated: bool = False,
        num_classes: Optional[int] = None,
        no_head_ln: bool = False,
        film_stage_index: int = _STAGE4_INDEX,
        use_cond_encoder: bool = False,
        cond_enc_hidden: int = 64,
        cond_enc_out: int = 32,
    ):
        super().__init__()
        self.backbone = backbone
        self.cond_dim = int(cond_dim)
        self.film_stage_index = int(film_stage_index)

        # B15: MLP encoder opcional que projeta z → z_enc antes do FiLM
        self.cond_encoder: Optional[nn.Module] = None
        film_cond_dim = cond_dim
        if use_cond_encoder:
            self.cond_encoder = nn.Sequential(
                nn.Linear(cond_dim, cond_enc_hidden),
                nn.ReLU(),
                nn.Linear(cond_enc_hidden, cond_enc_out),
                nn.ReLU(),
            )
            film_cond_dim = cond_enc_out

        # FiLM: canais dependem do stage escolhido; head sempre usa Stage4 (768ch)
        film_channels = _STAGE_CHANNELS.get(self.film_stage_index, CONVNEXT_TINY_STAGE_CHANNELS[-1])
        self.film_layer = FiLMLayer(
            cond_dim=film_cond_dim,
            feature_channels=film_channels,
            hidden_dim=hidden_dim,
            gated=gated,
        )

        # Head sempre pool de Stage4 → 768ch (FiLM propaga pelo restante do backbone)
        if num_classes and num_classes > 0:
            emb_dim = CONVNEXT_TINY_STAGE_CHANNELS[-1]  # 768
            head_layers: list[nn.Module] = [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
            if not no_head_ln:
                head_layers.append(nn.LayerNorm(emb_dim))
            head_layers.append(nn.Linear(emb_dim, num_classes))
            self.head = nn.Sequential(*head_layers)
        else:
            self.head = None

    def forward(self, x: torch.Tensor, z: Optional[torch.Tensor] = None) -> torch.Tensor:
        if z is not None and z.shape[1] != self.cond_dim:
            raise ValueError(
                f"z tem dim {z.shape[1]}, esperado {self.cond_dim}"
            )
        z_cond = z
        if z is not None and self.cond_encoder is not None:
            z_cond = self.cond_encoder(z)
        feats = x
        for i, layer in enumerate(self.backbone.features):
            feats = layer(feats)
            if i == self.film_stage_index and z_cond is not None:
                feats = self.film_layer(feats, z_cond)

        if self.head is not None:
            return self.head(feats)
        return feats

    def film_num_params(self) -> int:
        return sum(p.numel() for p in self.film_layer.parameters() if p.requires_grad)

    def backbone_num_params(self) -> int:
        return sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)

    def is_identity_at_init(self, tolerance: float = 1e-5) -> bool:
        return self.film_layer.is_identity_at_init(tolerance)


def wrap_convnext_with_film(
    backbone: nn.Module,
    cond_dim: int = 10,
    hidden_dim: int = 128,
    gated: bool = False,
    num_classes: Optional[int] = None,
    no_head_ln: bool = False,
    film_stage_index: int = _STAGE4_INDEX,
    use_cond_encoder: bool = False,
    cond_enc_hidden: int = 64,
    cond_enc_out: int = 32,
) -> FiLMConditionedConvNeXt:
    """Envolve um ConvNeXt-T com camada FiLM única.

    no_head_ln=True remove LayerNorm do head — B11.
    film_stage_index=5 aplica FiLM no Stage3 384ch — B14.
    use_cond_encoder=True projeta z via MLP antes do FiLM — B15.
    """
    if not hasattr(backbone, "features"):
        raise ValueError(
            "backbone deve expor .features (torchvision.models.convnext_tiny)."
        )
    return FiLMConditionedConvNeXt(
        backbone=backbone,
        cond_dim=cond_dim,
        hidden_dim=hidden_dim,
        gated=gated,
        num_classes=num_classes,
        no_head_ln=no_head_ln,
        film_stage_index=film_stage_index,
        use_cond_encoder=use_cond_encoder,
        cond_enc_hidden=cond_enc_hidden,
        cond_enc_out=cond_enc_out,
    )


# --------------------------------------------------------------------------- #
# Config B4 — FiLM multi-escala (estágios 2, 3 e 4 do ConvNeXt-T)           #
# --------------------------------------------------------------------------- #

# Indices em backbone.features do ConvNeXt-T onde FiLM é inserido:
#   3 → Stage 2 (192ch, 28×28) — features de textura/cor
#   5 → Stage 3 (384ch, 14×14) — features intermediárias
#   7 → Stage 4 (768ch,  7×7)  — features semânticas
# Perez et al. AAAI 2018 aplicam FiLM em série em todos os ResBlocks —
# multi-estágio é o uso canônico, não uma extensão.
_MULTISCALE_STAGE_CHANNELS: dict[int, int] = {
    3: CONVNEXT_TINY_STAGE_CHANNELS[1],  # 192
    5: CONVNEXT_TINY_STAGE_CHANNELS[2],  # 384
    7: CONVNEXT_TINY_STAGE_CHANNELS[3],  # 768
}


class MultiScaleFiLMConvNeXt(nn.Module):
    """ConvNeXt-T + FiLM nos estágios 2, 3 e 4 — Config B4.

    Tom de pele é feature de baixo nível (textura/cor): condicionar
    cedo (stage 2, 192ch) dá ao FiLM acesso às features de textura
    antes que o backbone as abstraia completamente.
    """

    def __init__(
        self,
        backbone: nn.Module,
        cond_dim: int = 10,
        hidden_dim: int = 128,
        gated: bool = False,
        num_classes: Optional[int] = None,
        no_head_ln: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        self.cond_dim = int(cond_dim)

        self._film_layers = nn.ModuleDict({
            str(idx): FiLMLayer(
                cond_dim=cond_dim,
                feature_channels=ch,
                hidden_dim=hidden_dim,
                gated=gated,
            )
            for idx, ch in _MULTISCALE_STAGE_CHANNELS.items()
        })

        if num_classes and num_classes > 0:
            emb_dim = CONVNEXT_TINY_STAGE_CHANNELS[-1]  # 768
            head_layers: list[nn.Module] = [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
            if not no_head_ln:
                head_layers.append(nn.LayerNorm(emb_dim))
            head_layers.append(nn.Linear(emb_dim, num_classes))
            self.head = nn.Sequential(*head_layers)
        else:
            self.head = None

    @property
    def film_layer(self) -> nn.ModuleDict:
        """Compatibilidade: model.film_layer.parameters() funciona para ambos B e B4."""
        return self._film_layers

    def is_identity_at_init(self, tolerance: float = 1e-5) -> bool:
        return all(fl.is_identity_at_init(tolerance) for fl in self._film_layers.values())

    def forward(self, x: torch.Tensor, z: Optional[torch.Tensor] = None) -> torch.Tensor:
        feats = x
        for i, layer in enumerate(self.backbone.features):
            feats = layer(feats)
            if z is not None:
                key = str(i)
                if key in self._film_layers:
                    feats = self._film_layers[key](feats, z)
        if self.head is not None:
            return self.head(feats)
        return feats

    def film_num_params(self) -> int:
        return sum(p.numel() for p in self._film_layers.parameters() if p.requires_grad)

    def backbone_num_params(self) -> int:
        skip = {id(p) for p in self._film_layers.parameters()}
        if self.head:
            skip |= {id(p) for p in self.head.parameters()}
        return sum(p.numel() for p in self.parameters() if id(p) not in skip and p.requires_grad)


def wrap_convnext_with_multiscale_film(
    backbone: nn.Module,
    cond_dim: int = 10,
    hidden_dim: int = 128,
    gated: bool = False,
    num_classes: Optional[int] = None,
    no_head_ln: bool = False,
) -> MultiScaleFiLMConvNeXt:
    """Envolve ConvNeXt-T com FiLM nos estágios 2, 3 e 4 (Config B4)."""
    if not hasattr(backbone, "features"):
        raise ValueError("backbone deve expor .features (torchvision.models.convnext_tiny).")
    return MultiScaleFiLMConvNeXt(
        backbone=backbone,
        cond_dim=cond_dim,
        hidden_dim=hidden_dim,
        gated=gated,
        num_classes=num_classes,
        no_head_ln=no_head_ln,
    )


class CLIPViTWithFiLM(nn.Module):
    """Config C — CLIP ViT + FiLM no token [CLS].

    Suporta qualquer backbone CLIP via clip_model_id:
      - "openai/clip-vit-base-patch16"  → ViT-B/16, 86M params  (C1/C2/C3)
      - "openai/clip-vit-large-patch14" → ViT-L/14, 307M params (C4)

    Variantes controladas por parâmetros:
      film_block_index: após qual bloco transformer aplicar FiLM.
          B/16: 11 = após bloco 12 (padrão); 5 = intervenção precoce (C2)
          L/14: 23 = após bloco 24 (padrão para C4)
      use_text_conditioning: z vem do text encoder CLIP (cond_dim = proj_dim).
    """

    def __init__(
        self,
        cond_dim: int = 10,
        hidden_dim: int = 128,
        num_classes: int = 7,
        film_block_index: int = 11,
        use_text_conditioning: bool = False,
        clip_model_id: str = "openai/clip-vit-base-patch16",
    ):
        super().__init__()
        try:
            from transformers import CLIPModel  # type: ignore
        except ImportError as e:
            raise ImportError(
                "Config C requer `pip install transformers`."
            ) from e

        self.clip_model_id = clip_model_id
        clip = CLIPModel.from_pretrained(clip_model_id)
        vm = clip.vision_model

        # Descobrir dims dinamicamente — funciona para B/16 (768/512), L/14 (1024/768), etc.
        vit_hidden: int = vm.config.hidden_size
        clip_proj_dim: int = clip.config.projection_dim
        self._vit_hidden = vit_hidden
        self._clip_proj_dim = clip_proj_dim

        self.embeddings = vm.embeddings
        self.pre_layrnorm = vm.pre_layrnorm
        self.encoder = vm.encoder
        self.post_layernorm = vm.post_layernorm
        self.visual_projection = clip.visual_projection

        # film_block_index: 0-based; clamp para [0, n_layers-1]
        n_layers = len(self.encoder.layers)
        self.film_block_index = max(0, min(int(film_block_index), n_layers - 1))
        self.use_text_conditioning = use_text_conditioning

        effective_cond_dim = clip_proj_dim if use_text_conditioning else cond_dim

        self.film_layer = FiLMLayer(
            cond_dim=effective_cond_dim,
            feature_channels=vit_hidden,
            hidden_dim=hidden_dim,
        )
        self.head = nn.Linear(clip_proj_dim, num_classes)

    def forward(self, x: torch.Tensor, z: Optional[torch.Tensor] = None) -> torch.Tensor:
        import torch.nn.functional as F
        hidden = self.embeddings(x)       # (B, 197, 768)
        hidden = self.pre_layrnorm(hidden)

        # Injeta FiLM no bloco alvo via forward hook para compatibilidade
        # com qualquer versao do transformers (evita chamar layers manualmente)
        handle = None
        if z is not None:
            _film = self.film_layer
            def _hook(module, inp, output):
                # Nesta versao do transformers CLIPEncoderLayer retorna tensor direto
                h = output                                           # (B, seq, 768)
                cls = _film(h[:, 0, :], z)                          # (B, 768)
                return torch.cat([cls.unsqueeze(1), h[:, 1:, :]], dim=1)
            handle = self.encoder.layers[self.film_block_index].register_forward_hook(_hook)

        try:
            enc_out = self.encoder(inputs_embeds=hidden, return_dict=False)
        finally:
            if handle is not None:
                handle.remove()

        hidden = enc_out[0]                                          # (B, 197, 768)
        cls_final = self.post_layernorm(hidden[:, 0, :])             # (B, 768)
        v = self.visual_projection(cls_final)                        # (B, 512)
        v = F.normalize(v, dim=-1)
        return self.head(v)                                          # (B, 7)

    def film_num_params(self) -> int:
        return sum(p.numel() for p in self.film_layer.parameters() if p.requires_grad)

    def backbone_num_params(self) -> int:
        film_ids = {id(p) for p in self.film_layer.parameters()}
        head_ids = {id(p) for p in self.head.parameters()}
        return sum(
            p.numel() for p in self.parameters()
            if id(p) not in film_ids and id(p) not in head_ids and p.requires_grad
        )


class SigLIPWithFiLM(nn.Module):
    """Config D — SigLIP-SO400M + FiLM (backbone do SOTA FaceScanPaliGemma 2026).

    D1/D2: use_film=False — SigLIP puro (baseline, replica backbone do SOTA).
    D3/D4: use_film=True  — SigLIP + FiLM(z_mst) no bloco film_block_index.

    Diferença metodológica vs FaceScanPaliGemma: inferência via classification head,
    não text generation (documentar na dissertação, Cap. 5).
    """

    def __init__(
        self,
        cond_dim: int = 10,
        hidden_dim: int = 128,
        num_classes: int = 7,
        film_block_index: int = 26,
        siglip_model_id: str = "google/siglip-so400m-patch14-224",
        use_film: bool = True,
    ):
        super().__init__()
        try:
            from transformers import SiglipVisionModel  # type: ignore
        except ImportError as e:
            raise ImportError("Config D requer `pip install transformers>=4.38`") from e

        self.use_film = use_film
        self.siglip_model_id = siglip_model_id

        vm = SiglipVisionModel.from_pretrained(siglip_model_id)
        vt = vm  # transformers>=5.0: embeddings/encoder/post_layernorm diretamente em SiglipVisionModel

        vit_hidden: int = vt.config.hidden_size  # 1152 for SO400M
        n_layers: int = len(vt.encoder.layers)
        self.film_block_index = max(0, min(int(film_block_index), n_layers - 1))
        self._vit_hidden = vit_hidden

        self.embeddings = vt.embeddings
        self.encoder = vt.encoder
        self.post_layernorm = vt.post_layernorm

        if use_film:
            self.film_layer = FiLMLayer(
                cond_dim=cond_dim,
                feature_channels=vit_hidden,
                hidden_dim=hidden_dim,
            )

        self.head = nn.Linear(vit_hidden, num_classes)
        del vm  # libera memória do modelo completo

    def forward(self, x: torch.Tensor, z: Optional[torch.Tensor] = None) -> torch.Tensor:
        hidden = self.embeddings(pixel_values=x)  # (B, N, 1152) — SigLIP usa mean pooling

        handle = None
        if z is not None and self.use_film:
            _film = self.film_layer
            def _hook(module, inp, output):
                h = output[0] if isinstance(output, tuple) else output  # (B, N, D)
                B, N, D = h.shape
                h_flat = h.reshape(B * N, D)
                z_rep = z.unsqueeze(1).expand(B, N, z.shape[-1]).reshape(B * N, z.shape[-1]).contiguous()
                h_mod = _film(h_flat, z_rep).reshape(B, N, D)
                return (h_mod,) + output[1:] if isinstance(output, tuple) else h_mod
            handle = self.encoder.layers[self.film_block_index].register_forward_hook(_hook)

        try:
            enc_out = self.encoder(inputs_embeds=hidden, return_dict=True)
        finally:
            if handle is not None:
                handle.remove()

        last_hidden = enc_out.last_hidden_state   # (B, N, 1152)
        normed = self.post_layernorm(last_hidden)  # (B, N, 1152)
        pooled = normed.mean(dim=1)               # (B, 1152) — mean pooling (sem CLS)
        return self.head(pooled)                  # (B, 7)

    def film_num_params(self) -> int:
        if not self.use_film:
            return 0
        return sum(p.numel() for p in self.film_layer.parameters() if p.requires_grad)

    def backbone_num_params(self) -> int:
        exclude = {id(p) for p in self.head.parameters()}
        if self.use_film:
            exclude.update(id(p) for p in self.film_layer.parameters())
        return sum(p.numel() for p in self.parameters() if id(p) not in exclude and p.requires_grad)
