"""Condicionamento arquitetural — Etapa 2 do pipeline (Cap. 4 §4.6–§4.7)."""

from face_bias.conditioning.clip_prompts import (
    CLIP_EMBED_DIM,
    DEFAULT_MODEL,
    DEFAULT_TEMPLATE,
    CLIPPromptEnsembler,
    build_prompts,
)
from face_bias.conditioning.film import (
    FiLMLayer,
    MLPFilmGenerator,
    compute_film_overhead,
)
from face_bias.conditioning.injector import (
    CLIPViTWithFiLM,
    CONVNEXT_TINY_STAGE_CHANNELS,
    FiLMConditionedConvNeXt,
    MultiScaleFiLMConvNeXt,
    SigLIPWithFiLM,
    wrap_convnext_with_film,
    wrap_convnext_with_multiscale_film,
)

__all__ = [
    "CLIP_EMBED_DIM",
    "CLIPPromptEnsembler",
    "CLIPViTWithFiLM",
    "CONVNEXT_TINY_STAGE_CHANNELS",
    "DEFAULT_MODEL",
    "DEFAULT_TEMPLATE",
    "FiLMConditionedConvNeXt",
    "FiLMLayer",
    "MLPFilmGenerator",
    "MultiScaleFiLMConvNeXt",
    "SigLIPWithFiLM",
    "build_prompts",
    "compute_film_overhead",
    "wrap_convnext_with_film",
    "wrap_convnext_with_multiscale_film",
]
