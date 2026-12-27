#!/usr/bin/env python3
"""
Supplementary Layers Package: Composable Optical & Neural Lenses and Hot-Pluggable
Insert-Between-Layers Supplementary Transformers & Zero-Init LoRA Adapters.

Pure Python 3 stdlib — zero external dependencies.
Supports independent parallel imports for optional sibling modules
(`guided_conditioning` and `adjustments_and_composer`).
"""
from __future__ import annotations

from . import lenses_and_optics
from . import transformers_and_adapters
from .lenses_and_optics import (
    LENS_REGISTRY,
    SceneField,
    apply_lens,
    compose_lens_stack,
    run_lens_benchmark,
    sample_scene_field,
)
from .transformers_and_adapters import (
    TRANSFORMER_REGISTRY,
    ZeroInitLoRAAdapter,
    run_bidirectional_geo_light_coattention,
    run_per_depth_cross_attention,
    run_semantic_pbr_palette_transformer,
    run_temporal_flow_consistency_transformer,
    run_transformer_benchmark,
    run_triplane_to_octree_bridge,
    run_zero_init_lora_style_adapter,
)

# Defensive optional imports so sibling modules can evolve or be imported in parallel
try:
    from . import guided_conditioning  # type: ignore[import-not-found]
except ImportError:
    guided_conditioning = None  # type: ignore[assignment]

try:
    from . import adjustments_and_composer  # type: ignore[import-not-found]
except ImportError:
    adjustments_and_composer = None  # type: ignore[assignment]

try:
    from . import embedding_selector_hub  # type: ignore[import-not-found]
except ImportError:
    embedding_selector_hub = None  # type: ignore[assignment]

__all__ = [
    "lenses_and_optics",
    "transformers_and_adapters",
    "guided_conditioning",
    "adjustments_and_composer",
    "embedding_selector_hub",
    "LENS_REGISTRY",
    "SceneField",
    "sample_scene_field",
    "apply_lens",
    "compose_lens_stack",
    "run_lens_benchmark",
    "TRANSFORMER_REGISTRY",
    "ZeroInitLoRAAdapter",
    "run_per_depth_cross_attention",
    "run_zero_init_lora_style_adapter",
    "run_temporal_flow_consistency_transformer",
    "run_triplane_to_octree_bridge",
    "run_bidirectional_geo_light_coattention",
    "run_semantic_pbr_palette_transformer",
    "run_transformer_benchmark",
]
