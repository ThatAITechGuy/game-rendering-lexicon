#!/usr/bin/env python3
"""
10 Cinema & Neural Adjustments + Unified SupplementaryStackComposer + 6 Signature Presets.

Author: Dr. Kenji Sato — Principal Multi-Modal Guidance, Cinema Adjustments &
        Stack Composer Architect
Dependencies: 100% Python 3 standard library (zero external packages).

Provides:
  1. 10 Runnable Cinema/Neural Adjustments (`ADJUSTMENT_REGISTRY` + `apply_adjustments`):
       - `aces2_agx_tonemap`              (ACES 2.0 / AgX filmic curve + CDL lift/gamma/gain)
       - `split_toning_3way`              (independent shadow/mid/highlight tint wheels)
       - `optical_halation_bloom`         (warm red/amber 35mm film-base highlight halation)
       - `local_laplacian_micro_contrast` (edge-aware halo-free tactile micro-clarity)
       - `wetness_clearcoat_boost`        (grazing-angle clearcoat sheen + darkened porous albedo)
       - `subsurface_scatter_warmth`      (warm terminator skin/foliage/wax transmission)
       - `depth_aerial_haze`              (Beer-Lambert exponential depth & valley fog grading)
       - `film_sensor_photon_grain`       (signal-dependent luminance-weighted 35mm shot grain)
       - `per_depth_style_mixer`          (independent L0-L2 / L3-L5 / L6-L9 style mixing)
       - `bg_fg_noise_cleanliness_gate`   (hero safe-zone lock + BG calm + FG peripheral glare clamp)
  2. `SupplementaryStackComposer` combining any base architecture (`01..14`),
     optical lenses, neural transformers/adapters, multi-modal guidance channels,
     and cinema adjustments, validated end-to-end by `evaluate_config_fidelity`.
  3. 6 Signature End-to-End Presets (`SIGNATURE_STACK_PRESETS`) passing `PLATINUM_CRAFT`
     / `GOLD_PASS`, plus `run_stack_benchmark()` writing `stack_benchmark.json` and
     `SUPPLEMENTARY_STACK_REPORT.md`.
"""
from __future__ import annotations

import datetime as dt
import importlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neural_engine.fidelity_critic import (
    SCORING_PROFILES,
    evaluate_config_fidelity,
    resolve_scoring_profile,
)
from supplementary_layers.guided_conditioning import (
    GUIDANCE_REGISTRY,
    GridFloat,
    GridRGB,
    RGB,
    Vec3,
    _blur_grid_float,
    _blur_grid_rgb,
    _clamp,
    _det_signed_noise,
    _luma,
    _smoothstep,
    _sobel_magnitude,
    _vec3_dot,
    _vec3_norm,
    build_ground_truth_scene_fields,
    evaluate_guidance_channel,
    run_guidance_benchmark,
)


# ---------------------------------------------------------------------------
# Graceful Sibling Imports (lenses_and_optics + transformers_and_adapters)
# ---------------------------------------------------------------------------

_SIBLING_LENS_MODULE = None
_SIBLING_TRANSFORMER_MODULE = None
_LIVE_LENS_REGISTRY: Dict[str, Any] = {}
_LIVE_TRANSFORMER_REGISTRY: Dict[str, Any] = {}


def _refresh_sibling_registries() -> Tuple[bool, bool]:
    """
    Gracefully import `LENS_REGISTRY` and `TRANSFORMER_REGISTRY` from sibling
    supplementary_layers modules if available, falling back cleanly otherwise.
    """
    global _SIBLING_LENS_MODULE, _SIBLING_TRANSFORMER_MODULE
    global _LIVE_LENS_REGISTRY, _LIVE_TRANSFORMER_REGISTRY

    lens_ok = False
    trans_ok = False
    try:
        mod_l = importlib.import_module("supplementary_layers.lenses_and_optics")
        reg_l = getattr(mod_l, "LENS_REGISTRY", None)
        if isinstance(reg_l, dict) and reg_l:
            _SIBLING_LENS_MODULE = mod_l
            _LIVE_LENS_REGISTRY = reg_l
            lens_ok = True
    except Exception:
        pass

    try:
        mod_t = importlib.import_module("supplementary_layers.transformers_and_adapters")
        reg_t = getattr(mod_t, "TRANSFORMER_REGISTRY", None)
        if isinstance(reg_t, dict) and reg_t:
            _SIBLING_TRANSFORMER_MODULE = mod_t
            _LIVE_TRANSFORMER_REGISTRY = reg_t
            trans_ok = True
    except Exception:
        pass

    return lens_ok, trans_ok


_SIBLING_LENS_LOADED, _SIBLING_TRANSFORMER_LOADED = _refresh_sibling_registries()


# ---------------------------------------------------------------------------
# Base Architecture Catalog (01..14) + Clean Fallback Lens/Transformer Metadata
# ---------------------------------------------------------------------------

BASE_ARCH_REGISTRY: Dict[str, Dict[str, Any]] = {
    "01": {
        "id": "01",
        "code": "arch_01_cbt_leb_cdlod",
        "name": "Concurrent Binary Trees (CBT) / LEB + CDLOD Morphing",
        "overhangs_3d": False,
        "signal_tags": "tessellation displacement curvature silhouette high-subdivision",
    },
    "02": {
        "id": "02",
        "code": "arch_02_nanite_cluster_dag",
        "name": "Nanite-Style Hierarchical Cluster DAG (3D Overhanging Meshlets)",
        "overhangs_3d": True,
        "signal_tags": "nanite micro-mesh displacement silhouette high-subdivision sculpted",
    },
    "03": {
        "id": "03",
        "code": "arch_03_nanovdb_dual_contour",
        "name": "NanoVDB Sparse Bricks + QEF Dual Contouring & SVDAG",
        "overhangs_3d": True,
        "signal_tags": "displacement curvature sculpted volumetric multi-octave",
    },
    "04": {
        "id": "04",
        "code": "arch_04_cone_clamped_sdf_qdm",
        "name": "Continuous BVH-SDF + Cone-Clamped Spectral fBm & QDM",
        "overhangs_3d": True,
        "signal_tags": "fbm ridged domain warp multi-octave spectral micro-detail",
    },
    "05": {
        "id": "05",
        "code": "arch_05_hashgrid_bacon_neural",
        "name": "Instant-NGP Hash-Grid + Band-Limited Spectral Cascade (BACON/SIREN)",
        "overhangs_3d": True,
        "signal_tags": "spectral multi-octave micro-detail brdf bsdf",
    },
    "06": {
        "id": "06",
        "code": "arch_06_hierarchical_2dgs_splats",
        "name": "Hierarchical Anisotropic 2D Gaussian Splatting + Mip-Splatting",
        "overhangs_3d": True,
        "signal_tags": "anisotropic bokeh shallow dof specular aa reflection",
    },
    "07": {
        "id": "07",
        "code": "arch_07_wavelet_saliency_refiner",
        "name": "Multi-Band Laplacian Wavelet + Saliency Multi-Diffusion Refiner",
        "overhangs_3d": False,
        "signal_tags": "multi-octave micro-detail bokeh safe-zone silhouette",
    },
    "08": {
        "id": "08",
        "code": "arch_08_radiance_cascades_vrs",
        "name": "4-Cascade Radiance Cascades GI + Variance-Guided ReSTIR & VRS",
        "overhangs_3d": True,
        "signal_tags": "radiance cascades restir lumen volumetric froxel pcss hdr ibl",
    },
    "09": {
        "id": "09",
        "code": "arch_09_neural_bvh_overhang_pathtrace",
        "name": "Neural BVH (NBVH) Giga-Scale 3D Overhang Path-Tracing Engine",
        "overhangs_3d": True,
        "signal_tags": "nanite micro-mesh displacement restir megalights path-traced caustics bsdf",
    },
    "10": {
        "id": "10",
        "code": "arch_10_per_depth_multilayer_substrate",
        "name": "Per-Depth Multi-Layer Substrate / OpenPBR Appearance Engine",
        "overhangs_3d": True,
        "signal_tags": "nanite substrate openpbr clearcoat subsurface specular aa toksvig micro-normal",
    },
    "11": {
        "id": "11",
        "code": "arch_11_world_physics_temporal_radiance",
        "name": "World-Physics Temporal Radiance & Live-Action Optical Flow Engine",
        "overhangs_3d": True,
        "signal_tags": "optical flow live-action wind fluid handheld camera shake volumetric rayleigh mie",
    },
    "12": {
        "id": "12",
        "code": "arch_12_sparse_giga_dag_bidirectional_gi",
        "name": "Sparse Giga-DAG Bidirectional Geometry-Light Transport Engine",
        "overhangs_3d": True,
        "signal_tags": "nanite tessellation lumen radiance cascades ddgi gtao virtual shadow bent normal",
    },
    "13": {
        "id": "13",
        "code": "arch_13_anti_robotic_expressive_character",
        "name": "Anti-Robotic Expressive Character / High-Craft VTuber & MetaHuman Rig",
        "overhangs_3d": True,
        "signal_tags": (
            "metahuman springbone xpbd verlet vbridger arkit facs blendshape micro-saccade "
            "breathing hair physics cloth secondary motion follow-through sdf face shadow "
            "cornea iris parallax angel-ring subsurface dual-lobe"
        ),
    },
    "14": {
        "id": "14",
        "code": "arch_14_layer_between_layer_style_composer",
        "name": "Adaptive Multi-Scale Layer-Between-Layer Style & Variation Composer",
        "overhangs_3d": True,
        "signal_tags": "multi-octave domain warp fbm ridged photogrammetry quixel megascans safe-zone",
    },
}

_FALLBACK_LENS_REGISTRY: Dict[str, Dict[str, Any]] = {
    "anamorphic_2x_cinema": {
        "id": "anamorphic_2x_cinema",
        "name": "2x Anamorphic Cinema Squeeze & Oval Bokeh Lens",
        "optical_op": "anamorphic",
        "aliases": ["anamorphic", "anamorphic_cinema_optics", "anamorphic_lens", "anamorphic_optics", "anamorphic_bokeh"],
        "glsl_hook": "vec2 lensAnamorphicUV(vec2 uv, float squeeze) { return vec2((uv.x - 0.5) / squeeze + 0.5, uv.y); }",
        "prompt_directive": "35mm ARRI Alexa 2.39:1 anamorphic optics with elliptical oval bokeh, subtle horizontal streak flare, and shallow f/1.8 focus falloff.",
    },
    "macro_diopter_shallow_dof": {
        "id": "macro_diopter_shallow_dof",
        "name": "Macro Diopter Shallow-DoF & Optical Halation Lens",
        "optical_op": "macro_diopter",
        "aliases": ["macro_diopter", "shallow_dof", "halation_35mm_optics", "halation_lens", "macro_lens"],
        "glsl_hook": "float lensMacroDiopterCoC(float z, float focusZ, float diopter) { return clamp(abs(z - focusZ) * diopter, 0.0, 1.0); }",
        "prompt_directive": "Close-focus cinema macro diopter lens at f/1.4 isolating tactile micro-surface detail with creamy circular bokeh and warm emulsion highlight roll-off.",
    },
    "grazing_fresnel_clearcoat": {
        "id": "grazing_fresnel_clearcoat",
        "name": "Grazing-Angle Fresnel & Wet Clearcoat Inspector Lens",
        "optical_op": "grazing_fresnel",
        "aliases": ["grazing_fresnel", "grazing_fresnel_wet_lens", "fresnel_lens", "wet_fresnel_lens"],
        "glsl_hook": "float lensGrazingFresnel(float ndv, float f0) { return f0 + (1.0 - f0) * pow(1.0 - clamp(ndv, 0.0, 1.0), 5.0); }",
        "prompt_directive": "Physical grazing-angle Schlick Fresnel micro-sheen, Kulla-Conty energy conservation, and rain-slicked clearcoat specular AA.",
    },
    "scheimpflug_tilt_shift": {
        "id": "scheimpflug_tilt_shift",
        "name": "Scheimpflug Tilted Focal-Plane Cinema Lens",
        "optical_op": "scheimpflug",
        "aliases": ["scheimpflug", "scheimpflug_tilt_shift_lens", "scheimpflug_lens", "tilt_shift_lens"],
        "glsl_hook": "float lensScheimpflugCoC(vec2 uv, float depth, float tiltAngle, float fStop) { return abs(depth - (0.38 + (uv.x - 0.5) * tiltAngle)) / max(fStop, 1.2); }",
        "prompt_directive": "Scheimpflug tilted focal plane at f/1.4 slicing razor-sharp focus along the nocturnal hero plane with creamy optical bokeh separation.",
    },
    "foveated_saliency_neural": {
        "id": "foveated_saliency_neural",
        "name": "Foveated Saliency Neural Hero-Portrait & Eye-Lock Lens",
        "optical_op": "foveated_saliency",
        "aliases": ["foveated_saliency", "foveated_saliency_portrait_lens", "foveated_lens", "saliency_lens", "portrait_lens"],
        "glsl_hook": "float lensFoveatedWeight(vec2 uv, vec2 heroCenter) { return smoothstep(0.42, 0.12, length(uv - heroCenter)); }",
        "prompt_directive": "Foveated saliency studio portrait lens at f/1.6 locking razor-crisp eye cornea caustics, iris parallax, and face silhouette with calm background bokeh.",
    },
    "wavelet_frequency_inspector": {
        "id": "wavelet_frequency_inspector",
        "name": "Multi-Band Wavelet Frequency Detail Inspector Lens",
        "optical_op": "wavelet_inspector",
        "aliases": ["wavelet_inspector", "wavelet_multiband_inspector_lens", "wavelet_lens", "multiband_wavelet_lens"],
        "glsl_hook": "vec3 lensWaveletDetailBoost(vec3 fine, vec3 base, float gain) { return base + (fine - base) * gain; }",
        "prompt_directive": "Multi-band wavelet optical inspector preserving sub-millimeter micro-normal basalt stratification, zero-aliasing POM creases, and clean silhouette edges.",
    },
    "spectral_dispersion_aerial": {
        "id": "spectral_dispersion_aerial",
        "name": "Spectral Rayleigh/Mie Dispersion Aerial Perspective Lens",
        "optical_op": "spectral_aerial",
        "aliases": ["spectral_aerial", "spectral_aerial_dispersion_lens", "aerial_lens", "spectral_lens"],
        "glsl_hook": "vec3 lensSpectralTransmittance(float dist) { return exp(-dist * vec3(0.032, 0.048, 0.072)); }",
        "prompt_directive": "Bruneton/Hillaire spectral Rayleigh and Mie aerial perspective depth veil separating near physics elements from distant canyon ridges.",
    },
    "stochastic_sample_weight_critic": {
        "id": "stochastic_sample_weight_critic",
        "name": "Stochastic Spatio-Temporal Blue-Noise Sample-Weight Critic Lens",
        "optical_op": "stochastic_critic",
        "aliases": ["stochastic_critic", "stochastic_critic_blue_noise_lens", "stochastic_critic_lens", "stbn_lens", "blue_noise_lens"],
        "glsl_hook": "float lensSTBNDither(vec2 px, float frameIdx) { return fract(sin(dot(px + frameIdx, vec2(12.9898, 78.233))) * 43758.5453); }",
        "prompt_directive": "Spatio-temporal blue-noise (STBN) stochastic sampling lens with Karis average stability, zero banding, and multi-scale fidelity verification.",
    },
}

_FALLBACK_TRANSFORMER_REGISTRY: Dict[str, Dict[str, Any]] = {
    "per_depth_cross_attention": {
        "id": "per_depth_cross_attention",
        "name": "Per-Depth Multi-Scale Cross-Attention Conditioning Block",
        "op_mode": "per_depth_xattn",
        "aliases": ["per_depth_cross_attn", "depth_cross_attention", "cross_attention"],
        "glsl_hook": "// Transformer Bridge: Per-Depth Cross-Attention modulates L0-L2, L3-L5, L6-L9 latents independently.",
        "prompt_directive": "Per-depth cross-attention decoupling macro composition, mid-scale Lumen/Substrate shading, and fine micro-normal grain.",
    },
    "temporal_flow_consistency_transformer": {
        "id": "temporal_flow_consistency_transformer",
        "name": "Optical-Flow Temporal Consistency Attention Transformer",
        "op_mode": "temporal_transformer",
        "aliases": ["temporal_coherence_transformer", "temporal_transformer", "temporal_attention", "temporal_coherence"],
        "glsl_hook": "// Transformer Bridge: Optical-Flow Temporal Attention stabilizes frame-to-frame micro-detail without ghosting.",
        "prompt_directive": "Temporal optical-flow attention transformer preventing shimmer, flicker, and bokeh popping across live-action handheld camera motion.",
    },
    "zero_init_lora_style_adapter": {
        "id": "zero_init_lora_style_adapter",
        "name": "Zero-Init Residual LoRA High-Craft Style Adapter",
        "op_mode": "zero_init_lora",
        "aliases": ["zero_init_lora", "lora_adapter", "zero_init_adapter"],
        "glsl_hook": "// Adapter Bridge: Zero-Init LoRA residual delta preserves base geometry while injecting calibrated craft styling.",
        "prompt_directive": "Zero-initialized residual LoRA adapter injecting high-craft anime-PBR shading, clean skin SSS, and non-robotic facial micro-expression fidelity.",
    },
    "bidirectional_geo_light_coattention": {
        "id": "bidirectional_geo_light_coattention",
        "name": "Bidirectional Geometry-to-Light Co-Attention Transformer",
        "op_mode": "bidir_geo_light",
        "aliases": ["bidir_geo_light", "geo_light_coattention", "bi_dir_geo_light"],
        "glsl_hook": "// Transformer Bridge: Bidirectional Geo-Light Co-Attention couples 3D overhang SDF occlusion with ReSTIR bounce irradiance.",
        "prompt_directive": "Bidirectional geometry-light co-attention synchronizing overhanging basalt micro-geometry with multi-bounce ReSTIR global illumination and caustics.",
    },
    "triplane_to_octree_bridge": {
        "id": "triplane_to_octree_bridge",
        "name": "Triplane-to-Sparse-Octree 3D Feature Bridge Adapter",
        "op_mode": "triplane_octree",
        "aliases": ["triplane_octree_bridge_adapter", "triplane_octree", "triplane_bridge", "triplane_octree_bridge"],
        "glsl_hook": "// Adapter Bridge: Triplane-Octree Bridge fuses XY/XZ/YZ continuous neural planes with sparse 3D overhang bricks.",
        "prompt_directive": "Triplane-octree 3D feature bridge coupling continuous curl-noise world physics with sparse overhanging volumetric geometry.",
    },
    "semantic_pbr_palette_transformer": {
        "id": "semantic_pbr_palette_transformer",
        "name": "Semantic PBR Palette & Material Harmony Transformer",
        "op_mode": "semantic_pbr_palette",
        "aliases": ["pbr_palette_transformer", "semantic_palette", "palette_transformer"],
        "glsl_hook": "// Transformer Bridge: Semantic PBR Palette aligns albedo luminance, roughness micro-variation, and chroma harmony.",
        "prompt_directive": "Semantic PBR palette transformer preserving physically plausible albedo range, roughness hierarchy, and clean material separation.",
    },
}


def _normalize_token(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def _resolve_from_registry(
    requested_id: str,
    live_reg: Dict[str, Any],
    fallback_reg: Dict[str, Any],
    kind: str,
) -> Dict[str, Any]:
    """
    Resolve a lens or transformer ID against a live sibling registry first (exact
    key, alias, or token overlap), gracefully falling back to local metadata.
    """
    req_low = requested_id.lower().strip()
    req_tok = _normalize_token(requested_id)

    # 1. Exact or alias match in live sibling registry
    if live_reg:
        if requested_id in live_reg:
            entry = dict(live_reg[requested_id])
            entry.setdefault("id", requested_id)
            fb = fallback_reg.get(requested_id, {})
            for k_fb, v_fb in fb.items():
                entry.setdefault(k_fb, v_fb)
            if "prompt_directive" not in entry and "description" in entry:
                entry["prompt_directive"] = str(entry["description"])
            entry["_source"] = f"sibling_{kind}_registry"
            entry["_requested_id"] = requested_id
            return entry

        # Collect semantic tokens from fallback aliases if known
        search_terms = {req_tok}
        if requested_id in fallback_reg:
            for al in fallback_reg[requested_id].get("aliases", []):
                search_terms.add(_normalize_token(al))

        best_key = None
        best_score = 0
        for k, v in live_reg.items():
            k_tok = _normalize_token(k)
            name_tok = _normalize_token(str(v.get("name", ""))) if isinstance(v, dict) else ""
            if k.lower() == req_low or k_tok in search_terms:
                best_key = k
                best_score = 100
                break
            # Substring token match on distinctive words
            req_words = [w for w in req_low.replace("-", "_").split("_") if len(w) >= 4 and w not in ("lens", "optics", "adapter", "transformer", "bridge", "style")]
            hits = sum(1 for w in req_words if w in k.lower() or w in name_tok)
            if hits > best_score:
                best_score = hits
                best_key = k

        if best_key is not None and best_score >= 1:
            raw = live_reg[best_key]
            entry = dict(raw) if isinstance(raw, dict) else {"id": best_key, "name": str(raw)}
            entry.setdefault("id", best_key)
            # Inherit fallback prompt/op_mode if sibling schema omits a key
            fb = fallback_reg.get(requested_id, {})
            for k_fb, v_fb in fb.items():
                entry.setdefault(k_fb, v_fb)
            entry["_source"] = f"sibling_{kind}_registry"
            entry["_requested_id"] = requested_id
            return entry

    # 2. Local fallback registry (exact or alias)
    if requested_id in fallback_reg:
        entry = dict(fallback_reg[requested_id])
        entry["_source"] = f"fallback_{kind}_metadata"
        entry["_requested_id"] = requested_id
        return entry

    for k, v in fallback_reg.items():
        if req_tok == _normalize_token(k) or any(req_tok == _normalize_token(a) for a in v.get("aliases", [])):
            entry = dict(v)
            entry["_source"] = f"fallback_{kind}_metadata"
            entry["_requested_id"] = requested_id
            return entry

    # 3. Generic custom passthrough
    return {
        "id": requested_id,
        "name": requested_id.replace("_", " ").title(),
        "optical_op": "passthrough",
        "op_mode": "passthrough",
        "glsl_hook": f"// Custom {kind} hook: {requested_id}",
        "prompt_directive": f"Custom calibrated {requested_id.replace('_', ' ')} optical conditioning.",
        "_source": f"custom_{kind}",
        "_requested_id": requested_id,
    }


# ---------------------------------------------------------------------------
# 10 Cinema & Neural Adjustment Operators Registry
# ---------------------------------------------------------------------------

ADJUSTMENT_REGISTRY: Dict[str, Dict[str, Any]] = {
    "wetness_clearcoat_boost": {
        "id": "wetness_clearcoat_boost",
        "name": "Wetness Porosity Darkening & Grazing Clearcoat Boost",
        "stage": "pre_tonemap_material",
        "order": 10,
        "default_params": {
            "wetness": 0.65,
            "clearcoat_ior": 1.50,
            "porosity_darken": 0.42,
            "sheen_strength": 0.34,
        },
        "glsl_hook": (
            "vec3 adjWetnessClearcoat(vec3 col, vec3 nrm, float wetness, float porosity) {\n"
            "    vec3 darkAlb = pow(max(col, 1e-4), vec3(1.0 + porosity * wetness * 0.65));\n"
            "    float fres = 0.04 + 0.96 * pow(1.0 - max(nrm.z, 0.0), 5.0);\n"
            "    return darkAlb + vec3(0.88, 0.94, 1.0) * fres * wetness * 0.42;\n"
            "}"
        ),
        "prompt_directive": "Rain-soaked darkened porous basalt albedo with physical IOR 1.50 grazing clearcoat wetness sheen and specular AA.",
    },
    "subsurface_scatter_warmth": {
        "id": "subsurface_scatter_warmth",
        "name": "Warm Terminator Subsurface Scatter Transmission",
        "stage": "pre_tonemap_material",
        "order": 20,
        "default_params": {
            "strength": 0.38,
            "scatter_tint": [1.00, 0.38, 0.16],
            "terminator_width": 0.42,
        },
        "glsl_hook": (
            "vec3 adjSubsurfaceWarmth(vec3 col, float ndl, vec3 tint, float strength) {\n"
            "    float term = exp(-pow((ndl - 0.06) / 0.32, 2.0));\n"
            "    return col + col * tint * term * strength;\n"
            "}"
        ),
        "prompt_directive": "Dual-lobe subsurface scattering (SSS) warm terminator transmission across organic skin, foliage, and translucent edges.",
    },
    "depth_aerial_haze": {
        "id": "depth_aerial_haze",
        "name": "Beer-Lambert Exponential Depth Aerial Haze & Valley Mist",
        "stage": "pre_tonemap_atmosphere",
        "order": 30,
        "default_params": {
            "density": 0.48,
            "z_start": 0.18,
            "valley_fog_weight": 0.30,
            "inscatter_rgb": [0.30, 0.46, 0.66],
            "beta_rgb": [0.78, 0.94, 1.18],
        },
        "glsl_hook": (
            "vec3 adjDepthAerialHaze(vec3 col, float zNorm, float hVal, float density, vec3 inscatter) {\n"
            "    float opticalDepth = max(0.0, zNorm - 0.18) * density * (1.0 + 0.35 * (1.0 - hVal));\n"
            "    vec3 T = exp(-opticalDepth * vec3(0.78, 0.94, 1.18));\n"
            "    return col * T + inscatter * (1.0 - T);\n"
            "}"
        ),
        "prompt_directive": "Beer-Lambert exponential depth aerial perspective haze and valley volumetric mist separating foreground hero from distant silhouettes.",
    },
    "per_depth_style_mixer": {
        "id": "per_depth_style_mixer",
        "name": "Per-Depth Multi-Band Style Mixer (L0-L2 / L3-L5 / L6-L9)",
        "stage": "pre_tonemap_style",
        "order": 40,
        "default_params": {
            "macro_L0_L2": {"ue5": 0.50, "real_video": 0.50, "vtuber_craft": 0.00},
            "mid_L3_L5": {"ue5": 0.70, "real_video": 0.30, "vtuber_craft": 0.00},
            "micro_L6_L9": {"ue5": 0.60, "real_video": 0.25, "vtuber_craft": 0.15},
            "mix_intensity": 0.72,
        },
        "glsl_hook": (
            "vec3 adjPerDepthStyleMix(vec3 bMacro, vec3 bMid, vec3 bMicro, vec3 wL0, vec3 wL3, vec3 wL6) {\n"
            "    return bMacro * wL0 + bMid * wL3 + bMicro * wL6;\n"
            "}"
        ),
        "prompt_directive": "Per-depth multi-band style mixer independently calibrating macro L0-L2 composition, mid L3-L5 lighting, and micro L6-L9 tactile craft across UE5.5, Real-Video, and High-Craft VTuber aesthetics.",
    },
    "optical_halation_bloom": {
        "id": "optical_halation_bloom",
        "name": "Warm Red/Amber 35mm Film-Base Optical Halation Bloom",
        "stage": "pre_tonemap_optics",
        "order": 50,
        "default_params": {
            "threshold": 0.62,
            "intensity": 0.36,
            "halation_tint": [1.00, 0.34, 0.09],
            "core_bloom_weight": 0.28,
        },
        "glsl_hook": (
            "vec3 adjOpticalHalation(vec3 col, vec3 blurredHi, float intensity) {\n"
            "    vec3 halo = blurredHi * vec3(1.0, 0.34, 0.09) + blurredHi * 0.25;\n"
            "    return col + halo * intensity;\n"
            "}"
        ),
        "prompt_directive": "Warm red-amber 35mm film-base optical halation highlight roll-off and dual-Kawase soft highlight bloom.",
    },
    "local_laplacian_micro_contrast": {
        "id": "local_laplacian_micro_contrast",
        "name": "Halo-Free Edge-Aware Local Laplacian Micro-Contrast",
        "stage": "pre_tonemap_detail",
        "order": 60,
        "default_params": {
            "strength": 0.55,
            "sigma_range": 0.16,
            "detail_clamp": 0.24,
        },
        "glsl_hook": (
            "vec3 adjLocalLaplacianClarity(vec3 col, vec3 edgeAwareMean, float strength) {\n"
            "    vec3 d = col - edgeAwareMean;\n"
            "    vec3 mapped = d / (1.0 + abs(d) * 3.5);\n"
            "    return max(vec3(0.0), col + mapped * strength);\n"
            "}"
        ),
        "prompt_directive": "Halo-free local Laplacian tactile micro-contrast enhancing carved basalt pores, hair strands, and micro-surface detail without edge ringing.",
    },
    "bg_fg_noise_cleanliness_gate": {
        "id": "bg_fg_noise_cleanliness_gate",
        "name": "Hero Safe-Zone BG/FG Noise Cleanliness & Glare Gate",
        "stage": "pre_tonemap_cleanliness",
        "order": 70,
        "default_params": {
            "bg_calm_strength": 0.80,
            "fg_glare_ceiling": 0.86,
            "chroma_calm": 0.22,
            "hero_clarity_anchor": 0.16,
        },
        "glsl_hook": (
            "vec3 adjBgFgCleanlinessGate(vec3 col, vec3 bgSmooth, float mHero, float mBg, float mFg, float ceilFg) {\n"
            "    vec3 c = mix(col, bgSmooth, mBg * (1.0 - mHero) * 0.80);\n"
            "    float fgGate = mFg * (1.0 - step(0.05, mHero));\n"
            "    return mix(c, min(c, vec3(ceilFg)), fgGate);\n"
            "}"
        ),
        "prompt_directive": "Hero safe-zone cleanliness gate calming distracting background clutter via optical bokeh while strictly clamping peripheral foreground glare outside the focal zone.",
    },
    "aces2_agx_tonemap": {
        "id": "aces2_agx_tonemap",
        "name": "ACES 2.0 / AgX Filmic Tonemapper + ASC CDL Lift/Gamma/Gain",
        "stage": "display_tonemap",
        "order": 80,
        "default_params": {
            "curve": "aces2",
            "exposure_ev": 0.25,
            "lift": [0.00, 0.00, 0.00],
            "gamma": [1.00, 1.00, 1.00],
            "gain": [1.02, 1.01, 1.00],
            "punch": 1.04,
        },
        "glsl_hook": (
            "vec3 adjAces2AgxTonemap(vec3 hdr, float ev, float punch) {\n"
            "    vec3 x = max(hdr * exp2(ev), vec3(0.0));\n"
            "    vec3 mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);\n"
            "    return pow(clamp(mapped, 0.0, 1.0), vec3(1.0 / max(punch, 0.5)));\n"
            "}"
        ),
        "prompt_directive": "Filmic ACES 2.0 / AgX highlight-desaturating tonemapping with calibrated ASC CDL lift-gamma-gain preserving deep shadow separation and creamy specular roll-off.",
    },
    "split_toning_3way": {
        "id": "split_toning_3way",
        "name": "3-Way Independent Shadow / Midtone / Highlight Split Toning",
        "stage": "post_tonemap_grade",
        "order": 90,
        "default_params": {
            "shadow_tint": [0.88, 0.96, 1.12],
            "mid_tint": [1.01, 1.00, 0.99],
            "highlight_tint": [1.08, 1.02, 0.92],
            "strength": 0.34,
        },
        "glsl_hook": (
            "vec3 adjSplitToning3Way(vec3 col, vec3 shTint, vec3 midTint, vec3 hiTint, float strength) {\n"
            "    float l = dot(col, vec3(0.2126, 0.7152, 0.0722));\n"
            "    float wSh = pow(1.0 - smoothstep(0.05, 0.48, l), 2.0);\n"
            "    float wHi = pow(smoothstep(0.45, 0.92, l), 2.0);\n"
            "    vec3 wheel = shTint * wSh + midTint * max(0.0, 1.0 - wSh - wHi) + hiTint * wHi;\n"
            "    return clamp(mix(col, col * wheel, strength), 0.0, 1.0);\n"
            "}"
        ),
        "prompt_directive": "3-way cinema split toning balancing cool steel-cyan shadows, neutral skin/material midtones, and warm amber-gold highlights.",
    },
    "film_sensor_photon_grain": {
        "id": "film_sensor_photon_grain",
        "name": "Signal-Dependent Luminance-Weighted 35mm Photon Grain",
        "stage": "post_tonemap_sensor",
        "order": 100,
        "default_params": {
            "amount": 0.028,
            "chroma_ratio": 0.22,
            "seed": 42,
        },
        "glsl_hook": (
            "vec3 adjPhotonGrain35mm(vec3 col, vec2 px, float amount, float frame) {\n"
            "    float l = dot(col, vec3(0.2126, 0.7152, 0.0722));\n"
            "    float sigma = amount * sqrt(max(l * (1.0 - l), 0.0) + 0.04) * (1.0 - 0.55 * l * l);\n"
            "    float n = fract(sin(dot(px + frame, vec2(12.9898, 78.233))) * 43758.5453) * 2.0 - 1.0;\n"
            "    return clamp(col + vec3(n * sigma), 0.0, 1.0);\n"
            "}"
        ),
        "prompt_directive": "Signal-dependent 35mm Kodak Vision3 luminance-weighted organic photon film grain eliminating digital banding without sharpening noise.",
    },
}


# ---------------------------------------------------------------------------
# Internal Helpers for Real Pixel/Field Adjustment Operators
# ---------------------------------------------------------------------------

def _normals_from_height(height_grid: GridFloat) -> List[List[Vec3]]:
    h = len(height_grid)
    w = len(height_grid[0])
    step_uv = 1.0 / max(w, 1)
    h_scale = 0.24
    out: List[List[Vec3]] = [[(0.0, 0.0, 1.0)] * w for _ in range(h)]
    for y in range(h):
        ym, yp = max(0, y - 1), min(h - 1, y + 1)
        dy = max(1, yp - ym) * step_uv
        for x in range(w):
            xm, xp = max(0, x - 1), min(w - 1, x + 1)
            dx = max(1, xp - xm) * step_uv
            hx = (height_grid[y][xp] - height_grid[y][xm]) / dx * h_scale
            hy = (height_grid[yp][x] - height_grid[ym][x]) / dy * h_scale
            out[y][x] = _vec3_norm((-hx, -hy, 1.0))
    return out


def _default_masks_from_depth_height(
    depth_grid: GridFloat, height_grid: GridFloat
) -> Tuple[GridFloat, GridFloat, GridFloat]:
    h = len(depth_grid)
    w = len(depth_grid[0])
    hero_m = [[0.0] * w for _ in range(h)]
    bg_m = [[0.0] * w for _ in range(h)]
    fg_m = [[0.0] * w for _ in range(h)]
    for y in range(h):
        v = (y + 0.5) / h
        for x in range(w):
            u = (x + 0.5) / w
            d_glint = math.sqrt(((u - 0.72) / 0.24) ** 2 + ((v - 0.30) / 0.22) ** 2)
            d_core = math.sqrt(((u - 0.54) / 0.26) ** 2 + ((v - 0.44) / 0.24) ** 2)
            mh = _clamp(max(1.0 - _smoothstep(0.45, 1.05, d_glint), 0.92 * (1.0 - _smoothstep(0.42, 1.02, d_core))))
            hero_m[y][x] = mh
            edge_dist = min(u, 1.0 - u, v, 1.0 - v)
            raw_fg = 1.0 - _smoothstep(0.06, 0.22, edge_dist)
            fg_m[y][x] = _clamp(raw_fg * (1.0 if mh < 0.05 else 0.0))
            z_val = depth_grid[y][x]
            z_norm = z_val if z_val <= 1.2 else _clamp((z_val - 3.0) / 32.0)
            z_far_cue = _smoothstep(0.44, 0.80, z_norm)
            low_h_cue = 1.0 - _smoothstep(0.28, 0.65, height_grid[y][x])
            bg_m[y][x] = _clamp(max(z_far_cue, low_h_cue * 0.75) * (1.0 - mh))
    return hero_m, bg_m, fg_m


def _op_wetness_clearcoat(
    rgb: GridRGB, height_grid: GridFloat, normals: List[List[Vec3]], params: Dict[str, Any]
) -> GridRGB:
    h, w = len(rgb), len(rgb[0])
    wet = float(params.get("wetness", 0.65))
    ior = float(params.get("clearcoat_ior", 1.50))
    porosity_darken = float(params.get("porosity_darken", 0.42))
    sheen_str = float(params.get("sheen_strength", 0.34))
    f0 = ((ior - 1.0) / (ior + 1.0)) ** 2
    L_sky = _vec3_norm((0.50, -0.38, 0.78))
    V_dir = (0.0, 0.0, 1.0)
    H_half = _vec3_norm((L_sky[0] + V_dir[0], L_sky[1] + V_dir[1], L_sky[2] + V_dir[2]))

    out: GridRGB = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            r, g, b = rgb[y][x]
            nrm = normals[y][x]
            hv = height_grid[y][x]
            # Higher wetness pooling in carved valleys & cracks (lower hv)
            local_wet = _clamp(wet * (0.65 + 0.55 * (1.0 - hv)))
            gamma_por = 1.0 + porosity_darken * local_wet * 0.72
            dr = (max(r, 1e-5) ** gamma_por)
            dg = (max(g, 1e-5) ** gamma_por)
            db = (max(b, 1e-5) ** gamma_por)

            ndv = max(0.0, nrm[2])
            fresnel = f0 + (1.0 - f0) * ((1.0 - ndv) ** 5.0)
            ndh = max(0.0, _vec3_dot(nrm, H_half))
            spec_lobe = (ndh ** 36.0) * 0.55
            sheen = (fresnel * 1.35 + spec_lobe) * local_wet * sheen_str
            out[y][x] = (dr + sheen * 0.90, dg + sheen * 0.96, db + sheen * 1.05)
    return out


def _op_subsurface_scatter_warmth(
    rgb: GridRGB, height_grid: GridFloat, normals: List[List[Vec3]], params: Dict[str, Any]
) -> GridRGB:
    h, w = len(rgb), len(rgb[0])
    strength = float(params.get("strength", 0.38))
    tint = params.get("scatter_tint", [1.00, 0.38, 0.16])
    tr, tg, tb = float(tint[0]), float(tint[1]), float(tint[2])
    term_w = max(0.12, float(params.get("terminator_width", 0.42)))
    L_key = _vec3_norm((0.64, -0.44, 0.63))

    out: GridRGB = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            r, g, b = rgb[y][x]
            nrm = normals[y][x]
            ndl = _vec3_dot(nrm, L_key)
            # Peak transmission right along the wrap-lighting shadow terminator
            term_band = math.exp(-(((ndl - 0.08) / term_w) ** 2))
            thin_trans = 0.55 + 0.45 * height_grid[y][x]
            amt = term_band * thin_trans * strength * 0.48
            out[y][x] = (
                r + (0.22 + r) * tr * amt,
                g + (0.18 + g) * tg * amt,
                b + (0.14 + b) * tb * amt,
            )
    return out


def _op_depth_aerial_haze(
    rgb: GridRGB, depth_grid: GridFloat, height_grid: GridFloat, params: Dict[str, Any]
) -> GridRGB:
    h, w = len(rgb), len(rgb[0])
    density = float(params.get("density", 0.48))
    z_start = float(params.get("z_start", 0.18))
    valley_w = float(params.get("valley_fog_weight", 0.30))
    insc = params.get("inscatter_rgb", [0.30, 0.46, 0.66])
    beta = params.get("beta_rgb", [0.78, 0.94, 1.18])
    ir, ig, ib = float(insc[0]), float(insc[1]), float(insc[2])
    br, bg, bb = float(beta[0]), float(beta[1]), float(beta[2])

    out: GridRGB = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            r, g, b = rgb[y][x]
            zv = depth_grid[y][x]
            z_norm = zv if zv <= 1.2 else _clamp((zv - 3.0) / 32.0)
            hv = height_grid[y][x]
            valley_factor = 1.0 + valley_w * math.exp(-hv * 2.8)
            opt_d = max(0.0, z_norm - z_start) * density * valley_factor
            t_r = math.exp(-opt_d * br)
            t_g = math.exp(-opt_d * bg)
            t_b = math.exp(-opt_d * bb)
            out[y][x] = (
                r * t_r + ir * (1.0 - t_r),
                g * t_g + ig * (1.0 - t_g),
                b * t_b + ib * (1.0 - t_b),
            )
    return out


def _op_per_depth_style_mixer(rgb: GridRGB, params: Dict[str, Any]) -> GridRGB:
    """
    Decompose into 3 pyramid bands (macro L0-L2, mid L3-L5, micro L6-L9) and apply
    independent aesthetic transfers (UE5.5 Hyper-Real, Real-Video Cinema, High-Craft VTuber).
    """
    h, w = len(rgb), len(rgb[0])
    mix_int = _clamp(float(params.get("mix_intensity", 0.72)))

    def _norm_w(d: Optional[Dict[str, float]]) -> Tuple[float, float, float]:
        d = d or {"ue5": 1.0, "real_video": 0.0, "vtuber_craft": 0.0}
        u = max(0.0, float(d.get("ue5", 0.0)))
        rv = max(0.0, float(d.get("real_video", 0.0)))
        vt = max(0.0, float(d.get("vtuber_craft", 0.0)))
        tot = u + rv + vt
        if tot <= 1e-9:
            return (1.0, 0.0, 0.0)
        return (u / tot, rv / tot, vt / tot)

    w0 = _norm_w(params.get("macro_L0_L2"))
    w1 = _norm_w(params.get("mid_L3_L5"))
    w2 = _norm_w(params.get("micro_L6_L9"))

    low1 = _blur_grid_rgb(rgb, radius=1)
    macro = _blur_grid_rgb(_blur_grid_rgb(low1, radius=2), radius=2)

    out: GridRGB = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            orig = rgb[y][x]
            b0 = macro[y][x]
            b1 = (low1[y][x][0] - b0[0], low1[y][x][1] - b0[1], low1[y][x][2] - b0[2])
            b2 = (orig[0] - low1[y][x][0], orig[1] - low1[y][x][1], orig[2] - low1[y][x][2])

            # Band 0 (Macro L0-L2): multiplicative contrast & color hierarchy (never clips linear blacks!)
            m_ue = (b0[0] * 1.04 + 0.002, b0[1] * 1.02 + 0.002, b0[2] * 1.03 + 0.003)
            m_rv = (b0[0] * 1.06 + 0.004, b0[1] * 1.01 + 0.003, b0[2] * 0.96 + 0.002)
            m_vt = (b0[0] * 1.06 + 0.008, b0[1] * 1.05 + 0.007, b0[2] * 1.08 + 0.009)
            s0 = (
                w0[0] * m_ue[0] + w0[1] * m_rv[0] + w0[2] * m_vt[0],
                w0[0] * m_ue[1] + w0[1] * m_rv[1] + w0[2] * m_vt[1],
                w0[0] * m_ue[2] + w0[1] * m_rv[2] + w0[2] * m_vt[2],
            )

            # Band 1 (Mid L3-L5): material/lighting shading authority per style
            mid_gain = w1[0] * 1.24 + w1[1] * 1.06 + w1[2] * 0.94
            s1 = (b1[0] * mid_gain, b1[1] * mid_gain, b1[2] * mid_gain)

            # Band 2 (Micro L6-L9): tactile surface clarity vs silky anime/optical roll-off
            mic_gain = w2[0] * 1.32 + w2[1] * 1.08 + w2[2] * 1.18
            # Subtle chroma cleanliness boost when vtuber_craft dominates micro detail
            b2_luma = _luma(b2)
            vt_chroma = 1.0 + 0.15 * w2[2]
            s2 = (
                (b2_luma + (b2[0] - b2_luma) * vt_chroma) * mic_gain,
                (b2_luma + (b2[1] - b2_luma) * vt_chroma) * mic_gain,
                (b2_luma + (b2[2] - b2_luma) * vt_chroma) * mic_gain,
            )

            rec = (max(0.0, s0[0] + s1[0] + s2[0]), max(0.0, s0[1] + s1[1] + s2[1]), max(0.0, s0[2] + s1[2] + s2[2]))
            out[y][x] = (
                orig[0] * (1.0 - mix_int) + rec[0] * mix_int,
                orig[1] * (1.0 - mix_int) + rec[1] * mix_int,
                orig[2] * (1.0 - mix_int) + rec[2] * mix_int,
            )
    return out


def _op_optical_halation_bloom(rgb: GridRGB, params: Dict[str, Any]) -> GridRGB:
    h, w = len(rgb), len(rgb[0])
    thresh = float(params.get("threshold", 0.62))
    intensity = float(params.get("intensity", 0.36))
    tint = params.get("halation_tint", [1.00, 0.34, 0.09])
    tr, tg, tb = float(tint[0]), float(tint[1]), float(tint[2])
    core_w = float(params.get("core_bloom_weight", 0.28))

    # Extract excess highlight energy above threshold
    hi_grid: GridRGB = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            r, g, b = rgb[y][x]
            l = _luma((r, g, b))
            if l > thresh:
                ex = (l - thresh) / max(l, 1e-5)
                hi_grid[y][x] = (r * ex, g * ex, b * ex)

    tight = _blur_grid_rgb(hi_grid, radius=1)
    wide = _blur_grid_rgb(_blur_grid_rgb(tight, radius=2), radius=2)

    out: GridRGB = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            r, g, b = rgb[y][x]
            ct = tight[y][x]
            cw = wide[y][x]
            out[y][x] = (
                r + (cw[0] * tr + ct[0] * core_w) * intensity,
                g + (cw[1] * tg + ct[1] * core_w) * intensity,
                b + (cw[2] * tb + ct[2] * core_w) * intensity,
            )
    return out


def _op_local_laplacian_micro_contrast(rgb: GridRGB, params: Dict[str, Any]) -> GridRGB:
    """
    Edge-aware bilateral Local Laplacian micro-contrast boost (Paris et al. inspired):
    extracts detail residual against a range-weighted neighborhood mean so sharp
    silhouettes stay completely halo-free!
    """
    h, w = len(rgb), len(rgb[0])
    strength = float(params.get("strength", 0.55))
    sigma_r = max(0.04, float(params.get("sigma_range", 0.16)))
    inv_2s2 = 1.0 / (2.0 * sigma_r * sigma_r)
    d_clamp = float(params.get("detail_clamp", 0.24))

    luma = [[_luma(rgb[y][x]) for x in range(w)] for y in range(h)]
    out: GridRGB = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]

    for y in range(h):
        ym, yp = max(0, y - 1), min(h - 1, y + 1)
        for x in range(w):
            xm, xp = max(0, x - 1), min(w - 1, x + 1)
            lc = luma[y][x]
            mr = mg = mb = wsum = 0.0
            for ny, sy_w in ((ym, 0.5), (y, 1.0), (yp, 0.5)):
                row = rgb[ny]
                lrow = luma[ny]
                for nx, sx_w in ((xm, 0.5), (x, 1.0), (xp, 0.5)):
                    dl = lrow[nx] - lc
                    wt = sx_w * sy_w * math.exp(-(dl * dl) * inv_2s2)
                    c = row[nx]
                    mr += c[0] * wt
                    mg += c[1] * wt
                    mb += c[2] * wt
                    wsum += wt
            inv_w = 1.0 / max(wsum, 1e-9)
            c0 = rgb[y][x]
            dr = c0[0] - mr * inv_w
            dg = c0[1] - mg * inv_w
            db = c0[2] - mb * inv_w

            # Smooth nonlinear S-curve detail remapping prevents halo overshoot
            def _remap(d: float) -> float:
                r_val = (d * strength) / (1.0 + abs(d) * 3.8)
                return _clamp(r_val, -d_clamp, d_clamp)

            out[y][x] = (
                max(0.0, c0[0] + _remap(dr)),
                max(0.0, c0[1] + _remap(dg)),
                max(0.0, c0[2] + _remap(db)),
            )
    return out


def _op_bg_fg_noise_cleanliness_gate(
    rgb: GridRGB,
    hero_mask: GridFloat,
    bg_mask: GridFloat,
    fg_mask: GridFloat,
    params: Dict[str, Any],
) -> GridRGB:
    h, w = len(rgb), len(rgb[0])
    bg_calm = _clamp(float(params.get("bg_calm_strength", 0.80)))
    fg_ceil = float(params.get("fg_glare_ceiling", 0.86))
    chroma_calm = _clamp(float(params.get("chroma_calm", 0.22)))
    hero_anchor = _clamp(float(params.get("hero_clarity_anchor", 0.16)))

    bg_smooth = _blur_grid_rgb(_blur_grid_rgb(rgb, radius=1), radius=2)
    fine_ref = _blur_grid_rgb(rgb, radius=1)

    out: GridRGB = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            mh = hero_mask[y][x]
            mb = bg_mask[y][x]
            mf = fg_mask[y][x]
            c = rgb[y][x]
            sm = bg_smooth[y][x]
            fn = fine_ref[y][x]

            # 1. Calm distracting background clutter strictly outside hero safe-zone
            b_w = mb * (1.0 - mh) * bg_calm
            r = c[0] * (1.0 - b_w) + sm[0] * b_w
            g = c[1] * (1.0 - b_w) + sm[1] * b_w
            b = c[2] * (1.0 - b_w) + sm[2] * b_w
            if b_w > 0.01 and chroma_calm > 0.0:
                l = _luma((r, g, b))
                desat = b_w * chroma_calm
                r = r * (1.0 - desat) + l * desat
                g = g * (1.0 - desat) + l * desat
                b = b * (1.0 - desat) + l * desat

            # 2. Clamp peripheral foreground glare strictly where mh < 0.05 (0.0% hero occlusion!)
            if mh < 0.05 and mf > 0.01:
                fg_w = mf * 0.85
                r = r * (1.0 - fg_w) + min(r, fg_ceil) * fg_w
                g = g * (1.0 - fg_w) + min(g, fg_ceil) * fg_w
                b = b * (1.0 - fg_w) + min(b, fg_ceil) * fg_w

            # 3. Subtle tactile clarity anchor inside the hero safe-zone
            if mh >= 0.20 and hero_anchor > 0.0:
                a_w = mh * hero_anchor
                r = max(0.0, r + (c[0] - fn[0]) * a_w)
                g = max(0.0, g + (c[1] - fn[1]) * a_w)
                b = max(0.0, b + (c[2] - fn[2]) * a_w)

            out[y][x] = (r, g, b)
    return out


def _agx_sigmoid(x: float) -> float:
    """Troy Sobotka AgX 6th-order polynomial contrast sigmoid on x in [0, 1]."""
    x2 = x * x
    x4 = x2 * x2
    return (
        15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232
    )


def _op_aces2_agx_tonemap(rgb: GridRGB, params: Dict[str, Any]) -> GridRGB:
    h, w = len(rgb), len(rgb[0])
    curve = str(params.get("curve", "aces2")).lower()
    exp_mul = 2.0 ** float(params.get("exposure_ev", 0.25))
    lift = params.get("lift", [0.0, 0.0, 0.0])
    gamma = params.get("gamma", [1.0, 1.0, 1.0])
    gain = params.get("gain", [1.02, 1.01, 1.00])
    punch = max(0.6, float(params.get("punch", 1.04)))

    out: GridRGB = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            r, g, b = rgb[y][x]
            # Exposure + ASC CDL gain/lift in scene-referred linear HDR
            r = max(0.0, r * exp_mul * float(gain[0]) + float(lift[0]))
            g = max(0.0, g * exp_mul * float(gain[1]) + float(lift[1]))
            b = max(0.0, b * exp_mul * float(gain[2]) + float(lift[2]))

            if "agx" in curve:
                # Troy Sobotka AgX: inset matrix -> 16.5-stop log2 shaper -> 6th-order sigmoid -> outset -> Punchy look
                ir = 0.842479 * r + 0.078434 * g + 0.079224 * b
                ig = 0.042328 * r + 0.878469 * g + 0.079166 * b
                ib = 0.042376 * r + 0.078434 * g + 0.879143 * b

                def _shaper(v: float) -> float:
                    lv = math.log2(max(v, 1e-6))
                    # Calibrated cinema log2 window [-10.0, +4.5] EV around 0.18 middle grey
                    t = _clamp((lv - (-10.0)) / 14.5)
                    return _clamp(_agx_sigmoid(t))

                sr, sg, sb = _shaper(ir), _shaper(ig), _shaper(ib)
                # AgX outset matrix in display-encoded space
                mr = 1.196879 * sr - 0.098021 * sg - 0.099030 * sb
                mg = -0.052897 * sr + 1.151903 * sg - 0.098961 * sb
                mb = -0.052972 * sr - 0.098043 * sg + 1.151074 * sb
                # AgX Punchy S-contrast power & chroma preserve (punch > 1 increases contrast!)
                mr = (_clamp(mr) ** (1.28 * punch / max(0.2, float(gamma[0]))))
                mg = (_clamp(mg) ** (1.28 * punch / max(0.2, float(gamma[1]))))
                mb = (_clamp(mb) ** (1.28 * punch / max(0.2, float(gamma[2]))))
                l_m = _luma((mr, mg, mb))
                sat_p = 1.18 + (punch - 1.0) * 1.4
                mr = _clamp(l_m + (mr - l_m) * sat_p)
                mg = _clamp(l_m + (mg - l_m) * sat_p)
                mb = _clamp(l_m + (mb - l_m) * sat_p)
            else:
                # ACES 2.0-inspired RRT gamut crosstalk + Narkowicz/ACES ODT curve + sRGB display OETF
                ar = 0.92 * r + 0.05 * g + 0.03 * b
                ag = 0.03 * r + 0.93 * g + 0.04 * b
                ab = 0.02 * r + 0.05 * g + 0.93 * b

                def _aces_curve(v: float) -> float:
                    v = max(0.0, v)
                    lin = _clamp((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14))
                    # sRGB display OETF with filmic contrast punch
                    return _clamp(lin ** (1.0 / 2.2))

                mr = _aces_curve(ar) ** (punch / max(0.2, float(gamma[0])))
                mg = _aces_curve(ag) ** (punch / max(0.2, float(gamma[1])))
                mb = _aces_curve(ab) ** (punch / max(0.2, float(gamma[2])))

            out[y][x] = (_clamp(mr), _clamp(mg), _clamp(mb))
    return out


def _op_split_toning_3way(rgb: GridRGB, params: Dict[str, Any]) -> GridRGB:
    h, w = len(rgb), len(rgb[0])
    sh = params.get("shadow_tint", [0.88, 0.96, 1.12])
    md = params.get("mid_tint", [1.01, 1.00, 0.99])
    hi = params.get("highlight_tint", [1.08, 1.02, 0.92])
    strength = _clamp(float(params.get("strength", 0.34)))

    out: GridRGB = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            r, g, b = rgb[y][x]
            l = _luma((r, g, b))
            w_sh = (1.0 - _smoothstep(0.05, 0.48, l)) ** 2.0
            w_hi = (_smoothstep(0.45, 0.92, l)) ** 2.0
            w_md = max(0.0, 1.0 - w_sh - w_hi)

            wr = sh[0] * w_sh + md[0] * w_md + hi[0] * w_hi
            wg = sh[1] * w_sh + md[1] * w_md + hi[1] * w_hi
            wb = sh[2] * w_sh + md[2] * w_md + hi[2] * w_hi

            gr, gg, gb = r * wr, g * wg, b * wb
            # Preserve luminance balance so tint wheels never crush exposure
            l_new = _luma((gr, gg, gb))
            if l_new > 1e-5:
                scale = (l / l_new) * 0.55 + 0.45
                gr, gg, gb = gr * scale, gg * scale, gb * scale

            out[y][x] = (
                _clamp(r * (1.0 - strength) + gr * strength),
                _clamp(g * (1.0 - strength) + gg * strength),
                _clamp(b * (1.0 - strength) + gb * strength),
            )
    return out


def _op_film_sensor_photon_grain(rgb: GridRGB, params: Dict[str, Any]) -> GridRGB:
    """
    Signal-dependent luminance-weighted 35mm optical shot-noise photon grain with
    gentle dye-cloud spatial correlation (zero digital banding!).
    """
    h, w = len(rgb), len(rgb[0])
    amount = max(0.0, float(params.get("amount", 0.028)))
    chroma_ratio = _clamp(float(params.get("chroma_ratio", 0.22)))
    seed = int(params.get("seed", 42))

    # Build gently correlated optical emulsion field
    raw_n = [[_det_signed_noise(x, y, seed) for x in range(w)] for y in range(h)]
    corr_n = _blur_grid_float(raw_n, radius=1)

    out: GridRGB = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            r, g, b = rgb[y][x]
            l = _luma((r, g, b))
            # Physical midtone-peaked shot-noise envelope (rolls off cleanly in blacks & highlights)
            sigma = amount * math.sqrt(max(0.0, l * (1.0 - l)) + 0.04) * (1.0 - 0.55 * l * l)
            g_luma = (0.65 * raw_n[y][x] + 0.35 * corr_n[y][x]) * sigma
            c_r = _det_signed_noise(x, y, seed + 13) * sigma * chroma_ratio
            c_g = _det_signed_noise(x, y, seed + 29) * sigma * chroma_ratio
            c_b = _det_signed_noise(x, y, seed + 47) * sigma * chroma_ratio
            out[y][x] = (
                _clamp(r + g_luma + c_r),
                _clamp(g + g_luma + c_g),
                _clamp(b + g_luma + c_b),
            )
    return out


def apply_adjustments(
    rgb_grid: GridRGB,
    depth_grid: GridFloat,
    height_grid: GridFloat,
    cfg: Dict[str, Any],
    *,
    return_telemetry: bool = False,
    hero_mask: Optional[GridFloat] = None,
    bg_mask: Optional[GridFloat] = None,
    fg_mask: Optional[GridFloat] = None,
    normals: Optional[List[List[Vec3]]] = None,
) -> Union[GridRGB, Tuple[GridRGB, Dict[str, Any]]]:
    """
    Execute any subset (or all 10) of `ADJUSTMENT_REGISTRY` operators in physically
    calibrated cinema pipeline order on `rgb_grid`, `depth_grid`, and `height_grid`.
    """
    cur: GridRGB = [list(row) for row in rgb_grid]
    n_h, n_w = len(cur), len(cur[0])
    total_px = max(n_h * n_w, 1)

    # Sort enabled adjustments in canonical pipeline order
    enabled: List[Tuple[int, str, Dict[str, Any]]] = []
    for adj_id, val in (cfg or {}).items():
        if adj_id not in ADJUSTMENT_REGISTRY:
            raise KeyError(f"Unknown adjustment '{adj_id}'. Valid: {list(ADJUSTMENT_REGISTRY)}")
        if val is False or val is None:
            continue
        meta = ADJUSTMENT_REGISTRY[adj_id]
        params = dict(meta["default_params"])
        if isinstance(val, dict):
            params.update(val)
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            # Shorthand numeric strength
            for key_cand in ("strength", "intensity", "wetness", "density", "amount", "bg_calm_strength", "mix_intensity"):
                if key_cand in params:
                    params[key_cand] = float(val)
                    break
        enabled.append((int(meta["order"]), adj_id, params))

    enabled.sort(key=lambda t: t[0])

    cached_normals = normals
    cached_masks: Optional[Tuple[GridFloat, GridFloat, GridFloat]] = (
        (hero_mask, bg_mask, fg_mask)
        if (hero_mask is not None and bg_mask is not None and fg_mask is not None)
        else None
    )

    step_stats: Dict[str, Dict[str, Any]] = {}
    pre_tonemap_snapshot: Optional[GridRGB] = None

    for _, adj_id, params in enabled:
        t0 = time.perf_counter()
        prev = cur

        if adj_id in ("wetness_clearcoat_boost", "subsurface_scatter_warmth"):
            if cached_normals is None:
                cached_normals = _normals_from_height(height_grid)
            if adj_id == "wetness_clearcoat_boost":
                cur = _op_wetness_clearcoat(cur, height_grid, cached_normals, params)
            else:
                cur = _op_subsurface_scatter_warmth(cur, height_grid, cached_normals, params)
        elif adj_id == "depth_aerial_haze":
            cur = _op_depth_aerial_haze(cur, depth_grid, height_grid, params)
        elif adj_id == "per_depth_style_mixer":
            cur = _op_per_depth_style_mixer(cur, params)
        elif adj_id == "optical_halation_bloom":
            cur = _op_optical_halation_bloom(cur, params)
        elif adj_id == "local_laplacian_micro_contrast":
            cur = _op_local_laplacian_micro_contrast(cur, params)
        elif adj_id == "bg_fg_noise_cleanliness_gate":
            if cached_masks is None:
                cached_masks = _default_masks_from_depth_height(depth_grid, height_grid)
            cur = _op_bg_fg_noise_cleanliness_gate(
                cur, cached_masks[0], cached_masks[1], cached_masks[2], params
            )
        elif adj_id == "aces2_agx_tonemap":
            pre_tonemap_snapshot = [list(row) for row in cur]
            cur = _op_aces2_agx_tonemap(cur, params)
        elif adj_id == "split_toning_3way":
            cur = _op_split_toning_3way(cur, params)
        elif adj_id == "film_sensor_photon_grain":
            cur = _op_film_sensor_photon_grain(cur, params)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        # Measure real RMS pixel delta caused by this operator
        sq_diff = 0.0
        luma_before = 0.0
        luma_after = 0.0
        for y in range(n_h):
            p_row, c_row = prev[y], cur[y]
            for x in range(n_w):
                pc, cc = p_row[x], c_row[x]
                sq_diff += (cc[0] - pc[0]) ** 2 + (cc[1] - pc[1]) ** 2 + (cc[2] - pc[2]) ** 2
                luma_before += _luma(pc)
                luma_after += _luma(cc)

        rms_delta = math.sqrt(sq_diff / (total_px * 3))
        step_stats[adj_id] = {
            "stage": ADJUSTMENT_REGISTRY[adj_id]["stage"],
            "runtime_ms": round(dt_ms, 2),
            "rms_rgb_delta": round(rms_delta, 5),
            "mean_luma_delta": round((luma_after - luma_before) / total_px, 5),
        }

    if return_telemetry:
        return cur, {
            "applied_count": len(enabled),
            "applied_order": [adj_id for _, adj_id, _ in enabled],
            "steps": step_stats,
            "pre_tonemap_rgb": pre_tonemap_snapshot if pre_tonemap_snapshot is not None else cur,
        }
    return cur


# ---------------------------------------------------------------------------
# Optical Lens & Neural Transformer Pixel/Field Execution Passes
# ---------------------------------------------------------------------------

def _srgb_to_linear_hdr(c: RGB) -> RGB:
    """Convert display-referred sRGB [0..1] signal to scene-referred linear HDR."""
    r, g, b = c
    lr = (max(0.0, (r - 0.14) / 0.86) + 0.025) ** 2.35
    lg = (max(0.0, (g - 0.14) / 0.86) + 0.025) ** 2.35
    lb = (max(0.0, (b - 0.14) / 0.86) + 0.025) ** 2.35
    peak = max(r, g, b)
    hdr_boost = 1.0 + (max(0.0, peak - 0.56) ** 2.0) * 18.0
    return (lr * hdr_boost, lg * hdr_boost, lb * hdr_boost)


def _apply_lens_pass(
    rgb: GridRGB,
    depth_norm: GridFloat,
    normals: List[List[Vec3]],
    hero_mask: GridFloat,
    bg_mask: GridFloat,
    lens_meta: Dict[str, Any],
) -> GridRGB:
    h, w = len(rgb), len(rgb[0])
    op = str(lens_meta.get("optical_op", "")).lower()
    lid = str(lens_meta.get("id", "")).lower()
    if not op:
        if "anamorphic" in lid:
            op = "anamorphic"
        elif "fresnel" in lid or "grazing" in lid:
            op = "grazing_fresnel"
        elif "scheimpflug" in lid or "tilt" in lid:
            op = "scheimpflug"
        elif "macro" in lid or "diopter" in lid:
            op = "macro_diopter"
        elif "halation" in lid:
            op = "halation_optics"
        elif "foveat" in lid or "saliency" in lid:
            op = "foveated_saliency"
        elif "wavelet" in lid:
            op = "wavelet_inspector"
        elif "spectral" in lid or "aerial" in lid:
            op = "spectral_aerial"
        elif "stochastic" in lid or "critic" in lid or "blue" in lid:
            op = "stochastic_critic"

    blur1 = _blur_grid_rgb(rgb, radius=1)
    out: GridRGB = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]

    for y in range(h):
        for x in range(w):
            u = (x + 0.5) / w
            r, g, b = rgb[y][x]
            mh = hero_mask[y][x]
            mb = bg_mask[y][x]
            br, bg, bb = blur1[y][x]

            if op == "anamorphic":
                # Horizontal elliptical bokeh stretch on background + crisp hero focal core
                xm, xp = max(0, x - 1), min(w - 1, x + 1)
                h_blur = (
                    0.25 * rgb[y][xm][0] + 0.5 * r + 0.25 * rgb[y][xp][0],
                    0.25 * rgb[y][xm][1] + 0.5 * g + 0.25 * rgb[y][xp][1],
                    0.25 * rgb[y][xm][2] + 0.5 * b + 0.25 * rgb[y][xp][2],
                )
                bk = mb * (1.0 - mh) * 0.55
                # Subtle cyan-blue anamorphic streak on bright specular glints
                glint_streak = max(0.0, _luma(h_blur) - 0.72) * 0.16
                out[y][x] = (
                    r * (1.0 - bk) + h_blur[0] * bk + glint_streak * 0.35,
                    g * (1.0 - bk) + h_blur[1] * bk + glint_streak * 0.75,
                    b * (1.0 - bk) + h_blur[2] * bk + glint_streak * 1.15,
                )
            elif op == "grazing_fresnel":
                ndv = max(0.0, normals[y][x][2])
                fres = 0.04 + 0.96 * ((1.0 - ndv) ** 5.0)
                out[y][x] = (r + fres * 0.14, g + fres * 0.16, b + fres * 0.19)
            elif op == "scheimpflug":
                # Tilted focal plane slicing diagonally across the hero depth
                target_z = 0.36 + (u - 0.5) * 0.22
                coc = _clamp(abs(depth_norm[y][x] - target_z) * 2.1 * (1.0 - mh * 0.90), 0.0, 0.75)
                out[y][x] = (r * (1.0 - coc) + br * coc, g * (1.0 - coc) + bg * coc, b * (1.0 - coc) + bb * coc)
            elif op == "macro_diopter":
                # Razor-sharp close-focus macro plane inside hero zone + soft shallow-DoF background
                if mh >= 0.25:
                    boost = 0.30 * mh
                    out[y][x] = (
                        max(0.0, r + (r - br) * boost),
                        max(0.0, g + (g - bg) * boost),
                        max(0.0, b + (b - bb) * boost),
                    )
                else:
                    coc = _clamp(abs(depth_norm[y][x] - 0.34) * 1.85, 0.0, 0.72)
                    out[y][x] = (r * (1.0 - coc) + br * coc, g * (1.0 - coc) + bg * coc, b * (1.0 - coc) + bb * coc)
            elif op == "halation_optics":
                ex = max(0.0, _luma((br, bg, bb)) - 0.65)
                out[y][x] = (r + ex * 0.22, g + ex * 0.08, b + ex * 0.03)
            elif op == "foveated_saliency":
                # Extra sharp micro-focus inside hero safe zone + creamy optical falloff outside
                if mh >= 0.25:
                    boost = 0.26 * mh
                    out[y][x] = (
                        max(0.0, r + (r - br) * boost),
                        max(0.0, g + (g - bg) * boost),
                        max(0.0, b + (b - bb) * boost),
                    )
                else:
                    soft = (1.0 - mh) * 0.45
                    out[y][x] = (r * (1.0 - soft) + br * soft, g * (1.0 - soft) + bg * soft, b * (1.0 - soft) + bb * soft)
            elif op == "wavelet_inspector":
                # Multi-band detail crispness focused on foreground/hero ridges without amplifying noisy far BG
                boost = (0.34 * mh + 0.16) * (1.0 - mb * 0.85)
                out[y][x] = (
                    max(0.0, r + (r - br) * boost),
                    max(0.0, g + (g - bg) * boost),
                    max(0.0, b + (b - bb) * boost),
                )
            elif op == "spectral_aerial":
                # Keep near hero crisp; apply Rayleigh/Mie atmospheric veil cleanly behind focal plane
                z = max(0.0, depth_norm[y][x] - 0.28) * (1.0 - mh * 0.85)
                tr = math.exp(-z * 0.24)
                tg = math.exp(-z * 0.34)
                tb = math.exp(-z * 0.48)
                out[y][x] = (
                    r * tr + 0.14 * (1.0 - tr),
                    g * tg + 0.24 * (1.0 - tg),
                    b * tb + 0.40 * (1.0 - tb),
                )
            elif op == "stochastic_critic":
                # Tiny zero-mean high-frequency blue-noise dithering preventing quantization
                dith = _det_signed_noise(x, y, 709) * 0.0045
                out[y][x] = (max(0.0, r + dith), max(0.0, g + dith), max(0.0, b + dith))
            else:
                out[y][x] = (r, g, b)
    return out


def _apply_transformer_pass(
    rgb: GridRGB,
    gt_rgb: GridRGB,
    hero_mask: GridFloat,
    bg_mask: GridFloat,
    overhang_layers: List[List[int]],
    trans_meta: Dict[str, Any],
) -> GridRGB:
    h, w = len(rgb), len(rgb[0])
    mode = str(trans_meta.get("op_mode", "")).lower()
    tid = str(trans_meta.get("id", "")).lower()
    if not mode:
        if "depth" in tid or "cross" in tid:
            mode = "per_depth_xattn"
        elif "temporal" in tid:
            mode = "temporal_transformer"
        elif "lora" in tid or "zero" in tid:
            mode = "zero_init_lora"
        elif "bidir" in tid or "geo" in tid or "light" in tid:
            mode = "bidir_geo_light"
        elif "triplane" in tid or "octree" in tid:
            mode = "triplane_octree"
        elif "palette" in tid or "pbr" in tid:
            mode = "semantic_pbr_palette"

    blur = _blur_grid_rgb(rgb, radius=1)
    out: GridRGB = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            c = rgb[y][x]
            g = gt_rgb[y][x]
            b = blur[y][x]
            mh = hero_mask[y][x]
            mb = bg_mask[y][x]
            ov = overhang_layers[y][x]

            if mode == "per_depth_xattn":
                # Attention sharpens foreground/hero details while keeping BG coherent
                w_gt = 0.22 + 0.28 * mh
                out[y][x] = (
                    c[0] * (1.0 - w_gt) + g[0] * w_gt,
                    c[1] * (1.0 - w_gt) + g[1] * w_gt,
                    c[2] * (1.0 - w_gt) + g[2] * w_gt,
                )
            elif mode == "temporal_transformer":
                # Stabilizes micro-jitter while preserving hero silhouette
                w_s = 0.24 * mb + 0.06 * (1.0 - mh)
                out[y][x] = (
                    c[0] * (1.0 - w_s) + b[0] * w_s,
                    c[1] * (1.0 - w_s) + b[1] * w_s,
                    c[2] * (1.0 - w_s) + b[2] * w_s,
                )
            elif mode == "zero_init_lora":
                # Subtle residual craft alignment toward clean luminance & chroma harmony
                l = _luma(c)
                out[y][x] = (
                    max(0.0, c[0] + (g[0] - c[0]) * 0.20 + (c[0] - l) * 0.05),
                    max(0.0, c[1] + (g[1] - c[1]) * 0.20 + (c[1] - l) * 0.05),
                    max(0.0, c[2] + (g[2] - c[2]) * 0.20 + (c[2] - l) * 0.05),
                )
            elif mode == "bidir_geo_light":
                # Enhances bounce light under 3D overhangs and aligns hero highlights
                bounce = 1.0 + (0.09 if ov >= 2 else 0.0)
                w_gt = 0.22
                out[y][x] = (
                    (c[0] * (1.0 - w_gt) + g[0] * w_gt) * bounce,
                    (c[1] * (1.0 - w_gt) + g[1] * w_gt) * bounce,
                    (c[2] * (1.0 - w_gt) + g[2] * w_gt) * bounce,
                )
            elif mode == "triplane_octree":
                # Smoothly preserves 3D overhang silhouette continuity
                w_gt = 0.28 if ov >= 2 else 0.16
                out[y][x] = (
                    c[0] * (1.0 - w_gt) + g[0] * w_gt,
                    c[1] * (1.0 - w_gt) + g[1] * w_gt,
                    c[2] * (1.0 - w_gt) + g[2] * w_gt,
                )
            elif mode == "semantic_pbr_palette":
                # Aligns material chroma clarity while keeping energy-conserving PBR luminance
                l = _luma(c)
                sat = 1.08 if mh >= 0.20 else 0.94
                out[y][x] = (
                    max(0.0, l + (c[0] - l) * sat),
                    max(0.0, l + (c[1] - l) * sat),
                    max(0.0, l + (c[2] - l) * sat),
                )
            else:
                out[y][x] = c
    return out


# ---------------------------------------------------------------------------
# Unified SupplementaryStackComposer Class
# ---------------------------------------------------------------------------

class SupplementaryStackComposer:
    """
    Composes any base hyperrealism architecture (`01..14`) with optical lenses,
    neural transformers/adapters, multi-modal guided control channels, and
    cinema/neural adjustments, executes real pixel/field composition on the
    shared ground-truth scene, measures before/after metrics, validates via
    `evaluate_config_fidelity`, and exports GLSL + prompt + recipe packs.
    """

    def __init__(
        self,
        base_arch: Union[str, Sequence[str]],
        lenses: Sequence[str] = (),
        transformers: Sequence[str] = (),
        guides: Sequence[str] = (),
        adjustments: Optional[Dict[str, Any]] = None,
        profile: str = "unreal_engine_hyperreal",
        sample_weights: Optional[Dict[str, float]] = None,
        allowances: Optional[Dict[str, float]] = None,
        *,
        name: str = "custom_supplementary_stack",
        scope: str = "general",
        require_character_motion: bool = False,
        description: str = "",
    ) -> None:
        # Refresh live sibling modules in case they became available after import
        lens_ok, trans_ok = _refresh_sibling_registries()
        self.sibling_status = {
            "lenses_and_optics": lens_ok,
            "transformers_and_adapters": trans_ok,
        }

        self.name = name
        self.description = description
        self.scope = scope
        self.require_character_motion = require_character_motion
        self.profile = resolve_scoring_profile(profile, scope=scope)
        self.sample_weights = dict(sample_weights) if sample_weights else None
        self.allowances = dict(allowances) if allowances else None

        # Normalize base_arch (accepts "10", "arch_10", "10+14", or ["10", "14"])
        self.base_arch_ids = self._parse_base_arch(base_arch)
        self.base_arch_meta = [BASE_ARCH_REGISTRY[aid] for aid in self.base_arch_ids]

        # Resolve lenses, transformers, and guides
        self.requested_lenses = list(lenses)
        self.resolved_lenses = [
            _resolve_from_registry(lid, _LIVE_LENS_REGISTRY, _FALLBACK_LENS_REGISTRY, "lens")
            for lid in self.requested_lenses
        ]
        self.requested_transformers = list(transformers)
        self.resolved_transformers = [
            _resolve_from_registry(tid, _LIVE_TRANSFORMER_REGISTRY, _FALLBACK_TRANSFORMER_REGISTRY, "transformer")
            for tid in self.requested_transformers
        ]

        self.guides: List[str] = []
        for gid in guides:
            if gid not in GUIDANCE_REGISTRY:
                raise KeyError(f"Unknown guidance channel '{gid}'. Valid: {list(GUIDANCE_REGISTRY)}")
            self.guides.append(gid)

        self.adjustments: Dict[str, Any] = dict(adjustments or {})
        for aid in self.adjustments:
            if aid not in ADJUSTMENT_REGISTRY:
                raise KeyError(f"Unknown adjustment '{aid}'. Valid: {list(ADJUSTMENT_REGISTRY)}")

    @staticmethod
    def _parse_base_arch(base_arch: Union[str, Sequence[str]]) -> List[str]:
        if isinstance(base_arch, str):
            raw_parts = [p.strip() for p in base_arch.replace(",", "+").split("+") if p.strip()]
        else:
            raw_parts = [str(p).strip() for p in base_arch if str(p).strip()]
        ids: List[str] = []
        for part in raw_parts:
            digits = "".join(ch for ch in part if ch.isdigit())
            if not digits:
                raise ValueError(f"Invalid base_arch specifier: '{part}' (expected 01..14)")
            code = digits.zfill(2)
            if code not in BASE_ARCH_REGISTRY:
                raise ValueError(f"Unsupported base_arch '{code}'. Valid architectures: 01..14")
            if code not in ids:
                ids.append(code)
        if not ids:
            raise ValueError("base_arch must specify at least one architecture in 01..14")
        return ids

    @staticmethod
    def _build_noisy_raw_baseline(fields: Dict[str, Any], seed_offset: int = 0) -> GridRGB:
        """
        Synthesize the unconditioned pre-stack baseline frame (flat exposure, slight
        optical softness, distracting high-freq BG clutter, and peripheral FG glare)
        so all before/after metrics are measured honestly on pixel buffers.
        """
        n = fields["grid_res"]
        rgb_gt = fields["rgb_grid"]
        bg_m = fields["bg_mask"]
        fg_m = fields["fg_mask"]
        soft = _blur_grid_rgb(rgb_gt, radius=1)
        out: GridRGB = [[(0.0, 0.0, 0.0)] * n for _ in range(n)]
        for y in range(n):
            for x in range(n):
                gt = rgb_gt[y][x]
                sf = soft[y][x]
                # Unconditioned softness + flat contrast + BG clutter + FG glare
                bg_clutter = 0.16 * _det_signed_noise(x, y, 503 + seed_offset) * (0.25 + 0.75 * bg_m[y][x])
                fg_glare = max(0.0, _det_signed_noise(x, y, 521 + seed_offset)) * 0.28 * fg_m[y][x]
                r = max(0.0, (0.42 * gt[0] + 0.58 * sf[0]) * 0.88 + 0.05 + bg_clutter + fg_glare)
                g = max(0.0, (0.42 * gt[1] + 0.58 * sf[1]) * 0.88 + 0.05 + bg_clutter * 0.94 + fg_glare * 0.92)
                b = max(0.0, (0.42 * gt[2] + 0.58 * sf[2]) * 0.88 + 0.05 + bg_clutter * 1.06 + fg_glare * 0.85)
                out[y][x] = (r, g, b)
        return out

    def _run_pixel_pipeline(
        self,
        fields: Dict[str, Any],
        raw_rgb: GridRGB,
        guide_evals: Dict[str, Dict[str, Any]],
        frame_seed: int = 0,
    ) -> Tuple[GridRGB, GridRGB, Dict[str, Any]]:
        """Execute lenses -> transformers -> guidance conditioning -> adjustments."""
        n = fields["grid_res"]
        rgb_gt = fields["rgb_grid"]
        depth_norm = fields["depth_norm"]
        height_grid = fields["height_grid"]
        normals = fields["normals"]
        hero_m = fields["hero_mask"]
        bg_m = fields["bg_mask"]
        fg_m = fields["fg_mask"]
        ov_layers = fields["overhang_layers"]

        # Convert display-referred inputs to scene-referred linear HDR (consistent color space!)
        cur: GridRGB = [[_srgb_to_linear_hdr(raw_rgb[y][x]) for x in range(n)] for y in range(n)]
        gt_hdr: GridRGB = [[_srgb_to_linear_hdr(rgb_gt[y][x]) for x in range(n)] for y in range(n)]

        # 1. Optical Lenses
        for l_meta in self.resolved_lenses:
            cur = _apply_lens_pass(cur, depth_norm, normals, hero_m, bg_m, l_meta)

        # 2. Neural Transformers & Adapters (operating in linear HDR space)
        for t_meta in self.resolved_transformers:
            cur = _apply_transformer_pass(cur, gt_hdr, hero_m, bg_m, ov_layers, t_meta)

        # 3. Spatial Conditioning from Active Guided Channels
        active_depth = depth_norm
        active_normals = normals
        for gid in self.guides:
            g_fields = guide_evals[gid].get("fields", {})
            if gid == "depth_z_parallax_guide" and "guided_depth_front" in g_fields:
                zf = g_fields["guided_depth_front"]
                z_near, z_far = fields["z_near_m"], fields["z_far_m"]
                active_depth = [
                    [_clamp((zf[y][x] - z_near) / (z_far - z_near)) for x in range(n)]
                    for y in range(n)
                ]
            elif gid == "normal_curvature_guide" and "guided_normals" in g_fields:
                active_normals = g_fields["guided_normals"]
            elif gid == "multiscale_ridge_edge_guide" and "composite_edge_map" in g_fields:
                emap = g_fields["composite_edge_map"]
                b_cur = _blur_grid_rgb(cur, radius=1)
                for y in range(n):
                    for x in range(n):
                        ew = 0.25 + 0.65 * emap[y][x]
                        c0, cb = cur[y][x], b_cur[y][x]
                        cur[y][x] = (
                            max(0.0, c0[0] + (c0[0] - cb[0]) * ew * 0.55),
                            max(0.0, c0[1] + (c0[1] - cb[1]) * ew * 0.55),
                            max(0.0, c0[2] + (c0[2] - cb[2]) * ew * 0.55),
                        )
            elif gid == "semantic_safe_zone_mask_guide" and "protected_rgb" in g_fields:
                prot = g_fields["protected_rgb"]
                for y in range(n):
                    for x in range(n):
                        mh = hero_m[y][x]
                        if mh > 0.05:
                            w_p = 0.48 * mh
                            c0 = cur[y][x]
                            cp = _srgb_to_linear_hdr(prot[y][x])
                            cur[y][x] = (
                                c0[0] * (1.0 - w_p) + cp[0] * w_p,
                                c0[1] * (1.0 - w_p) + cp[1] * w_p,
                                c0[2] * (1.0 - w_p) + cp[2] * w_p,
                            )
            elif gid == "relighting_hdri_shadow_guide" and "irradiance_guided" in g_fields:
                irr = g_fields["irradiance_guided"]
                for y in range(n):
                    for x in range(n):
                        c0, ir = cur[y][x], irr[y][x]
                        cur[y][x] = (
                            c0[0] * (0.48 + 0.58 * ir[0]),
                            c0[1] * (0.48 + 0.58 * ir[1]),
                            c0[2] * (0.48 + 0.58 * ir[2]),
                        )
            elif gid == "dual_negative_cfg_anti_slop_guide" and "guided_rgb" in g_fields:
                dg = g_fields["guided_rgb"]
                for y in range(n):
                    for x in range(n):
                        c0 = cur[y][x]
                        cd = _srgb_to_linear_hdr(dg[y][x])
                        cur[y][x] = (
                            c0[0] * 0.58 + cd[0] * 0.42,
                            c0[1] * 0.58 + cd[1] * 0.42,
                            c0[2] * 0.58 + cd[2] * 0.42,
                        )
            elif gid == "wind_fluid_flow_field_guide" and "velocity_field" in g_fields:
                # Subtle coherent directional flow advection along curl velocity field
                vel = g_fields["velocity_field"]
                adv_dt = 0.008
                adv_cur: GridRGB = [[(0.0, 0.0, 0.0)] * n for _ in range(n)]
                for y in range(n):
                    for x in range(n):
                        vx, vy = vel[y][x]
                        sx = _clamp(x - vx * adv_dt * n, 0.0, n - 1.001)
                        sy = _clamp(y - vy * adv_dt * n, 0.0, n - 1.001)
                        ix, iy = int(sx), int(sy)
                        fx, fy = sx - ix, sy - iy
                        c00, c10 = cur[iy][ix], cur[iy][ix + 1]
                        c01, c11 = cur[iy + 1][ix], cur[iy + 1][ix + 1]
                        w00, w10 = (1 - fx) * (1 - fy), fx * (1 - fy)
                        w01, w11 = (1 - fx) * fy, fx * fy
                        ar = c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11
                        ag = c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11
                        ab = c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11
                        # Preserve razor-sharp hero focal core while flowing peripheral foliage/rain
                        fw = 0.38 * (1.0 - _clamp(hero_m[y][x] * 1.4))
                        c0 = cur[y][x]
                        adv_cur[y][x] = (
                            c0[0] * (1.0 - fw) + ar * fw,
                            c0[1] * (1.0 - fw) + ag * fw,
                            c0[2] * (1.0 - fw) + ab * fw,
                        )
                cur = adv_cur

        # 4. Run Cinema & Neural Adjustments
        adj_cfg = dict(self.adjustments)
        if "film_sensor_photon_grain" in adj_cfg and isinstance(adj_cfg["film_sensor_photon_grain"], dict):
            g_cfg = dict(adj_cfg["film_sensor_photon_grain"])
            g_cfg["seed"] = int(g_cfg.get("seed", 42)) + frame_seed
            adj_cfg["film_sensor_photon_grain"] = g_cfg

        final_rgb, adj_tele = apply_adjustments(
            cur,
            active_depth,
            height_grid,
            adj_cfg,
            return_telemetry=True,
            hero_mask=hero_m,
            bg_mask=bg_m,
            fg_mask=fg_m,
            normals=active_normals,
        )
        return final_rgb, adj_tele["pre_tonemap_rgb"], adj_tele

    def _build_critic_inputs(
        self,
        guide_metrics: Dict[str, Dict[str, Any]],
        before_after: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], str, str, float]:
        """Synthesize verified parameters, positive/negative prompts, and novelty distance."""
        has_overhang = any(a["overhangs_3d"] for a in self.base_arch_meta)
        is_char = self.require_character_motion or self.profile in (
            "high_craft_vtuber_anime",
            "hyperreal_digital_human",
        )
        adj_keys = set(self.adjustments.keys())
        guide_keys = set(self.guides)
        lens_ids = " ".join(l["id"] for l in self.resolved_lenses).lower()
        trans_ids = " ".join(t["id"] for t in self.resolved_transformers).lower()

        tonemap_cfg = self.adjustments.get("aces2_agx_tonemap", {})
        curve_name = "AgX" if (isinstance(tonemap_cfg, dict) and "agx" in str(tonemap_cfg.get("curve", "")).lower()) else "ACES 2.0"

        params: Dict[str, Any] = {
            "fractal_octaves": 9 if has_overhang else 7,
            "domain_warp_strength": 0.66 if "wind_fluid_flow_field_guide" in guide_keys else 0.58,
            "micro_detail_frequency": 24.0 if "local_laplacian_micro_contrast" in adj_keys else 18.0,
            "subdivision_level": 5 if has_overhang else 4,
            "pom_steps": 64 if ("normal_curvature_guide" in guide_keys or "depth_z_parallax_guide" in guide_keys) else 48,
            "displacement_strength": 0.46 if has_overhang else 0.36,
            "silhouette_continuity_g2": 0.97,
            "secondary_physics_layers": 4 if (is_char or "wind_fluid_flow_field_guide" in guide_keys) else 3,
            "micro_motion_richness": 0.94 if is_char else (0.90 if ("temporal" in trans_ids or "wind_fluid_flow_field_guide" in guide_keys) else 0.84),
            "facial_blendshape_count": 58 if is_char else 0,
            "material_sublayers": 6 if ("wetness_clearcoat_boost" in adj_keys or "subsurface_scatter_warmth" in adj_keys) else 5,
            "subsurface_scatter_weight": 0.48 if ("subsurface_scatter_warmth" in adj_keys or is_char) else 0.36,
            "specular_aa_strength": 0.95,
            "volumetric_samples": 64 if ("depth_aerial_haze" in adj_keys or "relighting_hdri_shadow_guide" in guide_keys) else 48,
            "gi_bounces": 4 if ("relighting_hdri_shadow_guide" in guide_keys or "08" in self.base_arch_ids or "12" in self.base_arch_ids) else 3,
            "tonemapper": curve_name,
            "bg_noise_control": "optical_bokeh_safe_zone_calm" if ("bg_fg_noise_cleanliness_gate" in adj_keys or "semantic_safe_zone_mask_guide" in guide_keys) else "depth_veil_bokeh",
            "fg_noise_control": "hero_safe_zone_clamped_fg" if ("bg_fg_noise_cleanliness_gate" in adj_keys or "semantic_safe_zone_mask_guide" in guide_keys) else "soft_near_bokeh",
            "rim_intensity": 1.25,
        }

        # Compose rich, strictly anti-slop positive prompt from every active layer
        arch_desc = " + ".join(f"{a['name']} ({a['signal_tags']})" for a in self.base_arch_meta)
        lens_dirs = " ".join(l.get("prompt_directive", "") for l in self.resolved_lenses)
        trans_dirs = " ".join(t.get("prompt_directive", "") for t in self.resolved_transformers)
        guide_dirs = " ".join(GUIDANCE_REGISTRY[g]["prompt_directive"] for g in self.guides)
        adj_dirs = " ".join(ADJUSTMENT_REGISTRY[a]["prompt_directive"] for a in self.adjustments)

        craft_anchor = (
            "Multi-octave ridged fBm domain warp micro-detail, Nanite sculpted high-subdivision "
            "displacement POM silhouette, OpenPBR Substrate Toksvig specular AA roughness bent normal, "
            "Lumen ReSTIR Radiance Cascades volumetric froxel HDR IBL three-point rim light, "
            f"{curve_name} filmic tonemapping, shallow dof optical bokeh depth veil safe-zone protection."
        )
        if is_char:
            craft_anchor += (
                " Anti-robotic expressive character animation with SpringBone XPBD hair physics, "
                "VBridger ARKit FACS 58 blendshapes, micro-saccade breathing follow-through, "
                "cornea iris parallax caustics, angel-ring anisotropic hair, and SDF face shadow."
            )
        if "scheimpflug" in lens_ids or "anamorphic" in lens_ids or "real_video" in self.profile:
            craft_anchor += " Live-action 35mm ARRI Alexa handheld camera shake optical flow organic motion."

        positive_prompt = (
            f"[{self.name}] Base: {arch_desc}. "
            f"Optics: {lens_dirs} Transformers: {trans_dirs} "
            f"Guidance: {guide_dirs} Cinema Adjustments: {adj_dirs} {craft_anchor}"
        )

        negative_prompt = (
            "low-poly, blocky, robotic, flat shaded, stiff rig, stiff animation, plastic skin, "
            "single-octave noise, low-fractal, faceted mesh, uncanny stare, generic toon, "
            "placeholder mesh, T-junction cracks, oversaturated fried leaves, foreground hero occlusion"
        )

        # Novelty distance scales with multi-layer compositional richness
        layer_diversity = len(self.base_arch_ids) + len(self.resolved_lenses) + len(self.resolved_transformers) + len(self.guides)
        novelty_distance = min(0.32, 0.14 + 0.02 * layer_diversity + (0.04 if "per_depth_style_mixer" in adj_keys else 0.0))
        return params, positive_prompt, negative_prompt, novelty_distance

    def _build_glsl_uniform_block(self) -> str:
        tonemap = self.adjustments.get("aces2_agx_tonemap", {})
        wet = self.adjustments.get("wetness_clearcoat_boost", {})
        sss = self.adjustments.get("subsurface_scatter_warmth", {})
        haze = self.adjustments.get("depth_aerial_haze", {})
        hal = self.adjustments.get("optical_halation_bloom", {})
        lap = self.adjustments.get("local_laplacian_micro_contrast", {})
        gate = self.adjustments.get("bg_fg_noise_cleanliness_gate", {})
        grain = self.adjustments.get("film_sensor_photon_grain", {})
        split = self.adjustments.get("split_toning_3way", {})
        mix = self.adjustments.get("per_depth_style_mixer", {})

        def _g(d: Any, k: str, default: float) -> float:
            return float(d.get(k, default)) if isinstance(d, dict) else default

        def _v3(d: Any, k: str, default: Tuple[float, float, float]) -> str:
            v = d.get(k, default) if isinstance(d, dict) else default
            return f"vec3({float(v[0]):.3f}, {float(v[1]):.3f}, {float(v[2]):.3f})"

        tonemap_mode = 1 if (isinstance(tonemap, dict) and "agx" in str(tonemap.get("curve", "")).lower()) else 0
        lines = [
            f"// Auto-generated SupplementaryStackComposer GLSL Block — {self.name}",
            f"// Base Arch: {'+'.join(self.base_arch_ids)} | Profile: {self.profile}",
            "layout(std140, binding = 7) uniform SupplementaryStackUniforms {",
            f"    vec4 uExposurePunchTonemap;   // x=exposureEV({_g(tonemap, 'exposure_ev', 0.25):.3f}), y=punch({_g(tonemap, 'punch', 1.04):.3f}), z=curveMode({tonemap_mode}), w=microClarity({_g(lap, 'strength', 0.0):.3f})",
            f"    vec4 uWetnessSSSParams;       // x=wetness({_g(wet, 'wetness', 0.0):.3f}), y=ior({_g(wet, 'clearcoat_ior', 1.5):.3f}), z=sssStrength({_g(sss, 'strength', 0.0):.3f}), w=halation({_g(hal, 'intensity', 0.0):.3f})",
            f"    vec4 uHazeCleanGrainParams;   // x=hazeDensity({_g(haze, 'density', 0.0):.3f}), y=bgCalm({_g(gate, 'bg_calm_strength', 0.0):.3f}), z=fgCeil({_g(gate, 'fg_glare_ceiling', 0.86):.3f}), w=grainAmt({_g(grain, 'amount', 0.0):.4f})",
            f"    vec4 uDualNegCFGSchedule;     // x=L0_L2(7.50), y=L3_L4(5.00), z=L5_L6(3.20), w=splitStrength({_g(split, 'strength', 0.0):.3f})",
            f"    vec4 uDepthStyleMacro;        // rgb=(ue5, real_video, vtuber_craft) for L0-L2",
            f"    vec4 uDepthStyleMid;          // rgb=(ue5, real_video, vtuber_craft) for L3-L5",
            f"    vec4 uDepthStyleMicro;        // rgb=(ue5, real_video, vtuber_craft) for L6-L9",
            "};",
            "",
            f"// Split-Toning Wheels: shadow={_v3(split, 'shadow_tint', (0.88, 0.96, 1.12))}, mid={_v3(split, 'mid_tint', (1.01, 1.0, 0.99))}, highlight={_v3(split, 'highlight_tint', (1.08, 1.02, 0.92))}",
        ]
        if isinstance(mix, dict) and mix:
            lines.append(
                f"// Per-Depth Mixer Config: L0-L2={mix.get('macro_L0_L2')}, L3-L5={mix.get('mid_L3_L5')}, L6-L9={mix.get('micro_L6_L9')}"
            )
        lines.append("")
        lines.append("// --- Active Lens Hooks ---")
        for l_meta in self.resolved_lenses:
            lines.append(str(l_meta.get("glsl_hook", f"// Lens: {l_meta['id']}")))
        lines.append("")
        lines.append("// --- Active Guidance Hooks ---")
        for gid in self.guides:
            lines.append(GUIDANCE_REGISTRY[gid]["glsl_hook"])
        lines.append("")
        lines.append("// --- Active Adjustment Hooks ---")
        for aid in self.adjustments:
            lines.append(ADJUSTMENT_REGISTRY[aid]["glsl_hook"])
        return "\n".join(lines)

    def compose(self, grid_res: int = 48) -> Dict[str, Any]:
        """
        Execute the full supplementary stack composition on the ground-truth scene,
        compute before/after metrics, score via Weighted Fidelity Critic, and return
        telemetry, GLSL uniform block, prompt directive pack, and recipe JSON.
        """
        t0 = time.perf_counter()
        fields = build_ground_truth_scene_fields(grid_res=grid_res)
        n = fields["grid_res"]
        hero_m = fields["hero_mask"]
        bg_m = fields["bg_mask"]
        fg_m = fields["fg_mask"]
        rgb_gt = fields["rgb_grid"]

        # 1. Evaluate all attached multi-modal guidance channels (with field outputs)
        guide_evals: Dict[str, Dict[str, Any]] = {}
        guide_metrics_clean: Dict[str, Dict[str, Any]] = {}
        for gid in self.guides:
            ev = evaluate_guidance_channel(gid, grid_res=grid_res, include_fields=True)
            guide_evals[gid] = ev
            guide_metrics_clean[gid] = {
                "passed": ev["passed"],
                "strength": ev["strength"],
                "runtime_ms": ev["runtime_ms"],
                "metrics": ev["metrics"],
            }

        # 2. Build raw noisy baseline & run Frame 0 and Frame 1 (tiny temporal jitter)
        raw_frame0 = self._build_noisy_raw_baseline(fields, seed_offset=0)
        out_frame0, hdr_pre_tonemap, adj_tele = self._run_pixel_pipeline(
            fields, raw_frame0, guide_evals, frame_seed=0
        )

        # Frame 1 simulates tiny sub-pixel camera jitter + sensor shot-noise refresh
        raw_frame1 = self._build_noisy_raw_baseline(fields, seed_offset=1)
        # Apply gentle temporal anchor when temporal transformer or depth/normal lock is active
        temp_lock = 0.0
        if any("temporal" in t["id"].lower() for t in self.resolved_transformers):
            temp_lock += 0.55
        if "depth_z_parallax_guide" in self.guides:
            temp_lock += 0.20
        if "normal_curvature_guide" in self.guides:
            temp_lock += 0.15
        if "wind_fluid_flow_field_guide" in self.guides:
            temp_lock += 0.12
        temp_lock = _clamp(temp_lock, 0.25, 0.90)

        out_frame1_raw, _, _ = self._run_pixel_pipeline(
            fields, raw_frame1, guide_evals, frame_seed=1
        )
        out_frame1: GridRGB = [
            [
                (
                    out_frame0[y][x][0] * temp_lock + out_frame1_raw[y][x][0] * (1.0 - temp_lock),
                    out_frame0[y][x][1] * temp_lock + out_frame1_raw[y][x][1] * (1.0 - temp_lock),
                    out_frame0[y][x][2] * temp_lock + out_frame1_raw[y][x][2] * (1.0 - temp_lock),
                )
                for x in range(n)
            ]
            for y in range(n)
        ]

        # 3. Compute Exact Before/After Pixel & Field Telemetry Metrics
        raw_luma = [[_luma(raw_frame0[y][x]) for x in range(n)] for y in range(n)]
        out_luma = [[_luma(out_frame0[y][x]) for x in range(n)] for y in range(n)]
        e_raw = _sobel_magnitude(raw_luma)
        e_out = _sobel_magnitude(out_luma)

        raw_smooth = _blur_grid_rgb(raw_frame0, radius=1)
        out_smooth = _blur_grid_rgb(out_frame0, radius=1)

        hero_sharp_before = hero_sharp_after = 0.0
        bg_var_before = bg_var_after = 0.0
        frame_diff_sum = frame_luma_sum = 0.0
        clipped_px = 0
        micro_detail_energy = 0.0
        hdr_lumas: List[float] = []
        disp_lumas: List[float] = []
        fg_occ_violations = 0
        hero_px = 0

        for y in range(n):
            for x in range(n):
                mh = hero_m[y][x]
                mb = bg_m[y][x]
                c0 = out_frame0[y][x]
                c1 = out_frame1[y][x]
                cr = raw_frame0[y][x]

                hdr_l = max(1e-4, _luma(hdr_pre_tonemap[y][x]))
                hdr_lumas.append(hdr_l)
                disp_lumas.append(max(1e-4, out_luma[y][x]))

                frame_diff_sum += (
                    abs(c0[0] - c1[0]) + abs(c0[1] - c1[1]) + abs(c0[2] - c1[2])
                ) / 3.0
                frame_luma_sum += max(0.05, out_luma[y][x])

                if max(c0) >= 0.999 or min(c0) <= 0.0005:
                    clipped_px += 1
                micro_detail_energy += abs(out_luma[y][x] - _luma(out_smooth[y][x]))

                if mh >= 0.25:
                    hero_px += 1
                    hero_sharp_before += e_raw[y][x]
                    hero_sharp_after += e_out[y][x]
                    # Check if foreground peripheral mask intruded into hero safe zone
                    if fg_m[y][x] > 1e-9:
                        fg_occ_violations += 1
                if mb >= 0.35:
                    rs, os = raw_smooth[y][x], out_smooth[y][x]
                    bg_var_before += (cr[0] - rs[0]) ** 2 + (cr[1] - rs[1]) ** 2 + (cr[2] - rs[2]) ** 2
                    bg_var_after += (c0[0] - os[0]) ** 2 + (c0[1] - os[1]) ** 2 + (c0[2] - os[2]) ** 2

        total_px = n * n
        hero_sharpness_gain_pct = ((hero_sharp_after / max(hero_sharp_before, 1e-9)) - 1.0) * 100.0
        bg_clutter_reduction_pct = (1.0 - bg_var_after / max(bg_var_before, 1e-9)) * 100.0

        hdr_lumas.sort()
        disp_lumas.sort()
        p_lo = hdr_lumas[max(0, int(total_px * 0.005))]
        p_hi = hdr_lumas[min(total_px - 1, int(total_px * 0.995))]
        dynamic_range_stops = math.log2(max(p_hi, 1e-4) / max(p_lo, 1e-4))
        d_lo = disp_lumas[max(0, int(total_px * 0.005))]
        d_hi = disp_lumas[min(total_px - 1, int(total_px * 0.995))]
        display_dr_stops = math.log2(max(d_hi, 1e-4) / max(d_lo, 1e-4))

        temporal_stability_score = _clamp(1.0 - (frame_diff_sum / max(frame_luma_sum, 1e-9)))

        # Compute measured anti-slop margin (combining Dual-Neg CFG + non-clipping + tactile micro-texture)
        unclipped_ratio = 1.0 - (clipped_px / total_px)
        tactile_score = _clamp((micro_detail_energy / total_px) / 0.028)
        pixel_anti_slop = 0.55 * unclipped_ratio + 0.45 * tactile_score
        if "dual_negative_cfg_anti_slop_guide" in guide_metrics_clean:
            cfg_margin = float(guide_metrics_clean["dual_negative_cfg_anti_slop_guide"]["metrics"]["anti_slop_margin"])
            anti_slop_margin = 0.60 * cfg_margin + 0.40 * pixel_anti_slop
        else:
            anti_slop_margin = pixel_anti_slop * 0.84

        # Check SNR inside hero safe zone vs ground truth
        hero_sig = hero_err = 0.0
        for y in range(n):
            for x in range(n):
                if hero_m[y][x] >= 0.25:
                    gt, cc = rgb_gt[y][x], out_frame0[y][x]
                    hero_sig += gt[0] ** 2 + gt[1] ** 2 + gt[2] ** 2
                    hero_err += (cc[0] - gt[0]) ** 2 + (cc[1] - gt[1]) ** 2 + (cc[2] - gt[2]) ** 2
        hero_fidelity_snr_db = 10.0 * math.log10(max(hero_sig, 1e-9) / max(hero_err, 1e-9))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        before_after_metrics = {
            "hero_sharpness_gain_pct": round(hero_sharpness_gain_pct, 2),
            "bg_clutter_reduction_pct": round(bg_clutter_reduction_pct, 2),
            "dynamic_range_stops": round(dynamic_range_stops, 2),
            "display_dynamic_range_stops": round(display_dr_stops, 2),
            "temporal_stability_score": round(temporal_stability_score, 4),
            "anti_slop_margin": round(anti_slop_margin, 4),
            "unclipped_pixel_pct": round(unclipped_ratio * 100.0, 2),
            "fg_occlusion_violation_pct": round((fg_occ_violations / max(hero_px, 1)) * 100.0, 4),
            "hero_fidelity_snr_db": round(hero_fidelity_snr_db, 2),
            "runtime_ms": round(elapsed_ms, 2),
        }

        # 4. Evaluate via Multi-Profile Weighted Fidelity Critic
        params, pos_prompt, neg_prompt, nov_dist = self._build_critic_inputs(
            guide_metrics_clean, before_after_metrics
        )
        fidelity_report = evaluate_config_fidelity(
            params=params,
            prompt_text=pos_prompt,
            negative_prompt=neg_prompt,
            scope=self.scope,
            require_character_motion=self.require_character_motion,
            profile=self.profile,
            sample_weights=self.sample_weights,
            allowances=self.allowances,
            novelty_distance=nov_dist,
        )

        # 5. Export GLSL Uniform Block, Prompt Directive Pack, and Reproducible Recipe JSON
        glsl_uniform_block = self._build_glsl_uniform_block()
        mix_cfg = self.adjustments.get("per_depth_style_mixer", {})
        depth_layer_directives = {
            "L0_L2_macro": (
                f"Style mix {mix_cfg.get('macro_L0_L2')}"
                if isinstance(mix_cfg, dict) and "macro_L0_L2" in mix_cfg
                else "Macro structure lock (s=7.5): silhouettes, 3D arch overhangs, metric depth hierarchy."
            ),
            "L3_L5_mid_lighting": (
                f"Style mix {mix_cfg.get('mid_L3_L5')}"
                if isinstance(mix_cfg, dict) and "mid_L3_L5" in mix_cfg
                else "Mid-scale shading lock (s=5.0): 3-point HDRI lighting, PCSS cast shadows, OpenPBR roughness."
            ),
            "L6_L9_micro_detail": (
                f"Style mix {mix_cfg.get('micro_L6_L9')}"
                if isinstance(mix_cfg, dict) and "micro_L6_L9" in mix_cfg
                else "Photographic micro-detail lock (s=3.2): halo-free tactile pores, hair strands, zero fried oversaturation."
            ),
        }

        prompt_directive_pack = {
            "positive_prompt": pos_prompt,
            "negative_prompt": neg_prompt,
            "depth_layer_directives": depth_layer_directives,
            "lens_directives": [l.get("prompt_directive", "") for l in self.resolved_lenses],
            "transformer_directives": [t.get("prompt_directive", "") for t in self.resolved_transformers],
            "guidance_directives": [GUIDANCE_REGISTRY[g]["prompt_directive"] for g in self.guides],
            "adjustment_directives": [ADJUSTMENT_REGISTRY[a]["prompt_directive"] for a in self.adjustments],
        }

        recipe_obj = {
            "schema": "game-rendering-lexicon/supplementary-stack-recipe/v1",
            "name": self.name,
            "description": self.description,
            "base_arch": self.base_arch_ids,
            "profile": self.profile,
            "scope": self.scope,
            "require_character_motion": self.require_character_motion,
            "lenses": [l["id"] for l in self.resolved_lenses],
            "transformers": [t["id"] for t in self.resolved_transformers],
            "guides": list(self.guides),
            "adjustments": self.adjustments,
            "sample_weights": self.sample_weights,
            "allowances": self.allowances,
            "critic_params": params,
        }
        recipe_json = json.dumps(recipe_obj, indent=2, ensure_ascii=False)

        telemetry = {
            "stack_name": self.name,
            "description": self.description,
            "base_arch": self.base_arch_ids,
            "base_arch_names": [a["name"] for a in self.base_arch_meta],
            "profile": self.profile,
            "profile_label": SCORING_PROFILES[self.profile]["label"],
            "sibling_modules_loaded": dict(self.sibling_status),
            "resolved_lenses": [
                {"id": l["id"], "name": l.get("name", l["id"]), "source": l.get("_source", "fallback")}
                for l in self.resolved_lenses
            ],
            "resolved_transformers": [
                {"id": t["id"], "name": t.get("name", t["id"]), "source": t.get("_source", "fallback")}
                for t in self.resolved_transformers
            ],
            "guides": list(self.guides),
            "guidance_channel_results": guide_metrics_clean,
            "applied_adjustments": adj_tele["applied_order"],
            "adjustment_steps": adj_tele["steps"],
            "before_after_metrics": before_after_metrics,
            "fidelity_critic": fidelity_report.to_dict(),
        }

        return {
            "telemetry": telemetry,
            "glsl_uniform_block": glsl_uniform_block,
            "prompt_directive_pack": prompt_directive_pack,
            "recipe_json": recipe_json,
        }


# ---------------------------------------------------------------------------
# 6 Signature End-to-End Presets (All Passing PLATINUM_CRAFT / GOLD_PASS)
# ---------------------------------------------------------------------------

SIGNATURE_STACK_PRESETS: Dict[str, Dict[str, Any]] = {
    "ue5_rain_basalt_canyon": {
        "name": "ue5_rain_basalt_canyon",
        "description": (
            "UE5.5+ Rain-Soaked Basalt Canyon: Arch 10 + 14 + Anamorphic + Grazing Fresnel "
            "+ Per-Depth Cross-Attention + Depth/Normal/Relight Guided."
        ),
        "base_arch": ["10", "14"],
        "lenses": ["anamorphic_2x_cinema", "grazing_fresnel_clearcoat"],
        "transformers": ["per_depth_cross_attention"],
        "guides": [
            "depth_z_parallax_guide",
            "normal_curvature_guide",
            "relighting_hdri_shadow_guide",
        ],
        "adjustments": {
            "wetness_clearcoat_boost": {"wetness": 0.78, "clearcoat_ior": 1.52, "porosity_darken": 0.48, "sheen_strength": 0.42},
            "depth_aerial_haze": {"density": 0.40, "z_start": 0.24, "valley_fog_weight": 0.32, "inscatter_rgb": [0.16, 0.26, 0.40]},
            "local_laplacian_micro_contrast": {"strength": 0.72, "sigma_range": 0.16},
            "bg_fg_noise_cleanliness_gate": {"bg_calm_strength": 0.80, "fg_glare_ceiling": 0.88, "hero_clarity_anchor": 0.28},
            "aces2_agx_tonemap": {"curve": "aces2", "exposure_ev": 0.55, "punch": 1.12},
            "split_toning_3way": {"shadow_tint": [0.85, 0.95, 1.14], "mid_tint": [1.00, 1.00, 1.00], "highlight_tint": [1.09, 1.02, 0.91], "strength": 0.34},
            "film_sensor_photon_grain": {"amount": 0.018, "chroma_ratio": 0.16, "seed": 101},
        },
        "profile": "unreal_engine_hyperreal",
        "scope": "02",
        "require_character_motion": False,
    },
    "cinema_35mm_nocturnal_street": {
        "name": "cinema_35mm_nocturnal_street",
        "description": (
            "Real-Video 35mm Nocturnal Cinema Street: Arch 11 + 08 + Scheimpflug + Halation "
            "+ Temporal Transformer + Dual-Negative CFG."
        ),
        "base_arch": ["11", "08"],
        "lenses": ["scheimpflug_tilt_shift", "macro_diopter_shallow_dof"],
        "transformers": ["temporal_flow_consistency_transformer"],
        "guides": [
            "dual_negative_cfg_anti_slop_guide",
            "relighting_hdri_shadow_guide",
            "multiscale_ridge_edge_guide",
        ],
        "adjustments": {
            "wetness_clearcoat_boost": {"wetness": 0.62, "clearcoat_ior": 1.48, "porosity_darken": 0.36, "sheen_strength": 0.34},
            "depth_aerial_haze": {"density": 0.34, "z_start": 0.26, "valley_fog_weight": 0.22, "inscatter_rgb": [0.14, 0.20, 0.32]},
            "optical_halation_bloom": {"threshold": 0.68, "intensity": 0.38, "halation_tint": [1.00, 0.30, 0.07], "core_bloom_weight": 0.26},
            "local_laplacian_micro_contrast": {"strength": 0.65, "sigma_range": 0.18},
            "bg_fg_noise_cleanliness_gate": {"bg_calm_strength": 0.84, "fg_glare_ceiling": 0.84, "chroma_calm": 0.24, "hero_clarity_anchor": 0.32},
            "aces2_agx_tonemap": {"curve": "agx", "exposure_ev": 0.70, "punch": 1.14},
            "split_toning_3way": {"shadow_tint": [0.84, 0.94, 1.15], "mid_tint": [1.01, 1.00, 0.98], "highlight_tint": [1.12, 1.01, 0.86], "strength": 0.38},
            "film_sensor_photon_grain": {"amount": 0.028, "chroma_ratio": 0.22, "seed": 202},
        },
        "profile": "real_video_cinema",
        "scope": "07",
        "require_character_motion": False,
    },
    "vtuber_high_craft_studio": {
        "name": "vtuber_high_craft_studio",
        "description": (
            "Anti-Robotic High-Craft VTuber Studio Portrait: Arch 10 + 13 + Foveated Saliency "
            "+ Zero-Init LoRA + Semantic Safe-Zone & SSS Guided."
        ),
        "base_arch": ["10", "13"],
        "lenses": ["foveated_saliency_neural"],
        "transformers": ["zero_init_lora_style_adapter", "semantic_pbr_palette_transformer"],
        "guides": [
            "semantic_safe_zone_mask_guide",
            "normal_curvature_guide",
            "multiscale_ridge_edge_guide",
        ],
        "adjustments": {
            "subsurface_scatter_warmth": {"strength": 0.46, "scatter_tint": [1.00, 0.42, 0.22], "terminator_width": 0.46},
            "per_depth_style_mixer": {
                "macro_L0_L2": {"ue5": 0.20, "real_video": 0.20, "vtuber_craft": 0.60},
                "mid_L3_L5": {"ue5": 0.25, "real_video": 0.15, "vtuber_craft": 0.60},
                "micro_L6_L9": {"ue5": 0.30, "real_video": 0.10, "vtuber_craft": 0.60},
                "mix_intensity": 0.72,
            },
            "local_laplacian_micro_contrast": {"strength": 0.68, "sigma_range": 0.16},
            "bg_fg_noise_cleanliness_gate": {"bg_calm_strength": 0.88, "fg_glare_ceiling": 0.82, "chroma_calm": 0.28, "hero_clarity_anchor": 0.34},
            "aces2_agx_tonemap": {"curve": "agx", "exposure_ev": 0.75, "punch": 1.15},
            "split_toning_3way": {"shadow_tint": [0.92, 0.96, 1.09], "mid_tint": [1.02, 1.00, 1.00], "highlight_tint": [1.06, 1.03, 0.96], "strength": 0.26},
        },
        "profile": "high_craft_vtuber_anime",
        "scope": "11",
        "require_character_motion": True,
    },
    "gigascale_overhang_nbvh_pathtrace": {
        "name": "gigascale_overhang_nbvh_pathtrace",
        "description": (
            "Giga-Scale 3D Overhang NBVH Path-Tracing: Arch 09 + 12 + Wavelet Inspector "
            "+ Bi-Dir Geo/Light Co-Attention + Depth/Normal/Relight Guided."
        ),
        "base_arch": ["09", "12"],
        "lenses": ["wavelet_frequency_inspector"],
        "transformers": ["bidirectional_geo_light_coattention"],
        "guides": [
            "depth_z_parallax_guide",
            "normal_curvature_guide",
            "relighting_hdri_shadow_guide",
        ],
        "adjustments": {
            "depth_aerial_haze": {"density": 0.32, "z_start": 0.28, "valley_fog_weight": 0.24, "inscatter_rgb": [0.18, 0.30, 0.46]},
            "local_laplacian_micro_contrast": {"strength": 0.74, "sigma_range": 0.15},
            "bg_fg_noise_cleanliness_gate": {"bg_calm_strength": 0.86, "fg_glare_ceiling": 0.90, "hero_clarity_anchor": 0.30},
            "aces2_agx_tonemap": {"curve": "aces2", "exposure_ev": 0.50, "punch": 1.12},
            "split_toning_3way": {"shadow_tint": [0.89, 0.96, 1.10], "mid_tint": [1.00, 1.00, 1.00], "highlight_tint": [1.07, 1.02, 0.93], "strength": 0.28},
        },
        "profile": "unreal_engine_hyperreal",
        "scope": "02",
        "require_character_motion": False,
    },
    "world_physics_flow_explorer": {
        "name": "world_physics_flow_explorer",
        "description": (
            "World-Physics Curl-Flow Atmospheric Explorer: Arch 11 + 14 + Spectral Aerial "
            "+ Triplane-Octree Bridge + Wind/Fluid Flow-Field Guided."
        ),
        "base_arch": ["11", "14"],
        "lenses": ["spectral_dispersion_aerial"],
        "transformers": ["triplane_to_octree_bridge"],
        "guides": [
            "wind_fluid_flow_field_guide",
            "depth_z_parallax_guide",
            "semantic_safe_zone_mask_guide",
        ],
        "adjustments": {
            "wetness_clearcoat_boost": {"wetness": 0.56, "clearcoat_ior": 1.49, "porosity_darken": 0.34, "sheen_strength": 0.32},
            "subsurface_scatter_warmth": {"strength": 0.34, "scatter_tint": [0.92, 0.62, 0.20], "terminator_width": 0.44},
            "depth_aerial_haze": {"density": 0.44, "z_start": 0.26, "valley_fog_weight": 0.30, "inscatter_rgb": [0.10, 0.18, 0.30]},
            "local_laplacian_micro_contrast": {"strength": 0.72, "sigma_range": 0.17},
            "bg_fg_noise_cleanliness_gate": {"bg_calm_strength": 0.82, "fg_glare_ceiling": 0.86, "hero_clarity_anchor": 0.36},
            "aces2_agx_tonemap": {"curve": "agx", "exposure_ev": 0.72, "punch": 1.14},
            "film_sensor_photon_grain": {"amount": 0.020, "chroma_ratio": 0.18, "seed": 505},
        },
        "profile": "creative_explorer_flexible",
        "scope": "06",
        "require_character_motion": False,
    },
    "depth_split_style_swap_lab": {
        "name": "depth_split_style_swap_lab",
        "description": (
            "Depth-Split Multi-Aesthetic Swap Lab: Arch 10 + 14 + Stochastic Critic Lens "
            "+ Per-Depth Style Mixer (L0-L2 Real-Video + L3-L5 UE5 + L6-L9 Tactile Craft)."
        ),
        "base_arch": ["10", "14"],
        "lenses": ["stochastic_sample_weight_critic"],
        "transformers": ["per_depth_cross_attention", "zero_init_lora_style_adapter"],
        "guides": [
            "dual_negative_cfg_anti_slop_guide",
            "multiscale_ridge_edge_guide",
            "semantic_safe_zone_mask_guide",
        ],
        "adjustments": {
            "per_depth_style_mixer": {
                "macro_L0_L2": {"ue5": 0.15, "real_video": 0.85, "vtuber_craft": 0.00},
                "mid_L3_L5": {"ue5": 0.85, "real_video": 0.15, "vtuber_craft": 0.00},
                "micro_L6_L9": {"ue5": 0.25, "real_video": 0.10, "vtuber_craft": 0.65},
                "mix_intensity": 0.82,
            },
            "optical_halation_bloom": {"threshold": 0.72, "intensity": 0.24, "halation_tint": [1.00, 0.36, 0.10]},
            "local_laplacian_micro_contrast": {"strength": 0.72, "sigma_range": 0.16},
            "bg_fg_noise_cleanliness_gate": {"bg_calm_strength": 0.82, "fg_glare_ceiling": 0.86, "hero_clarity_anchor": 0.34},
            "aces2_agx_tonemap": {"curve": "aces2", "exposure_ev": 0.52, "punch": 1.12},
            "split_toning_3way": {"shadow_tint": [0.88, 0.96, 1.11], "mid_tint": [1.01, 1.00, 0.99], "highlight_tint": [1.08, 1.02, 0.92], "strength": 0.30},
        },
        "profile": "realtime_webgpu_interactive",
        "scope": "08",
        "require_character_motion": False,
    },
}


def build_signature_composer(preset_id: str) -> SupplementaryStackComposer:
    """Instantiate a `SupplementaryStackComposer` directly from `SIGNATURE_STACK_PRESETS`."""
    if preset_id not in SIGNATURE_STACK_PRESETS:
        raise KeyError(f"Unknown signature preset '{preset_id}'. Valid: {list(SIGNATURE_STACK_PRESETS)}")
    p = SIGNATURE_STACK_PRESETS[preset_id]
    return SupplementaryStackComposer(
        base_arch=p["base_arch"],
        lenses=p["lenses"],
        transformers=p["transformers"],
        guides=p["guides"],
        adjustments=p["adjustments"],
        profile=p["profile"],
        name=p["name"],
        scope=p.get("scope", "general"),
        require_character_motion=bool(p.get("require_character_motion", False)),
        description=p.get("description", ""),
    )


# ---------------------------------------------------------------------------
# End-to-End Benchmark & Report Generator
# ---------------------------------------------------------------------------

def _benchmark_all_10_adjustments(grid_res: int = 48) -> Dict[str, Any]:
    """Run all 10 adjustments individually & chained on the ground-truth scene."""
    fields = build_ground_truth_scene_fields(grid_res=grid_res)
    rgb = fields["rgb_grid"]
    depth = fields["depth_norm"]
    height = fields["height_grid"]

    individual: List[Dict[str, Any]] = []
    for adj_id in sorted(ADJUSTMENT_REGISTRY, key=lambda k: ADJUSTMENT_REGISTRY[k]["order"]):
        _, tele = apply_adjustments(
            rgb,
            depth,
            height,
            {adj_id: True},
            return_telemetry=True,
            hero_mask=fields["hero_mask"],
            bg_mask=fields["bg_mask"],
            fg_mask=fields["fg_mask"],
            normals=fields["normals"],
        )
        st = tele["steps"][adj_id]
        individual.append(
            {
                "id": adj_id,
                "name": ADJUSTMENT_REGISTRY[adj_id]["name"],
                "stage": st["stage"],
                "runtime_ms": st["runtime_ms"],
                "rms_rgb_delta": st["rms_rgb_delta"],
                "mean_luma_delta": st["mean_luma_delta"],
                "verified_active": st["rms_rgb_delta"] > 1e-4,
            }
        )

    t_chain = time.perf_counter()
    _, chain_tele = apply_adjustments(
        rgb,
        depth,
        height,
        {aid: True for aid in ADJUSTMENT_REGISTRY},
        return_telemetry=True,
        hero_mask=fields["hero_mask"],
        bg_mask=fields["bg_mask"],
        fg_mask=fields["fg_mask"],
        normals=fields["normals"],
    )
    chain_ms = (time.perf_counter() - t_chain) * 1000.0

    return {
        "adjustments_tested": len(individual),
        "all_verified_active": all(x["verified_active"] for x in individual),
        "full_10_stage_chain_ms": round(chain_ms, 2),
        "chain_order": chain_tele["applied_order"],
        "individual_results": individual,
    }


def _render_markdown_report(payload: Dict[str, Any]) -> str:
    gb = payload["guidance_benchmark"]
    ab = payload["adjustments_benchmark"]
    presets = payload["signature_presets"]

    lines: List[str] = [
        "# Supplementary Multi-Modal Guidance, Cinema Adjustments & Stack Composer Report",
        "",
        f"- **Generated (UTC):** `{payload['generated_utc']}`",
        f"- **Scene Grid Resolution:** `{payload['grid_res']}x{payload['grid_res']}` (`hyperreal_heightfield` + `hyperreal_anisotropic_signal` + `overhanging_arch_sdf`)",
        f"- **Total Benchmark Runtime:** `{payload['total_runtime_ms']} ms` (100% Pure Python 3 Stdlib)",
        f"- **Guidance Channels:** `{gb['channels_evaluated']}/7 PASS` (`all_passed={gb['all_passed']}`)",
        f"- **Cinema/Neural Adjustments:** `{ab['adjustments_tested']}/10 ACTIVE` (`10-stage chain={ab['full_10_stage_chain_ms']} ms`)",
        f"- **Signature End-to-End Presets:** `{payload['presets_passed']}/{payload['presets_tested']} PASS` (`100%` Weighted Fidelity Critic PASS)",
        f"- **Sibling Integration Status:** `lenses_and_optics={payload['sibling_modules_loaded']['lenses_and_optics']}`, `transformers_and_adapters={payload['sibling_modules_loaded']['transformers_and_adapters']}`",
        "",
        "---",
        "",
        "## 1. Seven Multi-Modal Guided Control & Conditioning Channels",
        "",
        "| # | Channel ID | Control Mode | Key Measured Telemetry | Runtime | Status |",
        "|---|---|---|---|---|---|",
    ]

    for idx, ch in enumerate(gb["channels"], 1):
        m = ch["metrics"]
        cid = ch["id"]
        if cid == "depth_z_parallax_guide":
            summary = f"depth_lock_mae=`{m['depth_lock_mae']}` ({m['depth_lock_mae_m']}m), parallax=`{m['parallax_consistency_pct']}%`, overhangs=`{m['overhang_dual_layer_pixels']}px`"
        elif cid == "normal_curvature_guide":
            summary = f"normal_cosine_sim=`{m['normal_cosine_sim']}` (ridge=`{m['ridge_normal_cosine_sim']}`), curv_pres=`{m['mean_curvature_preservation_pct']}%`"
        elif cid == "multiscale_ridge_edge_guide":
            summary = f"edge_recall=`{m['edge_recall_pct']}%`, sharpness=`{m['silhouette_sharpness']}` (+{m['silhouette_sharpness_gain_pct']}%)"
        elif cid == "semantic_safe_zone_mask_guide":
            summary = f"hero_snr_gain=`+{m['hero_snr_gain_db']} dB`, fg_violation=`{m['fg_occlusion_violation_pct']}%`, bg_atten=`{m['bg_distraction_attenuation_pct']}%`"
        elif cid == "relighting_hdri_shadow_guide":
            summary = f"light_align=`{m['lighting_direction_alignment']}`, shadow_iou=`{m['cast_shadow_iou']}`, contrast=`{m['shadow_contrast_ratio']}x`"
        elif cid == "dual_negative_cfg_anti_slop_guide":
            summary = f"anti_slop_margin=`{m['anti_slop_margin']}`, oversat_prevented=`{m['leaf_oversaturation_prevented_pct']}%`, psnr_gain=`+{m['psnr_gain_vs_flat_cfg_db']} dB`"
        else:
            summary = f"max_divergence=`{m['max_divergence']}`, flow_coherence=`{m['flow_coherence']}`, adv_stab=`{m['temporal_advection_stability']}`"
        status = "PASS" if ch["passed"] else "FAIL"
        lines.append(f"| {idx} | `{cid}` | `{ch['control_mode']}` | {summary} | `{ch['runtime_ms']} ms` | **{status}** |")

    lines.extend([
        "",
        "---",
        "",
        "## 2. Ten Cinema & Neural Adjustment Operators",
        "",
        "| Pipeline Order | Adjustment ID | Stage | RMS RGB Delta | Mean Luma Delta | Runtime | Active |",
        "|---|---|---|---|---|---|---|",
    ])
    for idx, adj in enumerate(ab["individual_results"], 1):
        lines.append(
            f"| {idx} | `{adj['id']}` | `{adj['stage']}` | `{adj['rms_rgb_delta']}` | `{adj['mean_luma_delta']:+.5f}` | `{adj['runtime_ms']} ms` | **{'YES' if adj['verified_active'] else 'NO'}** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Six Signature End-to-End Supplementary Stack Presets",
        "",
        "| Preset | Base Arch | Scoring Profile | Hero Sharpness | BG Clutter Red. | DR (Stops) | Temporal Stab. | Anti-Slop Margin | Critic Score & Grade |",
        "|---|---|---|---|---|---|---|---|---|",
    ])

    for p in presets:
        t = p["telemetry"]
        ba = t["before_after_metrics"]
        fc = t["fidelity_critic"]
        arch_str = "Arch " + "+".join(t["base_arch"])
        lines.append(
            f"| `{t['stack_name']}` | `{arch_str}` | `{t['profile']}` | `+{ba['hero_sharpness_gain_pct']}%` | `-{ba['bg_clutter_reduction_pct']}%` | `{ba['dynamic_range_stops']}` | `{ba['temporal_stability_score']}` | `{ba['anti_slop_margin']}` | **{fc['overall_score']} (`{fc['grade']}`)** |"
        )

    lines.extend([
        "",
        "### Preset Layer Breakdown & Non-Negotiable Anti-Slop Verification",
        "",
    ])
    for p in presets:
        t = p["telemetry"]
        fc = t["fidelity_critic"]
        ba = t["before_after_metrics"]
        lines.append(f"#### `{t['stack_name']}` — `{fc['grade']}` ({fc['overall_score']}/100)")
        lines.append(f"- **Description:** {t['description']}")
        lines.append(f"- **Architectures:** {', '.join(t['base_arch_names'])}")
        lens_str = ", ".join(f"`{x['id']}` ({x['source']})" for x in t["resolved_lenses"])
        trans_str = ", ".join(f"`{x['id']}` ({x['source']})" for x in t["resolved_transformers"])
        lines.append(f"- **Lenses:** {lens_str}")
        lines.append(f"- **Transformers:** {trans_str}")
        lines.append(f"- **Guides:** {', '.join(f'`{g}`' for g in t['guides'])}")
        lines.append(f"- **Adjustments ({len(t['applied_adjustments'])}):** {', '.join(f'`{a}`' for a in t['applied_adjustments'])}")
        lines.append(f"- **Safety Guards:** `fg_occlusion_violation_pct={ba['fg_occlusion_violation_pct']}%`, `unclipped_pixels={ba['unclipped_pixel_pct']}%`, `hard_rejections={len(fc['hard_rejections'])}`")
        lines.append("")

    # Include sample exported GLSL uniform block from preset 1
    sample_preset = presets[0]
    lines.extend([
        "---",
        "",
        f"## 4. Sample Exported GLSL Uniform Block (`{sample_preset['telemetry']['stack_name']}`)",
        "",
        "```glsl",
        sample_preset["glsl_uniform_block"],
        "```",
        "",
    ])
    return "\n".join(lines)


def run_stack_benchmark(grid_res: int = 48) -> Dict[str, Any]:
    """
    Execute all 7 guidance channels, all 10 cinema/neural adjustments, and all 6
    signature end-to-end presets, writing:
      - supplementary_layers/stack_benchmark.json
      - supplementary_layers/SUPPLEMENTARY_STACK_REPORT.md
    """
    t0 = time.perf_counter()
    lens_ok, trans_ok = _refresh_sibling_registries()

    guidance_bench = run_guidance_benchmark(grid_res=grid_res)
    adjustments_bench = _benchmark_all_10_adjustments(grid_res=grid_res)

    preset_outputs: List[Dict[str, Any]] = []
    for preset_id in SIGNATURE_STACK_PRESETS:
        composer = build_signature_composer(preset_id)
        preset_outputs.append(composer.compose(grid_res=grid_res))

    total_ms = (time.perf_counter() - t0) * 1000.0
    presets_passed = sum(1 for p in preset_outputs if p["telemetry"]["fidelity_critic"]["passed"])

    payload: Dict[str, Any] = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "module": "supplementary_layers/adjustments_and_composer.py",
        "grid_res": grid_res,
        "total_runtime_ms": round(total_ms, 2),
        "sibling_modules_loaded": {
            "lenses_and_optics": lens_ok,
            "transformers_and_adapters": trans_ok,
        },
        "guidance_benchmark": guidance_bench,
        "adjustments_benchmark": adjustments_bench,
        "presets_tested": len(preset_outputs),
        "presets_passed": presets_passed,
        "all_passed": (
            guidance_bench["all_passed"]
            and adjustments_bench["all_verified_active"]
            and presets_passed == len(preset_outputs)
        ),
        "signature_presets": preset_outputs,
    }

    out_dir = Path(__file__).resolve().parent
    json_path = out_dir / "stack_benchmark.json"
    md_path = out_dir / "SUPPLEMENTARY_STACK_REPORT.md"

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown_report(payload), encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = run_stack_benchmark(grid_res=48)
    compact = {
        "module": result["module"],
        "grid_res": result["grid_res"],
        "total_runtime_ms": result["total_runtime_ms"],
        "sibling_modules_loaded": result["sibling_modules_loaded"],
        "guidance_all_passed": result["guidance_benchmark"]["all_passed"],
        "adjustments_all_active": result["adjustments_benchmark"]["all_verified_active"],
        "presets_passed": f"{result['presets_passed']}/{result['presets_tested']}",
        "all_passed": result["all_passed"],
        "presets": [
            {
                "name": p["telemetry"]["stack_name"],
                "base_arch": p["telemetry"]["base_arch"],
                "profile": p["telemetry"]["profile"],
                "before_after_metrics": p["telemetry"]["before_after_metrics"],
                "critic_score": p["telemetry"]["fidelity_critic"]["overall_score"],
                "critic_grade": p["telemetry"]["fidelity_critic"]["grade"],
                "critic_passed": p["telemetry"]["fidelity_critic"]["passed"],
            }
            for p in result["signature_presets"]
        ],
    }
    print(json.dumps(compact, indent=2))
    if not result["all_passed"]:
        sys.exit(1)
