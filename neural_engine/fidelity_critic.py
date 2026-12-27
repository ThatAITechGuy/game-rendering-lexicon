#!/usr/bin/env python3
"""
Multi-Profile, Sample-Weighted, Allowance-Aware Anti-Robotic / Anti-Low-Poly Fidelity Critic.

Designed for Hyper-Realistic Unreal Engine 5.5+, Real-Video 35mm Cinema / Live-Action,
Hyper-Real Digital Humans, High-Craft VTuber/Anime Hybrids, Real-Time WebGPU, and
Creative Exploration — allowing intentional stylistic and optical trade-offs through
profile-specific sample weights, per-dimension fidelity allowances, and novelty rewards
while keeping strict non-negotiable guards against low-poly, flat, and robotic slop.
"""
from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

_NO_NEG = r"(?<!anti-)(?<!anti )(?<!non-)(?<!non )(?<!no )(?<!zero )"

BANNED_SLOP_PATTERNS = [
    _NO_NEG + r"\blow[\s-]*poly\b",
    _NO_NEG + r"\bblocky\b",
    _NO_NEG + r"\bprimitive\s+(?:box|cube|sphere|cylinder)s?\b",
    _NO_NEG + r"\bflat[\s-]*shad(?:ed|ing)\b",
    _NO_NEG + r"\brobotic\b",
    _NO_NEG + r"\bstiff\s+(?:pose|rig|joints?|animation)\b",
    _NO_NEG + r"\bplastic\s+skin\b",
    _NO_NEG + r"\buncanny\s+stare\b",
    _NO_NEG + r"\bsingle[\s-]*octave\b",
    _NO_NEG + r"\bgeneric\s+toon\b",
    _NO_NEG + r"\bstick[\s-]*figure\b",
    _NO_NEG + r"\bplaceholder\s+mesh\b",
]

HIGH_CRAFT_SIGNALS = {
    "fractal_high_freq": [
        "fbm", "ridged", "domain warp", "multi-octave", "curl noise", "worley", "erosion",
        "micro-normal", "micro-detail", "detail normal", "gabor", "phasor", "stbn", "blue noise",
        "spectral", "fft", "tessendorf", "voronoi", "octaves", "fractal", "photogrammetry", "quixel", "megascans",
    ],
    "geometry_silhouette": [
        "nanite", "tessellation", "displacement", "parallax occlusion", "pom", "cone step",
        "catmull-clark", "opensubdiv", "subdivision", "micro-mesh", "dmm", "omm", "weighted normal",
        "mikktspace", "curvature", "silhouette", "high-subdivision", "sculpted", "strand-based", "groom", "metahuman",
    ],
    "organic_anti_robotic": [
        "springbone", "xpbd", "verlet", "inertialization", "motion matching", "secondary motion",
        "follow-through", "micro-saccade", "arkit", "facs", "vbridger", "blendshape", "corrective",
        "wrinkle", "breathing", "pendulum", "cloth", "hair physics", "eyelid", "dual-quaternion",
        "pivot painter", "wind", "fluid", "boids", "handheld", "camera shake", "optical flow", "live-action",
    ],
    "material_micro_fidelity": [
        "openpbr", "substrate", "subsurface", "sss", "dual-lobe", "anisotropic", "angel-ring",
        "cornea", "iris parallax", "meniscus", "clearcoat", "iridescence", "sheen", "glints",
        "kulla-conty", "specular aa", "toksvig", "lean", "sdf face shadow", "ilm", "liltoon", "mtoon",
        "roughness", "bent normal", "cavity", "brdf", "bsdf", "caustics", "fresnel", "porosity", "imperfection", "wear",
    ],
    "lighting_atmosphere_optics": [
        "volumetric", "froxel", "rayleigh", "mie", "bruneton", "hillaire", "nubis", "lumen", "megalights",
        "restir", "radiance cascades", "ddgi", "gtao", "pcss", "virtual shadow", "aces", "agx",
        "pbr neutral", "bokeh", "dof", "dual-kawase", "halation", "chromatic", "rim light",
        "three-point", "exposure", "hdr", "ibl", "reflection", "caustic", "arri", "alexa", "anamorphic", "35mm", "film grain",
    ],
    "bg_fg_composition_optics": [
        "bokeh", "depth veil", "aerial perspective", "kuwahara", "bilateral", "karis", "stbn",
        "safe-zone", "safe zone", "alpha matting", "light-wrap", "contact shadow", "parallax",
        "vignette", "depth-faded", "reactive mask", "raindrop refraction", "value hierarchy",
        "silhouette", "shallow dof", "f/1.4", "f/1.6", "f/1.8", "f/2.0", "focus pull", "lens breathing",
    ],
}

# ---------------------------------------------------------------------------
# 6 Unique Style-Specific Scoring Profiles (Sample Weights + Fidelity Allowances)
# ---------------------------------------------------------------------------
SCORING_PROFILES: Dict[str, Dict[str, Any]] = {
    "unreal_engine_hyperreal": {
        "label": "Unreal Engine 5.5+ Hyper-Real (Nanite / Lumen / Substrate)",
        "description": "Prioritizes Nanite micro-geometry, Substrate/OpenPBR micro-surface imperfections, Lumen/MegaLights GI & volumetrics, and zero-artifact temporal stability.",
        "weights": {
            "anti_slop_compliance": 0.13,
            "fractal_complexity": 0.16,
            "geometric_density": 0.18,
            "organic_motion_anti_robotic": 0.11,
            "material_micro_fidelity": 0.18,
            "lighting_atmosphere_optics": 0.15,
            "bg_fg_composition_optics": 0.09,
        },
        "allowances": {
            "fractal_complexity": 4.0,
            "geometric_density": 3.0,
            "organic_motion_anti_robotic": 6.0,
            "material_micro_fidelity": 3.0,
            "lighting_atmosphere_optics": 4.0,
            "bg_fg_composition_optics": 8.0,
        },
        "pass_threshold": 80.0,
        "tolerance_band": 7.0,
        "min_dim_floor": 60.0,
        "min_octaves_hard": 5,
        "novelty_weight": 0.04,
    },
    "real_video_cinema": {
        "label": "Real-Video 35mm Live-Action Cinema (ARRI / Venice / Handheld)",
        "description": "Prioritizes photographic realism, physical optics (bokeh, halation, natural grain, real exposure), organic camera/world motion, and BG/FG depth separation. Intentionally gives fidelity allowance for natural atmospheric softening, wet blur, and imperfect real-world lighting.",
        "weights": {
            "anti_slop_compliance": 0.12,
            "fractal_complexity": 0.12,
            "geometric_density": 0.12,
            "organic_motion_anti_robotic": 0.16,
            "material_micro_fidelity": 0.16,
            "lighting_atmosphere_optics": 0.18,
            "bg_fg_composition_optics": 0.14,
        },
        "allowances": {
            "fractal_complexity": 9.0,
            "geometric_density": 8.0,
            "organic_motion_anti_robotic": 5.0,
            "material_micro_fidelity": 6.0,
            "lighting_atmosphere_optics": 4.0,
            "bg_fg_composition_optics": 5.0,
        },
        "pass_threshold": 78.0,
        "tolerance_band": 9.0,
        "min_dim_floor": 56.0,
        "min_octaves_hard": 4,
        "novelty_weight": 0.05,
    },
    "hyperreal_digital_human": {
        "label": "Hyper-Real Digital Human / MetaHuman Cinema Portrait",
        "description": "Emphasizes dual-lobe skin SSS, micro-pores, FACS wrinkles, eye cornea optics, non-robotic micro-motion, and portrait studio bokeh (allowing softer low-frequency background).",
        "weights": {
            "anti_slop_compliance": 0.13,
            "fractal_complexity": 0.11,
            "geometric_density": 0.14,
            "organic_motion_anti_robotic": 0.21,
            "material_micro_fidelity": 0.19,
            "lighting_atmosphere_optics": 0.12,
            "bg_fg_composition_optics": 0.10,
        },
        "allowances": {
            "fractal_complexity": 9.0,
            "geometric_density": 5.0,
            "organic_motion_anti_robotic": 2.0,
            "material_micro_fidelity": 3.0,
            "lighting_atmosphere_optics": 6.0,
            "bg_fg_composition_optics": 6.0,
        },
        "pass_threshold": 80.0,
        "tolerance_band": 7.5,
        "min_dim_floor": 58.0,
        "min_octaves_hard": 5,
        "novelty_weight": 0.04,
    },
    "high_craft_vtuber_anime": {
        "label": "High-Craft VTuber / Anime NPR-PBR Hybrid (Anti-Robotic)",
        "description": "Emphasizes expressive VBridger/SpringBone motion, SDF face shadows, cornea-caustic eyes, angel-ring hair, and clean silhouette/BG isolation — granting allowance for intentional stylized surface smoothness while rejecting blocky or robotic slop.",
        "weights": {
            "anti_slop_compliance": 0.14,
            "fractal_complexity": 0.10,
            "geometric_density": 0.13,
            "organic_motion_anti_robotic": 0.22,
            "material_micro_fidelity": 0.18,
            "lighting_atmosphere_optics": 0.11,
            "bg_fg_composition_optics": 0.12,
        },
        "allowances": {
            "fractal_complexity": 11.0,
            "geometric_density": 7.0,
            "organic_motion_anti_robotic": 2.0,
            "material_micro_fidelity": 4.0,
            "lighting_atmosphere_optics": 7.0,
            "bg_fg_composition_optics": 6.0,
        },
        "pass_threshold": 79.0,
        "tolerance_band": 8.0,
        "min_dim_floor": 56.0,
        "min_octaves_hard": 4,
        "novelty_weight": 0.05,
    },
    "realtime_webgpu_interactive": {
        "label": "Real-Time 60-120fps WebGPU / GPU-Driven Interactive",
        "description": "Balances cinema fidelity with real-time compute/streaming budgets (allows practical volumetric sample counts, 2-bounce GI, and RDO compression while enforcing clean micro-detail and specular AA).",
        "weights": {
            "anti_slop_compliance": 0.13,
            "fractal_complexity": 0.15,
            "geometric_density": 0.16,
            "organic_motion_anti_robotic": 0.12,
            "material_micro_fidelity": 0.17,
            "lighting_atmosphere_optics": 0.15,
            "bg_fg_composition_optics": 0.12,
        },
        "allowances": {
            "fractal_complexity": 7.0,
            "geometric_density": 7.0,
            "organic_motion_anti_robotic": 8.0,
            "material_micro_fidelity": 6.0,
            "lighting_atmosphere_optics": 9.0,
            "bg_fg_composition_optics": 8.0,
        },
        "pass_threshold": 76.0,
        "tolerance_band": 8.5,
        "min_dim_floor": 54.0,
        "min_octaves_hard": 5,
        "novelty_weight": 0.05,
    },
    "creative_explorer_flexible": {
        "label": "Creative Explorer (Wide Fidelity Allowance & Novelty Bonus)",
        "description": "Designed for moody, foggy, minimalist-silhouette, dramatic chiaroscuro, rain-storm, or alien-physics variations where intentionally dialing back one axis makes the shot stronger — rewarding novelty while still blocking low-poly/robotic slop.",
        "weights": {
            "anti_slop_compliance": 0.12,
            "fractal_complexity": 0.14,
            "geometric_density": 0.14,
            "organic_motion_anti_robotic": 0.15,
            "material_micro_fidelity": 0.15,
            "lighting_atmosphere_optics": 0.16,
            "bg_fg_composition_optics": 0.14,
        },
        "allowances": {
            "fractal_complexity": 12.0,
            "geometric_density": 10.0,
            "organic_motion_anti_robotic": 10.0,
            "material_micro_fidelity": 10.0,
            "lighting_atmosphere_optics": 9.0,
            "bg_fg_composition_optics": 9.0,
        },
        "pass_threshold": 74.0,
        "tolerance_band": 12.0,
        "min_dim_floor": 50.0,
        "min_octaves_hard": 4,
        "novelty_weight": 0.10,
    },
}


def resolve_scoring_profile(profile: Optional[str], scope: str = "general") -> str:
    if profile and profile in SCORING_PROFILES:
        return profile
    alias_map = {
        "photoreal_aaa": "unreal_engine_hyperreal",
        "unreal": "unreal_engine_hyperreal",
        "ue5": "unreal_engine_hyperreal",
        "real_video": "real_video_cinema",
        "live_action": "real_video_cinema",
        "cinema": "real_video_cinema",
        "cinematic_stylized": "real_video_cinema",
        "offline_pathtraced": "unreal_engine_hyperreal",
        "realtime_webgpu": "realtime_webgpu_interactive",
        "vtuber": "high_craft_vtuber_anime",
        "creative": "creative_explorer_flexible",
    }
    if profile and profile.lower() in alias_map:
        return alias_map[profile.lower()]
    if scope in ("11", "vtuber", "anime"):
        return "high_craft_vtuber_anime"
    if scope in ("09", "character"):
        return "hyperreal_digital_human"
    if scope in ("04", "08"):
        return "realtime_webgpu_interactive"
    if scope in ("07",):
        return "real_video_cinema"
    return "unreal_engine_hyperreal"


@dataclass
class FidelityReport:
    overall_score: float
    passed: bool
    dimension_scores: Dict[str, float]
    hard_rejections: List[str]
    improvement_actions: List[str]
    profile: str = "unreal_engine_hyperreal"
    grade: str = "GOLD_PASS"
    raw_overall_score: float = 0.0
    novelty_bonus: float = 0.0
    effective_weights: Dict[str, float] = field(default_factory=dict)
    applied_allowances: Dict[str, float] = field(default_factory=dict)
    allowed_variance_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "overall_score": round(self.overall_score, 2),
            "raw_overall_score": round(self.raw_overall_score, 2),
            "passed": self.passed,
            "grade": self.grade,
            "profile": self.profile,
            "novelty_bonus": round(self.novelty_bonus, 2),
            "dimension_scores": {k: round(v, 2) for k, v in self.dimension_scores.items()},
            "effective_weights": {k: round(v, 4) for k, v in self.effective_weights.items()},
            "applied_allowances": {k: round(v, 2) for k, v in self.applied_allowances.items()},
            "allowed_variance_notes": self.allowed_variance_notes,
            "hard_rejections": self.hard_rejections,
            "improvement_actions": self.improvement_actions,
        }


def _normalize_weights(base_w: Dict[str, float], overrides: Optional[Dict[str, float]]) -> Dict[str, float]:
    merged = dict(base_w)
    if overrides:
        for k, v in overrides.items():
            if k in merged and float(v) > 0.0:
                merged[k] = float(v)
    total = sum(merged.values()) or 1.0
    return {k: v / total for k, v in merged.items()}


def evaluate_config_fidelity(
    params: Dict[str, Any],
    prompt_text: str = "",
    negative_prompt: str = "",
    scope: str = "general",
    require_character_motion: bool = False,
    profile: Optional[str] = None,
    sample_weights: Optional[Dict[str, float]] = None,
    allowances: Optional[Dict[str, float]] = None,
    tolerance_override: Optional[float] = None,
    novelty_distance: float = 0.0,
) -> FidelityReport:
    """
    Score a multi-layer rendering harness config + prompt stack from 0 to 100 across 7 dimensions
    using profile-specific sample weights, configurable fidelity allowances, and novelty rewards,
    while issuing hard rejections for low-poly, flat-shaded, or robotic slop.
    """
    prof_key = resolve_scoring_profile(profile, scope=scope)
    prof = SCORING_PROFILES[prof_key]
    eff_weights = _normalize_weights(prof["weights"], sample_weights)
    eff_allowances = dict(prof["allowances"])
    if allowances:
        for k, v in allowances.items():
            eff_allowances[k] = max(0.0, float(v))

    hard_rejections: List[str] = []
    actions: List[str] = []
    variance_notes: List[str] = []

    p_low = (prompt_text or "").lower()
    n_low = (negative_prompt or "").lower()

    # 1. Anti-Slop Text Compliance
    slop_hits = []
    for pat in BANNED_SLOP_PATTERNS:
        m = re.search(pat, p_low)
        if m:
            slop_hits.append(m.group(0).strip())
    if slop_hits:
        hard_rejections.append(f"Positive prompt contains banned low-craft phrase(s): {', '.join(slop_hits[:4])}")
    neg_guards = sum(
        1 for kw in ("low-poly", "low poly", "robotic", "flat", "blocky", "stiff", "plastic", "low-fractal", "faceted")
        if kw in n_low
    )
    anti_slop_score = 100.0 if (not slop_hits and neg_guards >= 4) else max(0.0, 60.0 + neg_guards * 10.0 - len(slop_hits) * 35.0)
    if neg_guards < 4:
        actions.append("Strengthen anti-slop negative constraints (forbid low-poly, robotic rigging, flat shading, and low-fractal noise).")

    # 2. Fractal & Spectral Complexity Score
    octaves = float(params.get("fractal_octaves", 0))
    domain_warp = float(params.get("domain_warp_strength", 0.0))
    micro_freq = float(params.get("micro_detail_frequency", 0.0))
    sig_frac = sum(1 for kw in HIGH_CRAFT_SIGNALS["fractal_high_freq"] if kw in p_low)

    min_oct_hard = int(prof.get("min_octaves_hard", 5))
    if octaves > 0 and octaves < min_oct_hard:
        hard_rejections.append(f"Low-fractal rejection ({prof_key}): fractal_octaves={octaves:g} < {min_oct_hard}.")
    frac_raw = (
        min(45.0, (octaves / 8.0) * 45.0)
        + min(20.0, (domain_warp / 0.6) * 20.0)
        + min(20.0, (micro_freq / 12.0) * 20.0)
        + min(15.0, sig_frac * 5.0)
    )
    frac_allow = eff_allowances.get("fractal_complexity", 0.0)
    frac_score = min(100.0, frac_raw + (frac_allow if (octaves >= min_oct_hard and frac_raw < 85.0) else 0.0))
    if frac_score > frac_raw + 0.5:
        variance_notes.append(f"Applied +{frac_score - frac_raw:.1f} fractal allowance for '{prof_key}' natural/stylized surface balance.")
    if frac_score < 68.0:
        actions.append("Raise fractal_octaves (6-10) with domain warping (0.35-0.85) or add micro-detail harmonics.")

    # 3. Geometric & Silhouette Density Score (Anti-Low-Poly Gate)
    subdiv = float(params.get("subdivision_level", 0))
    pom_steps = float(params.get("pom_steps", 0))
    disp_amp = float(params.get("displacement_strength", 0.0))
    silhouette_smooth = float(params.get("silhouette_continuity_g2", 0.0))
    sig_geo = sum(1 for kw in HIGH_CRAFT_SIGNALS["geometry_silhouette"] if kw in p_low)

    if subdiv > 0 and subdiv < 3 and pom_steps < 24 and disp_amp < 0.05:
        hard_rejections.append(f"Low-poly rejection: subdivision_level={subdiv:g} with insufficient displacement/POM.")
    geo_raw = (
        min(35.0, (subdiv / 4.0) * 35.0)
        + min(25.0, (max(pom_steps / 48.0, disp_amp / 0.4)) * 25.0)
        + min(20.0, silhouette_smooth * 20.0)
        + min(20.0, sig_geo * 5.0)
    )
    geo_allow = eff_allowances.get("geometric_density", 0.0)
    geo_score = min(100.0, geo_raw + (geo_allow if (subdiv >= 3 and geo_raw < 85.0) else 0.0))
    if geo_score > geo_raw + 0.5:
        variance_notes.append(f"Applied +{geo_score - geo_raw:.1f} geometric allowance under '{prof_key}'.")
    if geo_score < 68.0:
        actions.append("Increase subdivision/Nanite depth (>=3), enable POM/displacement, and maintain smooth G2 silhouettes.")

    # 4. Organic Motion & Anti-Robotic Expressiveness Score
    is_char = require_character_motion or scope in ("09", "11", "vtuber", "character", "anime")
    spring_damping = float(params.get("secondary_physics_layers", 0))
    micro_motion = float(params.get("micro_motion_richness", 0.0))
    blendshapes = float(params.get("facial_blendshape_count", 0))
    sig_mot = sum(1 for kw in HIGH_CRAFT_SIGNALS["organic_anti_robotic"] if kw in p_low)

    if is_char:
        if spring_damping < 2 or micro_motion < 0.45:
            hard_rejections.append(
                f"Robotic-character rejection: secondary_physics_layers={spring_damping:g} (<2) or micro_motion_richness={micro_motion:.2f} (<0.45)."
            )
        mot_raw = (
            min(35.0, (spring_damping / 4.0) * 35.0)
            + min(30.0, micro_motion * 30.0)
            + min(20.0, (blendshapes / 52.0) * 20.0)
            + min(15.0, sig_mot * 4.0)
        )
    else:
        mot_raw = min(100.0, 55.0 + min(25.0, micro_motion * 25.0) + min(20.0, sig_mot * 5.0))
    mot_allow = eff_allowances.get("organic_motion_anti_robotic", 0.0)
    mot_score = min(100.0, mot_raw + (mot_allow if (not is_char or spring_damping >= 2) and mot_raw < 86.0 else 0.0))
    if mot_score < 68.0:
        actions.append("Add organic secondary motion (XPBD/SpringBone, wind, fluid drift, natural handheld camera breathing, or micro-saccades).")

    # 5. Material & Micro-Surface Fidelity Score
    pbr_layers = float(params.get("material_sublayers", 0))
    sss_weight = float(params.get("subsurface_scatter_weight", 0.0))
    spec_aa = float(params.get("specular_aa_strength", 0.0))
    sig_mat = sum(1 for kw in HIGH_CRAFT_SIGNALS["material_micro_fidelity"] if kw in p_low)

    mat_raw = (
        min(40.0, (pbr_layers / 5.0) * 40.0)
        + min(20.0, min(1.0, sss_weight / 0.35) * 20.0)
        + min(20.0, min(1.0, spec_aa / 0.5) * 20.0)
        + min(20.0, sig_mat * 4.0)
    )
    mat_allow = eff_allowances.get("material_micro_fidelity", 0.0)
    mat_score = min(100.0, mat_raw + (mat_allow if (pbr_layers >= 3 and mat_raw < 86.0) else 0.0))
    if mat_score < 68.0:
        actions.append("Layer >=4 material sublayers (base, micro-roughness/imperfection, SSS/sheen, clearcoat/wetness) with Specular AA.")

    # 6. Lighting, Atmosphere & Camera Optics Score
    vol_steps = float(params.get("volumetric_samples", 0))
    gi_bounces = float(params.get("gi_bounces", 0))
    tonemap = str(params.get("tonemapper", "")).lower()
    tonemap_pts = 20.0 if any(t in tonemap for t in ("aces", "agx", "neutral", "gt7", "tony", "arri", "kodak")) else 6.0
    sig_lit = sum(1 for kw in HIGH_CRAFT_SIGNALS["lighting_atmosphere_optics"] if kw in p_low)

    lit_raw = (
        min(30.0, (vol_steps / 48.0) * 30.0)
        + min(25.0, (gi_bounces / 3.0) * 25.0)
        + tonemap_pts
        + min(25.0, sig_lit * 5.0)
    )
    lit_allow = eff_allowances.get("lighting_atmosphere_optics", 0.0)
    lit_score = min(100.0, lit_raw + (lit_allow if (gi_bounces >= 2 and lit_raw < 86.0) else 0.0))
    if lit_score < 68.0:
        actions.append("Enable multi-bounce GI (>=2), volumetric atmosphere, dynamic lighting rig, and filmic ACES 2.0 / AgX / ARRI LogC4 tonemapping.")

    # 7. Background / Foreground Noise Control & Optical Composition Score
    bg_ctrl = str(params.get("bg_noise_control", "")).lower()
    fg_ctrl = str(params.get("fg_noise_control", "")).lower()
    rim_int = float(params.get("rim_intensity", 1.1))
    sig_comp = sum(1 for kw in HIGH_CRAFT_SIGNALS["bg_fg_composition_optics"] if kw in p_low)
    bg_pts = 28.0 if (bg_ctrl and "raw" not in bg_ctrl) else (16.0 if sig_comp >= 2 else 10.0)
    fg_pts = 26.0 if (fg_ctrl and "raw" not in fg_ctrl) else (16.0 if sig_comp >= 1 else 10.0)
    rim_pts = 16.0 if 0.65 <= rim_int <= 2.4 else 8.0
    comp_raw = min(100.0, 12.0 + bg_pts + fg_pts + rim_pts + min(24.0, sig_comp * 6.0))
    comp_allow = eff_allowances.get("bg_fg_composition_optics", 0.0)
    comp_score = min(100.0, comp_raw + (comp_allow if comp_raw < 86.0 else 0.0))
    if comp_score < 68.0:
        actions.append("Attach Background/Foreground noise control (optical bokeh, aerial depth veil, Kuwahara calm, or focal safe-zone clamping).")

    raw_dims = {
        "anti_slop_compliance": min(100.0, anti_slop_score),
        "fractal_complexity": min(100.0, frac_raw),
        "geometric_density": min(100.0, geo_raw),
        "organic_motion_anti_robotic": min(100.0, mot_raw),
        "material_micro_fidelity": min(100.0, mat_raw),
        "lighting_atmosphere_optics": min(100.0, lit_raw),
        "bg_fg_composition_optics": min(100.0, comp_raw),
    }
    dims = {
        "anti_slop_compliance": min(100.0, anti_slop_score),
        "fractal_complexity": min(100.0, frac_score),
        "geometric_density": min(100.0, geo_score),
        "organic_motion_anti_robotic": min(100.0, mot_score),
        "material_micro_fidelity": min(100.0, mat_score),
        "lighting_atmosphere_optics": min(100.0, lit_score),
        "bg_fg_composition_optics": min(100.0, comp_score),
    }

    raw_overall = sum(raw_dims[k] * eff_weights[k] for k in raw_dims)
    weighted_overall = sum(dims[k] * eff_weights[k] for k in dims)

    # Reward genuine distinctiveness/novelty (without letting slop sneak through!)
    nov_bonus = 0.0
    if not hard_rejections and novelty_distance > 0.0:
        nov_bonus = min(7.5, novelty_distance * 100.0 * float(prof.get("novelty_weight", 0.04)) * 2.5)
    overall = min(100.0, weighted_overall + nov_bonus)

    pass_thresh = float(prof["pass_threshold"])
    tol_band = float(tolerance_override if tolerance_override is not None else prof["tolerance_band"])
    min_floor = float(prof["min_dim_floor"])
    min_dim = min(dims.values())

    if hard_rejections:
        passed = False
        grade = "REJECTED_ANTI_SLOP"
    elif overall >= 92.0 and min_dim >= min_floor + 6.0:
        passed = True
        grade = "PLATINUM_CRAFT"
    elif overall >= pass_thresh and min_dim >= min_floor:
        passed = True
        grade = "GOLD_PASS"
    elif overall >= (pass_thresh - tol_band) and min_dim >= (min_floor - tol_band * 0.65):
        passed = True
        grade = "SILVER_ALLOWED_WITHIN_TOLERANCE"
        variance_notes.append(
            f"Accepted within '{prof_key}' creative allowance band ({pass_thresh - tol_band:.1f}-{pass_thresh:.1f}); deliberate stylistic trade-off permitted."
        )
    else:
        passed = False
        grade = "REJECTED_BELOW_TOLERANCE"

    return FidelityReport(
        overall_score=overall,
        passed=passed,
        dimension_scores=dims,
        hard_rejections=hard_rejections,
        improvement_actions=actions,
        profile=prof_key,
        grade=grade,
        raw_overall_score=raw_overall,
        novelty_bonus=nov_bonus,
        effective_weights=eff_weights,
        applied_allowances=eff_allowances,
        allowed_variance_notes=variance_notes,
    )
