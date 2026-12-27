#!/usr/bin/env python3
"""
AI/ML Surrogate-Assisted, Sample-Weight-Diverse Adaptive Multi-Layer Parameter Controller.

Trains an online DynamicNeuralFieldMLP surrogate to map continuous rendering parameters to
multi-profile FidelityCritic scores, and supports:
  - Style-profile-aware scoring (`unreal_engine_hyperreal`, `real_video_cinema`,
    `hyperreal_digital_human`, `high_craft_vtuber_anime`, `realtime_webgpu_interactive`,
    `creative_explorer_flexible`)
  - Stochastic Sample-Weight Personas (each variation can emphasize a distinct visual priority
    such as Real-Video Optics, UE5 Micro-Geometry, Atmospheric Lighting, or BG/FG Noise Calm)
  - Fidelity Allowance Bands & Novelty-Preserving Pareto Diversity Selection
"""
from __future__ import annotations

import json
import math
import random
from typing import Any, Dict, List, Optional, Tuple

from neural_engine.fidelity_critic import (
    FidelityReport,
    SCORING_PROFILES,
    evaluate_config_fidelity,
    resolve_scoring_profile,
)
from neural_engine.neural_field_mlp import DynamicNeuralFieldMLP

PARAM_SPECS: List[Tuple[str, float, float, bool]] = [
    # (key, min_val, max_val, is_int)
    ("fractal_octaves", 5.0, 11.0, True),
    ("domain_warp_strength", 0.22, 0.95, False),
    ("micro_detail_frequency", 8.0, 28.0, False),
    ("subdivision_level", 3.0, 6.0, True),
    ("pom_steps", 28.0, 96.0, True),
    ("displacement_strength", 0.10, 0.65, False),
    ("silhouette_continuity_g2", 0.78, 1.00, False),
    ("secondary_physics_layers", 3.0, 7.0, True),
    ("micro_motion_richness", 0.62, 1.00, False),
    ("facial_blendshape_count", 52.0, 128.0, True),
    ("material_sublayers", 4.0, 8.0, True),
    ("subsurface_scatter_weight", 0.18, 0.85, False),
    ("specular_aa_strength", 0.45, 1.00, False),
    ("volumetric_samples", 28.0, 96.0, True),
    ("gi_bounces", 2.0, 5.0, True),
]

TONEMAPPERS = ["ACES 2.0", "AgX", "ARRI LogC4 Film", "Khronos PBR Neutral", "GT7 Perceptual"]

# Diverse sample-weight lenses so every generated batch explores genuinely different looks!
SAMPLE_WEIGHT_LENSES: List[Tuple[str, str, Dict[str, float]]] = [
    (
        "ue5_nanite_microsculpt",
        "unreal_engine_hyperreal",
        {"geometric_density": 0.26, "fractal_complexity": 0.22, "material_micro_fidelity": 0.20, "lighting_atmosphere_optics": 0.14},
    ),
    (
        "real_video_alexa35_optics",
        "real_video_cinema",
        {"lighting_atmosphere_optics": 0.26, "bg_fg_composition_optics": 0.22, "organic_motion_anti_robotic": 0.18, "material_micro_fidelity": 0.16},
    ),
    (
        "moody_volumetric_atmosphere",
        "creative_explorer_flexible",
        {"lighting_atmosphere_optics": 0.28, "bg_fg_composition_optics": 0.22, "material_micro_fidelity": 0.16, "fractal_complexity": 0.12},
    ),
    (
        "hyperreal_material_wet_glints",
        "unreal_engine_hyperreal",
        {"material_micro_fidelity": 0.28, "fractal_complexity": 0.20, "lighting_atmosphere_optics": 0.18, "geometric_density": 0.16},
    ),
    (
        "living_organic_motion_priority",
        "hyperreal_digital_human",
        {"organic_motion_anti_robotic": 0.28, "material_micro_fidelity": 0.22, "bg_fg_composition_optics": 0.16, "lighting_atmosphere_optics": 0.14},
    ),
    (
        "realtime_60fps_clean_stability",
        "realtime_webgpu_interactive",
        {"bg_fg_composition_optics": 0.22, "material_micro_fidelity": 0.20, "geometric_density": 0.18, "lighting_atmosphere_optics": 0.16},
    ),
]


def _vec_to_params(vec: List[float], tonemapper: str = "ACES 2.0", extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = dict(extra or {})
    out["tonemapper"] = tonemapper
    for val, (k, lo, hi, is_int) in zip(vec, PARAM_SPECS):
        clamped = max(0.0, min(1.0, val))
        scaled = lo + clamped * (hi - lo)
        out[k] = int(round(scaled)) if is_int else round(scaled, 3)
    return out


def _params_to_vec(params: Dict[str, Any]) -> List[float]:
    vec = []
    for k, lo, hi, _ in PARAM_SPECS:
        v = float(params.get(k, (lo + hi) * 0.5))
        vec.append(max(0.0, min(1.0, (v - lo) / max(hi - lo, 1e-6))))
    return vec


def _vec_dist(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))


class AdaptiveNeuralController:
    """Online surrogate MLP + sample-weight-diverse evolutionary optimizer."""

    def __init__(self, scope: str, seed: int = 2026, profile: Optional[str] = None) -> None:
        self.scope = scope
        self.profile = resolve_scoring_profile(profile, scope=scope)
        self.rng = random.Random(seed)
        self.surrogate = DynamicNeuralFieldMLP(
            name=f"surrogate_controller_scope_{scope}",
            raw_in_dim=len(PARAM_SPECS),
            hidden_dims=[16, 12],
            out_dim=2,
            fourier_bands=1,
            first_omega=2.0,
            hidden_omega=1.2,
            seed=seed,
            output_channels=["overall_norm", "min_dim_norm"],
        )
        self.surrogate.insert_residual_sublayer(0, f"scope_{scope}_preference_adapter", activation="tanh", residual_scale=0.25)

    def optimize_variations(
        self,
        base_params: Dict[str, Any],
        prompt_text: str,
        negative_prompt: str,
        n_variations: int = 5,
        generations: int = 6,
        pop_size: int = 18,
        require_character_motion: bool = False,
        profile: Optional[str] = None,
        sample_weights: Optional[Dict[str, float]] = None,
        allowances: Optional[Dict[str, float]] = None,
        diverse_weight_sampling: bool = True,
    ) -> Dict[str, Any]:
        """
        Evolves parameter sets using the profile-weighted FidelityCritic + online MLP surrogate,
        sampling distinct sample-weight lenses so returned variations are genuinely different
        (Hyper-Real UE5, Real-Video Cinema, Moody Volumetrics, Wet Micro-Detail, etc.).
        """
        active_profile = resolve_scoring_profile(profile or self.profile, scope=self.scope)
        base_vec = _params_to_vec(base_params)
        extra_meta = {k: v for k, v in base_params.items() if k not in {s[0] for s in PARAM_SPECS} and k != "tonemapper"}

        archive: List[Tuple[List[float], str, str, str, Dict[str, float], FidelityReport]] = []
        train_data: List[Tuple[List[float], List[float]]] = []

        candidates: List[Tuple[List[float], str, str, str, Dict[str, float]]] = [
            (base_vec, str(base_params.get("tonemapper", "ACES 2.0")), "baseline_default", active_profile, dict(sample_weights or {}))
        ]
        for i in range(pop_size - 1):
            spread = 0.28 if i < pop_size // 2 else 0.62
            v = [max(0.0, min(1.0, b + self.rng.uniform(-spread, spread))) for b in base_vec]
            tm = TONEMAPPERS[i % len(TONEMAPPERS)]
            if diverse_weight_sampling and not sample_weights:
                lens_name, lens_prof, lens_w = SAMPLE_WEIGHT_LENSES[i % len(SAMPLE_WEIGHT_LENSES)]
                # Keep VTuber character profile respected when scope == 11 unless exploring
                use_prof = active_profile if (self.scope == "11" and i % 3 == 0) else lens_prof
                candidates.append((v, tm, lens_name, use_prof, dict(lens_w)))
            else:
                candidates.append((v, tm, "custom_weighted", active_profile, dict(sample_weights or {})))

        gen_trace = []
        for gen in range(generations):
            scored = []
            for v, tm, lens_name, use_prof, use_w in candidates:
                p = _vec_to_params(v, tm, extra=extra_meta)
                nov_d = min((_vec_dist(v, av) for av, _, _, _, _, _ in archive[-24:]), default=0.22)
                rep = evaluate_config_fidelity(
                    p,
                    prompt_text=prompt_text,
                    negative_prompt=negative_prompt,
                    scope=self.scope,
                    require_character_motion=require_character_motion,
                    profile=use_prof,
                    sample_weights=use_w or None,
                    allowances=allowances,
                    novelty_distance=nov_d,
                )
                scored.append((v, tm, lens_name, use_prof, use_w, rep))
                archive.append((v, tm, lens_name, use_prof, use_w, rep))
                min_dim = min(rep.dimension_scores.values())
                train_data.append((v, [rep.overall_score / 100.0, min_dim / 100.0]))

            mae = 0.0
            for _ in range(3):
                mae = self.surrogate.train_epoch(train_data, lr=0.01, batch_size=16)

            scored.sort(key=lambda x: (x[5].passed, x[5].overall_score), reverse=True)
            best_gen = scored[0][5].overall_score
            pass_rate = sum(1 for x in scored if x[5].passed) / max(len(scored), 1)
            gen_trace.append({
                "generation": gen + 1,
                "best_score": round(best_gen, 2),
                "pass_rate": round(pass_rate, 2),
                "surrogate_mae": round(mae, 4),
            })

            elites = [x for x in scored[: max(5, pop_size // 3)]]
            proposal_pool: List[Tuple[List[float], str, str, str, Dict[str, float], float]] = []
            for k in range(pop_size * 3):
                parent_v, parent_tm, parent_lens, parent_prof, parent_w, _ = self.rng.choice(elites)
                sigma = 0.14 if k % 2 == 0 else 0.24
                child_v = [max(0.0, min(1.0, x + self.rng.gauss(0.0, sigma))) for x in parent_v]
                child_tm = parent_tm if self.rng.random() < 0.65 else self.rng.choice(TONEMAPPERS)
                if diverse_weight_sampling and not sample_weights and self.rng.random() < 0.45:
                    lens_name, lens_prof, lens_w = self.rng.choice(SAMPLE_WEIGHT_LENSES)
                    c_lens, c_prof, c_w = lens_name, lens_prof, dict(lens_w)
                else:
                    c_lens, c_prof, c_w = parent_lens, parent_prof, dict(parent_w)

                pred_overall, pred_min = self.surrogate.forward(child_v)
                novelty = min(_vec_dist(child_v, ev[0]) for ev in elites)
                # Higher novelty weighting so diverse valid interpretations thrive!
                acq = 0.58 * pred_overall + 0.22 * pred_min + 0.20 * novelty
                proposal_pool.append((child_v, child_tm, c_lens, c_prof, c_w, acq))

            proposal_pool.sort(key=lambda x: x[5], reverse=True)
            candidates = [(v, tm, ln, pr, pw) for v, tm, ln, pr, pw, _ in proposal_pool[:pop_size]]

        passing = [x for x in archive if x[5].passed]
        pool = passing if len(passing) >= n_variations else sorted(archive, key=lambda x: x[5].overall_score, reverse=True)
        pool.sort(key=lambda x: x[5].overall_score, reverse=True)

        selected: List[Tuple[List[float], str, str, str, Dict[str, float], FidelityReport]] = []
        used_lenses = set()
        if pool:
            selected.append(pool[0])
            used_lenses.add(pool[0][2])
        while len(selected) < min(n_variations, len(pool)):
            best_cand = None
            best_val = -1e9
            for cand in pool[:100]:
                v, tm, ln, pr, pw, rep = cand
                min_d = min(_vec_dist(v, sv[0]) for sv in selected)
                if min_d < 0.08:
                    continue
                lens_bonus = 0.14 if ln not in used_lenses else 0.0
                val = (rep.overall_score / 100.0) * 0.56 + min_d * 0.30 + lens_bonus
                if val > best_val:
                    best_val = val
                    best_cand = cand
            if best_cand is None:
                break
            selected.append(best_cand)
            used_lenses.add(best_cand[2])

        variations_out = []
        for idx, (v, tm, ln, pr, pw, rep) in enumerate(selected, 1):
            variations_out.append({
                "variation_id": f"VAR-{self.scope}-{idx:02d}",
                "weight_lens": ln,
                "scoring_profile": pr,
                "params": _vec_to_params(v, tm, extra=extra_meta),
                "fidelity": rep.to_dict(),
            })

        return {
            "scope": self.scope,
            "default_profile": active_profile,
            "surrogate_params": self.surrogate.total_params(),
            "evaluations_total": len(archive),
            "passing_rate_total": round(len(passing) / max(len(archive), 1), 3),
            "distinct_weight_lenses_used": sorted({v["weight_lens"] for v in variations_out}),
            "generation_trace": gen_trace,
            "selected_variations": variations_out,
        }


if __name__ == "__main__":
    ctrl = AdaptiveNeuralController(scope="06", seed=42, profile="real_video_cinema")
    res = ctrl.optimize_variations(
        base_params={
            "fractal_octaves": 8, "domain_warp_strength": 0.55, "micro_detail_frequency": 18.0,
            "subdivision_level": 4, "pom_steps": 48, "displacement_strength": 0.35,
            "silhouette_continuity_g2": 0.94, "secondary_physics_layers": 4,
            "micro_motion_richness": 0.85, "facial_blendshape_count": 0,
            "material_sublayers": 6, "subsurface_scatter_weight": 0.42,
            "specular_aa_strength": 0.90, "volumetric_samples": 64, "gi_bounces": 3,
            "tonemapper": "ARRI LogC4 Film",
            "bg_noise_control": "optical_bokeh_separation",
            "fg_noise_control": "soft_near_bokeh_petals_rain",
        },
        prompt_text="Real-video 35mm anamorphic ARRI Alexa wet highway storm, Unreal Engine 5.5 Nanite & Lumen, Hillaire sunset sky, Nubis clouds, FFT ocean caustics, handheld optical bokeh separation, ACES 2.0",
        negative_prompt="low-poly, blocky, robotic, stiff pose, flat shaded, plastic skin, single-octave noise",
        n_variations=5,
        generations=4,
        pop_size=14,
        diverse_weight_sampling=True,
    )
    for v in res["selected_variations"]:
        f = v["fidelity"]
        print(f"  {v['variation_id']} [{v['weight_lens']:30s}] profile={v['scoring_profile']:26s} grade={f['grade']:22s} score={f['overall_score']:5.1f} (nov+{f['novelty_bonus']:.1f}) tm={v['params']['tonemapper']}")
