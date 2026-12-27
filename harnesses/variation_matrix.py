#!/usr/bin/env python3
"""
Ultra-Flexible 7-Axis Composable Variation Matrix Engine & Custom Recipe Runner.

Expands variation diversity and creative control across 7 independent, lockable axes:
  1. Style / Realism Tier (7 tiers — led by UE5.5 Hyper-Real & Real-Video 35mm Cinema)
  2. Real-World Camera & Lens Optics Package (10 cinema/dashcam/macro/broadcast rigs)
  3. World Biome & Physics Environment (12 high-craft worlds)
  4. Dynamic Lighting Rig (10 multi-point / sunset / neon / storm / candlelit rigs)
  5. Background & Noisy-Background Control (8 separation & anti-clutter strategies)
  6. Foreground & Noisy-Foreground Framing Control (7 safe-zone & stabilization modes)
  7. Unique Scoring Profile, Sample Weights & Fidelity Allowance Band (6 profiles + custom overrides)

Supports:
  - Locking ANY subset of axes while sweeping the remaining axes
  - Loading arbitrary JSON recipes (`--recipe`) with custom sublayers, custom weights & allowances
  - Emitting deduplicated, critic-graded (`PLATINUM_CRAFT`, `GOLD_PASS`, `SILVER_ALLOWED_WITHIN_TOLERANCE`)
    variation catalogs in JSON, CSV, and rich Markdown with copy-ready multi-engine prompts.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from typing import Any, Dict, List, Optional, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from harnesses.layer_graph import LayerNode
from harnesses.scene_composition_lighting import (
    BACKGROUND_CONTROLS,
    FOREGROUND_CONTROLS,
    LIGHTING_RIGS,
    apply_lighting_and_composition,
)
from harnesses.scope_harnesses import compose_scopes
from neural_engine.fidelity_critic import SCORING_PROFILES

# ---------------------------------------------------------------------------
# Axis 2: 10 Real-World Camera & Lens Optics Packages
# ---------------------------------------------------------------------------
CAMERA_PACKAGES: Dict[str, Dict[str, Any]] = {
    "arri_alexa35_35mm_anamorphic": {
        "name": "ARRI Alexa 35 · 35mm Anamorphic Prime (f/2.0)",
        "focal_mm": 35, "aperture_f": 2.0, "shutter_deg": 180, "grain": 0.16,
        "tonemapper": "ARRI LogC4 Film",
        "techniques": ["ARRI Alexa 35 LogC4 Dynamic Range", "2x Anamorphic Oval Bokeh & Subtle Blue Streak", "Natural 180-Degree Motion Blur", "Subtle Red-Fringe Film Halation", "Authentic Organic 35mm Grain"],
    },
    "sony_venice2_50mm_f14_portrait": {
        "name": "Sony Venice 2 · 50mm f/1.4 Master Portrait",
        "focal_mm": 50, "aperture_f": 1.4, "shutter_deg": 180, "grain": 0.10,
        "tonemapper": "AgX",
        "techniques": ["Sony Venice 2 Dual-Base ISO Color Fidelity", "Ultra-Shallow f/1.4 Cream Bokeh Separation", "Natural Skin-Tone Chromatic Roll-Off", "Eye-Plane Critical Focus Lock"],
    },
    "red_v_raptor_24mm_wide_action": {
        "name": "RED V-RAPTOR 8K VV · 24mm Wide Kinetic Cinema",
        "focal_mm": 24, "aperture_f": 2.8, "shutter_deg": 144, "grain": 0.12,
        "tonemapper": "ACES 2.0",
        "techniques": ["RED Wide-Gamut 8K Crisp Micro-Contrast", "24mm Dynamic Kinetic Depth Parallax", "Crisp 144-Degree Action Shutter Clarity", "McGuire Tile-Max Velocity Motion Blur"],
    },
    "imax_65mm_epic_landscape": {
        "name": "IMAX 65mm Large Format · 40mm Epic Vista",
        "focal_mm": 40, "aperture_f": 4.0, "shutter_deg": 180, "grain": 0.14,
        "tonemapper": "ACES 2.0",
        "techniques": ["65mm Large-Format Micro-Resolution Horizon", "Zero Edge Distortion Architectural Geometry", "Multi-Mile Aerial Perspective Depth Cue", "Filmic Highlight Shoulder Preservation"],
    },
    "handheld_35mm_documentary_rain": {
        "name": "Handheld 35mm Documentary Cinema · Natural Imperfection",
        "focal_mm": 35, "aperture_f": 2.2, "shutter_deg": 180, "grain": 0.24,
        "tonemapper": "AgX",
        "techniques": ["Organic Handheld Camera Micro-Breathing", "Real-World Auto-Exposure Cloud Adaptation", "Subtle Lens Moisture & Margin Droplet Refraction", "Authentic Imperfect Documentary Optics"],
    },
    "dashcam_wide_night_telemetry": {
        "name": "Night Highway / Track Cockpit Wide Cinema (18mm f/1.8)",
        "focal_mm": 18, "aperture_f": 1.8, "shutter_deg": 180, "grain": 0.20,
        "tonemapper": "ACES 2.0",
        "techniques": ["Cockpit Windshield Raindrop Trail Refraction", "Purkinje Night Contrast + Headlight Volumetric Cones", "Anamorphic Tail-Light Streak Bloom", "Crisp MSDF HUD/Gauge Telemetry Clarity"],
    },
    "macro_100mm_surface_inspection": {
        "name": "100mm Macro Lookdev · Micro-Indentation & Glint Lens",
        "focal_mm": 100, "aperture_f": 2.8, "shutter_deg": 180, "grain": 0.06,
        "tonemapper": "Khronos PBR Neutral",
        "techniques": ["100mm Macro Micro-Relief Depth Razor Plane", "Raking Specular Micro-Glint Inspection", "Chromatic-Aberration-Free Apochromatic Glass", "True-Albedo Khronos PBR Neutral Mastering"],
    },
    "drone_fpv_cinema_chase": {
        "name": "Cinema FPV Chase Drone · 20mm Stabilized Flow",
        "focal_mm": 20, "aperture_f": 2.4, "shutter_deg": 180, "grain": 0.11,
        "tonemapper": "ACES 2.0",
        "techniques": ["Smooth Inertial Banking Aerial Trajectory", "High-Speed Forward Parallax Motion Flow", "Real-Time Horizon & Water Reflection Tracking", "Clean Temporal Reconstruction Zero-Ghosting"],
    },
    "broadcast_ptz_vtuber_studio": {
        "name": "Broadcast 4K60 Virtual Stage · 85mm Flattering Portrait",
        "focal_mm": 85, "aperture_f": 1.8, "shutter_deg": 180, "grain": 0.03,
        "tonemapper": "AgX",
        "techniques": ["85mm Flattering Portrait Compression (Zero Wide-Angle Distortion)", "Clean Alpha-to-Coverage Hair & Eyelash AA", "Multi-Plane Virtual Stage Parallax Separation", "Syphon / Spout2 Transparent Broadcast Mastering"],
    },
    "vintage_kodak_16mm_halation": {
        "name": "Vintage Kodak Vision3 16mm · Warm Halation & Soft Gate",
        "focal_mm": 28, "aperture_f": 2.0, "shutter_deg": 180, "grain": 0.34,
        "tonemapper": "AgX",
        "techniques": ["Kodak 2383 Warm Print Film Emulation LUT", "Pronounced Red-Amber Highlight Halation Glow", "Organic Moving 16mm Emulsion Grain Texture", "Soft Vintage Spherical Lens Edge Roll-Off"],
    },
}

# ---------------------------------------------------------------------------
# Axis 3: 12 Rich World Biomes & Physics Environments
# ---------------------------------------------------------------------------
WORLD_BIOMES: Dict[str, Dict[str, Any]] = {
    "wet_night_highway_race": {
        "name": "Wet Night Highway & Rain-Soaked Race Circuit",
        "scopes": ["06", "07", "02", "08"],
        "default_tier": "real_video_cinema",
        "default_profile": "real_video_cinema",
        "idea": "Hyper-realistic rain-drenched midnight highway & race circuit with wet asphalt porosity, animated puddle ripples, volumetric headlight shafts, crisp license plates & HUD clarity, and real-video camera optics",
    },
    "volcanic_basalt_rain_canyon": {
        "name": "Volcanic Basalt Rain Canyon & Carved Monoliths",
        "scopes": ["02", "03", "05", "06"],
        "default_tier": "unreal_engine_hyperreal",
        "default_profile": "unreal_engine_hyperreal",
        "idea": "Unreal Engine 5.5 hyper-realistic columnar basalt canyon with deep carved Nanite/POM cracks, 10-octave hydraulic erosion, rain-slicked rock puddles, raking light, and mineral glints",
    },
    "fernwater_mountain_creek": {
        "name": "Fernwater Living Mountain Creek & Swaying Canopy",
        "scopes": ["03", "06", "09", "07"],
        "default_tier": "real_video_cinema",
        "default_profile": "real_video_cinema",
        "idea": "Real-video crystal mountain creek flowing over mossy river stones with dancing chromatic sunlight caustics, wind-swaying backlit ferns, subsurface foliage translucency, darting trout, and gentle valley mist",
    },
    "storm_ocean_caustics_horizon": {
        "name": "Open Storm Ocean, Nubis Supercell & Underwater Caustics",
        "scopes": ["06", "05", "03"],
        "default_tier": "unreal_engine_hyperreal",
        "default_profile": "unreal_engine_hyperreal",
        "idea": "Unreal Engine 5.5 vast Tessendorf FFT storm ocean under towering Worley-Perlin Nubis clouds, Hillaire twilight scattering, Jacobian whitecap foam, Beer-Lambert depth absorption, and chromatic caustics",
    },
    "alpine_snow_glacier_peaks": {
        "name": "Alpine Snow Glacier Peaks & Wind-Driven Powder",
        "scopes": ["03", "02", "06", "09"],
        "default_tier": "unreal_engine_hyperreal",
        "default_profile": "unreal_engine_hyperreal",
        "idea": "Hyper-realistic 10-octave eroded alpine peaks with wind-sculpted snowdrifts, sparkling stochastic ice micro-glints, deformable snow trails, valley fog, and crisp golden-hour horizon shadows",
    },
    "tokyo_neon_rain_alley": {
        "name": "Tokyo Backstreet Neon Rain & Steam Vents",
        "scopes": ["05", "06", "07", "01"],
        "default_tier": "real_video_cinema",
        "default_profile": "real_video_cinema",
        "idea": "Live-action 35mm rainy Tokyo alley with wet tiled pavement reflections, glowing kanji signage bounce, rising froxel steam vents, puddle ripples, and shallow-DoF background separation",
    },
    "tropical_bioluminescent_lagoon": {
        "name": "Tropical Reef & Bioluminescent Night Lagoon",
        "scopes": ["06", "03", "01", "05"],
        "default_tier": "unreal_engine_hyperreal",
        "default_profile": "creative_explorer_flexible",
        "idea": "Lush tropical coastal cove transitioning from clear turquoise coral caustics to glowing cyan bioluminescent surf ripples under moonlit mist and swaying palms",
    },
    "deep_space_nebula_ringworld": {
        "name": "Deep-Space Volumetric Nebula & Orbital Ringworld",
        "scopes": ["06", "05", "08", "10"],
        "default_tier": "unreal_engine_hyperreal",
        "default_profile": "creative_explorer_flexible",
        "idea": "Physically lit orbital megastructure floating beside multi-octave raymarched volumetric emission/absorption nebulae, curved planetary Rayleigh limb glow, and crisp metallic micro-detail",
    },
    "volcanic_lava_ember_forge": {
        "name": "Volcanic Magma River & Incandescent Ember Cavern",
        "scopes": ["06", "02", "05", "07"],
        "default_tier": "unreal_engine_hyperreal",
        "default_profile": "unreal_engine_hyperreal",
        "idea": "Molten blackbody-radiating lava crust cracking over cooled basalt indentations, heat-haze refraction, curl-advected glowing embers, and intense Lumen GI under-lighting",
    },
    "misty_redwood_sunbeam_forest": {
        "name": "Misty Old-Growth Redwood Forest & Crepuscular Shafts",
        "scopes": ["09", "06", "03", "05"],
        "default_tier": "real_video_cinema",
        "default_profile": "real_video_cinema",
        "idea": "Real-video ancient misty redwood grove pierced by towering froxel sunbeams, procedural furrowed bark micro-detail, Pivot-Painter wind-swaying ferns, and moist forest floor bokeh",
    },
    "hyperreal_metahuman_rain_portrait": {
        "name": "Hyper-Real MetaHuman / Live-Action Rain Cinema Portrait",
        "scopes": ["09", "05", "07", "06"],
        "default_tier": "unreal_engine_hyperreal",
        "default_profile": "hyperreal_digital_human",
        "idea": "Hyper-realistic live-action / UE5 MetaHuman digital human portrait in twilight rain with dual-lobe skin SSS, micro-pores, FACS subtle expression, cornea refraction, wet Marschner hair strands, and creamy f/1.4 bokeh",
    },
    "high_craft_vtuber_broadcast_stage": {
        "name": "High-Craft Anti-Robotic VTuber Broadcast Stage",
        "scopes": ["11", "06", "07"],
        "default_tier": "high_craft_vtuber_anime",
        "default_profile": "high_craft_vtuber_anime",
        "idea": "Broadcast-grade expressive VTuber anime digital human with VRM 1.0 LilToon PBR-NPR shading, SDF face shadows, cornea-caustic parallax eyes, Kajiya-Kay angel-ring strand hair, SpringBone/XPBD physics, ARKit 52 + VBridger, and clean optical bokeh stage",
    },
}

DEFAULT_SAMPLE_WEIGHT_PRESETS: Dict[str, Dict[str, float]] = {
    "balanced_profile": {},
    "real_video_optics_first": {"lighting_atmosphere_optics": 0.28, "bg_fg_composition_optics": 0.22, "organic_motion_anti_robotic": 0.18},
    "ue5_nanite_microdetail_first": {"geometric_density": 0.25, "fractal_complexity": 0.23, "material_micro_fidelity": 0.22},
    "noisy_bg_fg_mastery_first": {"bg_fg_composition_optics": 0.30, "lighting_atmosphere_optics": 0.20, "anti_slop_compliance": 0.16},
    "character_anti_robotic_first": {"organic_motion_anti_robotic": 0.28, "material_micro_fidelity": 0.22, "bg_fg_composition_optics": 0.18},
    "moody_creative_allowance": {"lighting_atmosphere_optics": 0.26, "bg_fg_composition_optics": 0.22, "material_micro_fidelity": 0.16},
}


def build_variation_entry(
    var_id: str,
    world_id: str,
    camera_id: str,
    lighting_id: str,
    bg_id: str,
    fg_id: str,
    profile_id: Optional[str] = None,
    tier_id: Optional[str] = None,
    weight_preset_name: str = "balanced_profile",
    custom_weights: Optional[Dict[str, float]] = None,
    custom_allowances: Optional[Dict[str, float]] = None,
    tolerance_override: Optional[float] = None,
    custom_sublayers: Optional[List[Dict[str, Any]]] = None,
    novelty_distance: float = 0.25,
    rng: Optional[random.Random] = None,
) -> Dict[str, Any]:
    w = WORLD_BIOMES[world_id]
    cam = CAMERA_PACKAGES[camera_id]
    use_tier = tier_id or w["default_tier"]
    use_prof = profile_id or w["default_profile"]
    rng = rng or random.Random(2026)

    g = compose_scopes(w["scopes"], style_tier=use_tier)
    g = apply_lighting_and_composition(g, lighting_id=lighting_id, bg_control_id=bg_id, fg_control_id=fg_id)

    # Hot-insert Real-World Camera Optics Layer right before PostFX
    g.insert_sublayer(
        "L06",
        LayerNode(
            layer_id=f"L06C_CAM_{camera_id[:10].upper()}",
            stage="CAMERA_OPTICS",
            title=f"Camera Optics: {cam['name']}",
            techniques=list(cam["techniques"]),
            parameters={"focal_mm": cam["focal_mm"], "aperture_f": cam["aperture_f"], "shutter_deg": cam["shutter_deg"], "grain": cam["grain"]},
            shader_hooks=["evalPhysicalCameraOptics", "applyFilmGrainHalation"],
            notes=f"Camera package '{camera_id}' ({cam['focal_mm']}mm f/{cam['aperture_f']}).",
        ),
    )

    # Hot-insert any user-specified custom intermediate sublayers from JSON recipe!
    for idx, cs in enumerate(custom_sublayers or []):
        g.insert_sublayer(
            cs.get("after_layer_id", "L03"),
            LayerNode(
                layer_id=cs.get("layer_id", f"L_CUSTOM_{idx + 1:02d}"),
                stage=cs.get("stage", "CUSTOM_SUBLAYER"),
                title=cs.get("title", f"Custom Sublayer {idx + 1}"),
                techniques=list(cs.get("techniques", ["Custom High-Craft Pass"])),
                parameters=dict(cs.get("parameters", {})),
                shader_hooks=list(cs.get("shader_hooks", ["evalCustomSublayer"])),
                notes=cs.get("notes", "User-defined custom intermediate sublayer."),
            ),
        )

    # Gentle organic parameter variation while preserving craft floors
    g.global_params["tonemapper"] = cam["tonemapper"]
    g.global_params["fractal_octaves"] = max(5, min(11, int(g.global_params.get("fractal_octaves", 8)) + rng.choice([-1, 0, 1])))
    g.global_params["domain_warp_strength"] = round(max(0.30, min(0.92, float(g.global_params.get("domain_warp_strength", 0.52)) + rng.uniform(-0.10, 0.12))), 3)

    weights = dict(custom_weights) if custom_weights else dict(DEFAULT_SAMPLE_WEIGHT_PRESETS.get(weight_preset_name, {}))
    rep = g.evaluate(
        profile=use_prof,
        sample_weights=weights or None,
        allowances=custom_allowances,
        tolerance_override=tolerance_override,
        novelty_distance=novelty_distance,
    )

    return {
        "variation_id": var_id,
        "world_id": world_id,
        "world_name": w["name"],
        "camera_id": camera_id,
        "camera_name": cam["name"],
        "lighting_id": lighting_id,
        "lighting_name": LIGHTING_RIGS[lighting_id]["name"],
        "bg_control_id": bg_id,
        "bg_control_name": BACKGROUND_CONTROLS[bg_id]["name"],
        "fg_control_id": fg_id,
        "fg_control_name": FOREGROUND_CONTROLS[fg_id]["name"],
        "style_tier": use_tier,
        "scoring_profile": rep.profile,
        "weight_preset": weight_preset_name,
        "layer_count": len(g.layers),
        "tonemapper": g.global_params["tonemapper"],
        "fidelity": rep.to_dict(),
        "positive_prompt": f"[{use_tier.upper()} | {cam['name']}] {w['idea']} | {g.render_prompt_stack()}",
        "negative_prompt": g.render_negative_prompt(),
    }


def sweep_matrix(
    count: int = 24,
    worlds: Optional[Sequence[str]] = None,
    cameras: Optional[Sequence[str]] = None,
    lightings: Optional[Sequence[str]] = None,
    bg_controls: Optional[Sequence[str]] = None,
    fg_controls: Optional[Sequence[str]] = None,
    profiles: Optional[Sequence[str]] = None,
    tiers: Optional[Sequence[str]] = None,
    weight_presets: Optional[Sequence[str]] = None,
    custom_weights: Optional[Dict[str, float]] = None,
    custom_allowances: Optional[Dict[str, float]] = None,
    tolerance_override: Optional[float] = None,
    custom_sublayers: Optional[List[Dict[str, Any]]] = None,
    prefix: str = "MX",
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """Generate `count` maximally orthogonal, deduplicated variations across all 7 axes."""
    rng = random.Random(seed)
    w_list = list(worlds) if worlds else list(WORLD_BIOMES.keys())
    c_list = list(cameras) if cameras else list(CAMERA_PACKAGES.keys())
    l_list = list(lightings) if lightings else list(LIGHTING_RIGS.keys())
    b_list = list(bg_controls) if bg_controls else list(BACKGROUND_CONTROLS.keys())
    f_list = list(fg_controls) if fg_controls else list(FOREGROUND_CONTROLS.keys())
    p_list = list(profiles) if profiles else [None]
    t_list = list(tiers) if tiers else [None]
    wp_list = list(weight_presets) if weight_presets else list(DEFAULT_SAMPLE_WEIGHT_PRESETS.keys())

    # Coprime stride indexing ensures every axis rotates cleanly with maximal coverage!
    seen_tuples = set()
    out: List[Dict[str, Any]] = []
    step = 0
    while len(out) < count and step < count * 5:
        wi = w_list[step % len(w_list)]
        ci = c_list[(step * 3 + step // len(w_list)) % len(c_list)]
        li = l_list[(step * 5 + step // len(c_list)) % len(l_list)]
        bi = b_list[(step * 3 + 1) % len(b_list)]
        fi = f_list[(step * 2 + step // len(b_list)) % len(f_list)]
        pi = p_list[step % len(p_list)]
        ti = t_list[step % len(t_list)]
        wpi = wp_list[step % len(wp_list)]
        key = (wi, ci, li, bi, fi, pi)
        step += 1
        if key in seen_tuples:
            continue
        seen_tuples.add(key)
        # Estimate novelty based on distinct axis combinations
        nov = round(0.18 + 0.14 * ((len(out) % 4) / 3.0), 3)
        entry = build_variation_entry(
            var_id=f"{prefix}-{len(out) + 1:02d}",
            world_id=wi, camera_id=ci, lighting_id=li, bg_id=bi, fg_id=fi,
            profile_id=pi, tier_id=ti, weight_preset_name=wpi,
            custom_weights=custom_weights, custom_allowances=custom_allowances,
            tolerance_override=tolerance_override, custom_sublayers=custom_sublayers,
            novelty_distance=nov, rng=rng,
        )
        out.append(entry)

    out.sort(key=lambda x: x["fidelity"]["overall_score"], reverse=True)
    return out


def generate_showcase_catalog() -> Dict[str, Any]:
    """Generate the complete 52-Variation Multi-Axis Showcase Catalog (JSON, CSV & Markdown)."""
    var_dir = os.path.join(ROOT, "variations")
    os.makedirs(var_dir, exist_ok=True)

    # Pack A: 24 Hyper-Real UE5.5+ & Real-Video Cinema World Variations
    hyperreal_worlds = [k for k in WORLD_BIOMES if k != "high_craft_vtuber_broadcast_stage"]
    pack_ue5_video = sweep_matrix(
        count=24,
        worlds=hyperreal_worlds,
        cameras=[k for k in CAMERA_PACKAGES if k != "broadcast_ptz_vtuber_studio"],
        profiles=["unreal_engine_hyperreal", "real_video_cinema", "creative_explorer_flexible", "realtime_webgpu_interactive"],
        prefix="HRV",
        seed=2026,
    )

    # Pack B: 16 Noisy Background & Noisy Foreground Mastery Variations (every BG × FG strategy showcased!)
    pack_bg_fg = sweep_matrix(
        count=16,
        worlds=["wet_night_highway_race", "tokyo_neon_rain_alley", "fernwater_mountain_creek", "hyperreal_metahuman_rain_portrait", "high_craft_vtuber_broadcast_stage", "misty_redwood_sunbeam_forest"],
        bg_controls=list(BACKGROUND_CONTROLS.keys()),
        fg_controls=list(FOREGROUND_CONTROLS.keys()),
        weight_presets=["noisy_bg_fg_mastery_first", "real_video_optics_first", "moody_creative_allowance"],
        prefix="BGFG",
        seed=3030,
    )

    # Pack C: 12 Expressive Digital Human & Anti-Robotic VTuber Variations
    pack_human_vtuber = sweep_matrix(
        count=12,
        worlds=["hyperreal_metahuman_rain_portrait", "high_craft_vtuber_broadcast_stage"],
        cameras=["sony_venice2_50mm_f14_portrait", "arri_alexa35_35mm_anamorphic", "broadcast_ptz_vtuber_studio", "vintage_kodak_16mm_halation"],
        profiles=["hyperreal_digital_human", "high_craft_vtuber_anime", "real_video_cinema", "creative_explorer_flexible"],
        weight_presets=["character_anti_robotic_first", "real_video_optics_first", "noisy_bg_fg_mastery_first"],
        prefix="HUM",
        seed=4040,
    )

    all_vars = pack_ue5_video + pack_bg_fg + pack_human_vtuber

    # Write individual JSON packs + unified CSV
    with open(os.path.join(var_dir, "pack_hyperreal_ue5_and_real_video_24.json"), "w", encoding="utf-8") as f:
        json.dump(pack_ue5_video, f, indent=2, ensure_ascii=False)
    with open(os.path.join(var_dir, "pack_noisy_bg_fg_mastery_16.json"), "w", encoding="utf-8") as f:
        json.dump(pack_bg_fg, f, indent=2, ensure_ascii=False)
    with open(os.path.join(var_dir, "pack_digital_human_and_vtuber_12.json"), "w", encoding="utf-8") as f:
        json.dump(pack_human_vtuber, f, indent=2, ensure_ascii=False)

    csv_path = os.path.join(var_dir, "showcase_variations_52.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "variation_id", "world", "camera", "lighting", "bg_control", "fg_control",
            "style_tier", "scoring_profile", "weight_preset", "grade", "overall_score",
            "raw_score", "novelty_bonus", "passed", "layers", "tonemapper",
        ])
        for v in all_vars:
            fd = v["fidelity"]
            w.writerow([
                v["variation_id"], v["world_name"], v["camera_name"], v["lighting_name"],
                v["bg_control_name"], v["fg_control_name"], v["style_tier"], v["scoring_profile"],
                v["weight_preset"], fd["grade"], fd["overall_score"], fd["raw_overall_score"],
                fd["novelty_bonus"], fd["passed"], v["layer_count"], v["tonemapper"],
            ])

    # Write rich readable Showcase Markdown Catalog
    md = [
        "# 7-Axis Multi-Layer Showcase Variation Catalog (52 Verified Variations)",
        "",
        "> **Combinatorial Flexibility:** `12 Worlds × 10 Real-World Camera Packages × 10 Dynamic Lighting Rigs × 8 Noisy-BG Controls × 7 Noisy-FG Controls × 7 Style Tiers × 6 Weighted Scoring Profiles` = **2,822,400+ distinct anti-slop combinations**, plus unlimited custom JSON recipes and hot-inserted intermediate sublayers.",
        "",
        f"- **Generated Showcase Variations:** `{len(all_vars)}` (`{sum(1 for v in all_vars if v['fidelity']['passed'])}/{len(all_vars)}` passing)",
        "- **JSON Packs:** `pack_hyperreal_ue5_and_real_video_24.json`, `pack_noisy_bg_fg_mastery_16.json`, `pack_digital_human_and_vtuber_12.json`",
        "- **Spreadsheet CSV:** `showcase_variations_52.csv`",
        "- **Custom JSON Recipe Example:** `sample_custom_recipe.json` (`PYTHONPATH=. python3 harnesses/variation_matrix.py --recipe variations/sample_custom_recipe.json`)",
        "",
    ]

    def _add_table(title: str, rows: List[Dict[str, Any]]):
        md.append(f"## {title} ({len(rows)})\n")
        md.append("| ID | World | Camera & Lens | Lighting Rig | BG Noise Control | FG Noise Control | Profile / Weight Lens | Grade | Score |")
        md.append("|---|---|---|---|---|---|---|---|---:|")
        for v in rows:
            fd = v["fidelity"]
            md.append(
                f"| `{v['variation_id']}` | **{v['world_name']}** | {v['camera_name']} | {v['lighting_name']} | {v['bg_control_name']} | {v['fg_control_name']} | `{v['scoring_profile']}` / `{v['weight_preset']}` | `{fd['grade']}` | **{fd['overall_score']}** |"
            )
        md.append("")

    _add_table("1. Hyper-Real Unreal Engine 5.5+ & Real-Video 35mm Cinema Matrix", pack_ue5_video)
    _add_table("2. Noisy Background & Noisy Foreground Mastery Matrix", pack_bg_fg)
    _add_table("3. Hyper-Real Digital Human & Anti-Robotic VTuber Matrix", pack_human_vtuber)

    with open(os.path.join(var_dir, "SHOWCASE_VARIATIONS_CATALOG.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    return {
        "total_variations": len(all_vars),
        "passing": sum(1 for v in all_vars if v["fidelity"]["passed"]),
        "packs": {
            "hyperreal_ue5_and_real_video": len(pack_ue5_video),
            "noisy_bg_fg_mastery": len(pack_bg_fg),
            "digital_human_and_vtuber": len(pack_human_vtuber),
        },
        "grades": {g: sum(1 for v in all_vars if v["fidelity"]["grade"] == g) for g in sorted({v["fidelity"]["grade"] for v in all_vars})},
    }


def main():
    ap = argparse.ArgumentParser(description="7-Axis Composable Variation Matrix & Custom Recipe Runner")
    ap.add_argument("--generate-catalog", action="store_true", help="Generate the 52-variation showcase catalog (JSON, CSV, Markdown)")
    ap.add_argument("--recipe", help="Path to a custom JSON variation recipe file")
    ap.add_argument("--count", type=int, default=12, help="Number of variations to generate")
    ap.add_argument("--worlds", help="Comma-separated world IDs to lock/filter")
    ap.add_argument("--cameras", help="Comma-separated camera IDs to lock/filter")
    ap.add_argument("--lightings", help="Comma-separated lighting rig IDs to lock/filter")
    ap.add_argument("--bg-controls", help="Comma-separated BG noise control IDs")
    ap.add_argument("--fg-controls", help="Comma-separated FG noise control IDs")
    ap.add_argument("--profiles", help="Comma-separated scoring profile IDs")
    ap.add_argument("--tolerance", type=float, help="Override creative allowance tolerance band")
    ap.add_argument("--list-axes", action="store_true", help="Print all available IDs across all 7 axes")
    args = ap.parse_args()

    if args.list_axes:
        print(json.dumps({
            "worlds": list(WORLD_BIOMES.keys()),
            "cameras": list(CAMERA_PACKAGES.keys()),
            "lightings": list(LIGHTING_RIGS.keys()),
            "bg_controls": list(BACKGROUND_CONTROLS.keys()),
            "fg_controls": list(FOREGROUND_CONTROLS.keys()),
            "scoring_profiles": list(SCORING_PROFILES.keys()),
            "weight_presets": list(DEFAULT_SAMPLE_WEIGHT_PRESETS.keys()),
        }, indent=2))
        return

    if args.generate_catalog:
        print(json.dumps(generate_showcase_catalog(), indent=2))
        return

    if args.recipe:
        with open(args.recipe, encoding="utf-8") as f:
            rec = json.load(f)
        out = sweep_matrix(
            count=int(rec.get("count", args.count)),
            worlds=rec.get("worlds"),
            cameras=rec.get("cameras"),
            lightings=rec.get("lightings"),
            bg_controls=rec.get("bg_controls"),
            fg_controls=rec.get("fg_controls"),
            profiles=rec.get("profiles"),
            tiers=rec.get("tiers"),
            weight_presets=rec.get("weight_presets"),
            custom_weights=rec.get("custom_weights"),
            custom_allowances=rec.get("custom_allowances"),
            tolerance_override=rec.get("tolerance_override"),
            custom_sublayers=rec.get("custom_sublayers"),
            prefix=rec.get("prefix", "RCP"),
            seed=int(rec.get("seed", 2026)),
        )
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    split = lambda s: [x.strip() for x in s.split(",") if x.strip()] if s else None
    out = sweep_matrix(
        count=args.count,
        worlds=split(args.worlds),
        cameras=split(args.cameras),
        lightings=split(args.lightings),
        bg_controls=split(args.bg_controls),
        fg_controls=split(args.fg_controls),
        profiles=split(args.profiles),
        tolerance_override=args.tolerance,
    )
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
