#!/usr/bin/env python3
"""
Dynamic Multi-Layer Prompt, Synonym, Variation & Multi-Engine Harness Studio.

Unifies:
  - 2,900+ term Lexicon (Domains 01-11, incl. High-Craft VTuber/Anime)
  - Semantic Synonym & Style-Transfer Engine (`engine/synonym_engine.py`)
  - All 11 Insertable-Layer Scope Harnesses (`harnesses/scope_harnesses.py`)
  - Anti-Robotic / Anti-Low-Poly / High-Fractal Fidelity Critic (`neural_engine/fidelity_critic.py`)
  - Online Surrogate MLP Adaptive Parameter Optimizer (`neural_engine/adaptive_controller.py`)

Generates complete multi-engine prompts (Three.js/WebGPU, UE5, Blender, VTuber VRM/Live2D,
ComfyUI/ControlNet, Agent Code Spec), executable Markdown harness procedures, and
surrogate-optimized verified variations.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from harnesses.layer_graph import LayerNode, RenderLayerGraph
from harnesses.scene_composition_lighting import (
    BACKGROUND_CONTROLS,
    FOREGROUND_CONTROLS,
    LIGHTING_RIGS,
    apply_lighting_and_composition,
    generate_lighting_bg_fg_variations,
)
from harnesses.scope_harnesses import build_scope_harness, compose_scopes
from neural_engine.neural_field_mlp import demo_train_high_craft_material_and_vtuber_fields

try:
    from engine.synonym_engine import SynonymEngine
except Exception:
    SynonymEngine = None  # gracefully handled if called before synonym_engine finishes


def build_engine_adapters(graph: RenderLayerGraph, expanded_terms: Sequence[str], user_idea: str) -> Dict[str, str]:
    """Translate a unified high-craft multi-layer RenderLayerGraph into 6 target-engine prompts/specs."""
    techs = graph.active_techniques()
    merged = []
    seen = set()
    for t in list(techs) + list(expanded_terms):
        tl = t.lower()
        if tl not in seen:
            seen.add(tl)
            merged.append(t)

    p = graph.global_params
    neg = graph.render_negative_prompt()
    core_stack = ", ".join(merged[:28])
    extra_stack = ", ".join(merged[28:52])

    return {
        "threejs_webgpu_glsl": (
            f"Build a high-craft WebGL2 / WebGPU Three.js TSL scene for: {user_idea}. "
            f"Enforce subdivision_level>={p.get('subdivision_level', 4)}, fractal_octaves>={p.get('fractal_octaves', 8)}, "
            f"domain_warp={p.get('domain_warp_strength', 0.5)}, pom_steps={p.get('pom_steps', 48)}, "
            f"specular_aa={p.get('specular_aa_strength', 0.9)}, tonemapper={p.get('tonemapper', 'AgX')}. "
            f"Active multi-layer stack: {core_stack}. "
            f"STRICTLY AVOID: {neg}."
        ),
        "unreal_engine_5": (
            f"UE5.5+ Hyper-Real scene architecture for: {user_idea}. "
            f"Use Nanite Displacement/Tessellation, Quixel Megascans Photogrammetry, UE5 Substrate multi-slab BSDF, Lumen Hardware RT GI ({p.get('gi_bounces', 3)} bounces), "
            f"MegaLights Stochastic Direct Lighting, Virtual Shadow Maps, Froxel Volumetric Fog ({p.get('volumetric_samples', 48)} samples), TSR, and {p.get('tonemapper', 'ACES 2.0')}. "
            f"Key techniques: {core_stack}. Reject: {neg}."
        ),
        "real_video_camera_live_action": (
            f"Real-Video Live-Action 35mm Cinema Footage of: {user_idea}. "
            f"Shot on ARRI Alexa 35 (LogC4) / Sony Venice 2 with 35mm anamorphic prime at f/1.8, natural 180-degree shutter motion blur, "
            f"authentic optical depth-of-field background separation, subtle handheld camera breathing, natural imperfect real-world micro-roughness and weathering, "
            f"subtle red-fringe film halation, organic scanned 35mm film grain, focal safe-zone protected foreground atmosphere, and {p.get('tonemapper', 'AgX')} film print color science. "
            f"Active visual cues: {core_stack}. STRICTLY AVOID: {neg}."
        ),
        "blender_cycles_eevee": (
            f"Blender 4.x high-craft lookdev & Geometry Nodes setup for: {user_idea}. "
            f"Use OpenSubdiv Catmull-Clark >= {p.get('subdivision_level', 4)}, OpenPBR / Principled BSDF v2 with {p.get('material_sublayers', 6)} layered sub-nodes "
            f"(SSS={p.get('subsurface_scatter_weight', 0.45)}, anisotropic specular/sheen, micro-normal detail freq={p.get('micro_detail_frequency', 18)}), "
            f"Hair Curves / Cloth XPBD physics, and {p.get('tonemapper', 'AgX')} color management. Techniques: {core_stack}. Avoid: {neg}."
        ),
        "vtuber_vrm_live2d": (
            f"Broadcast-grade expressive VTuber / anime digital-human setup for: {user_idea}. "
            f"Use VRM 1.0 + LilToon/MToon 1.0 PBR-NPR hybrid (or high-density Live2D Cubism ArtMesh + Warp Deformers), "
            f"SDF Face Shadow Map + Proxy Ellipsoid Face Normals (zero harsh polygon nose shadows), "
            f"Cornea-dome parallax iris caustics + tear meniscus + micro-saccades + asymmetric blinks, "
            f"Kajiya-Kay anisotropic angel-ring strand hair with >= {p.get('secondary_physics_layers', 6)} SpringBone/XPBD physics chains, "
            f"ARKit 52 + VBridger ({p.get('facial_blendshape_count', 78)} blendshapes), One-Euro filter smoothing, three-point studio rim lighting, and Syphon/Spout2 alpha output. "
            f"Additional layers: {extra_stack or core_stack}. STRICTLY AVOID: {neg}."
        ),
        "comfyui_controlnet_diffusion": (
            f"POSITIVE: masterpiece high-craft cinematic rendering of {user_idea}, {core_stack}, "
            f"intricate multi-octave organic micro-detail, G2 continuous curved silhouettes, natural secondary motion, "
            f"physically plausible lighting and {p.get('tonemapper', 'AgX')} filmic color science. "
            f"[PIPELINE: DepthPro2 + Marigold Normal ControlNet + Depth-Anchored Temporal Continuity + StableMaterials PBR pass] | "
            f"NEGATIVE: {neg}"
        ),
        "agent_code_harness_spec": json.dumps(
            {
                "objective": user_idea,
                "harness_id": graph.harness_id,
                "scope_id": graph.scope_id,
                "style_tier": graph.style_tier,
                "mandatory_fidelity_floors": {
                    "min_overall_score": 82.0,
                    "min_fractal_octaves": max(6, int(p.get("fractal_octaves", 8))),
                    "min_subdivision_level": max(3, int(p.get("subdivision_level", 4))),
                    "zero_hard_rejections": True,
                },
                "layers": [l.layer_id + ":" + l.title for l in graph.layers if l.enabled],
                "top_techniques": merged[:32],
                "forbidden_patterns": graph.anti_slop_negatives,
            },
            indent=2,
        ),
    }


def synthesize_package(
    idea: str,
    scope_ids: Sequence[str],
    style_tier: str = "unreal_engine_hyperreal",
    n_variations: int = 5,
    insert_custom_sublayer: Optional[str] = None,
    lighting_id: Optional[str] = None,
    bg_control_id: Optional[str] = None,
    fg_control_id: Optional[str] = None,
    lbf_variations: int = 12,
    scoring_profile: Optional[str] = None,
    sample_weights: Optional[Dict[str, float]] = None,
    seed: int = 2026,
) -> Dict[str, Any]:
    graph = compose_scopes(scope_ids, style_tier=style_tier)

    # Optional hot-inserted intermediate sublayer demonstration
    if insert_custom_sublayer:
        graph.insert_sublayer(
            "L03",
            LayerNode(
                layer_id="L03B_CUSTOM",
                stage="MATERIAL_SUBLAYER",
                title=insert_custom_sublayer,
                techniques=[insert_custom_sublayer, "SIREN Residual Micro-Adapter", "Weight-Space Style Blend"],
                parameters={"residual_scale": 0.30},
                shader_hooks=["evalInsertedSublayer"],
                notes="Dynamically hot-inserted intermediate sublayer between L03 Material and L04 Lighting.",
            ),
        )

    # Optional dynamic Lighting Rig + Background Noise Control + Foreground Noise Control sublayers
    if lighting_id or bg_control_id or fg_control_id:
        graph = apply_lighting_and_composition(
            graph,
            lighting_id=lighting_id or ("studio_beauty_three_point" if "11" in scope_ids else "golden_hour_rim"),
            bg_control_id=bg_control_id or "optical_bokeh_separation",
            fg_control_id=fg_control_id or "soft_near_bokeh_petals_rain",
        )

    expanded_terms: List[str] = []
    synonym_summary: Dict[str, Any] = {}
    if SynonymEngine is not None and os.path.exists(os.path.join(ROOT, "engine", "synonyms.json")):
        eng = SynonymEngine()
        exp = eng.expand(idea, style_tier=style_tier, depth=2, limit=30)
        synonym_summary = {
            "matched_clusters": [c["id"] for c in exp.get("matched_clusters", [])[:8]],
            "expanded_keyword_count": len(exp.get("expanded_terms", [])),
            "tier_keywords": exp.get("style_tier_keywords", [])[:16],
        }
        expanded_terms = [t["term"] if isinstance(t, dict) else str(t) for t in exp.get("expanded_terms", [])]

    opt = graph.optimize_with_neural_controller(
        n_variations=n_variations,
        generations=5,
        pop_size=14,
        seed=seed,
        profile=scoring_profile or style_tier,
        sample_weights=sample_weights,
        diverse_weight_sampling=True,
    )
    lbf_matrix = generate_lighting_bg_fg_variations(graph, count=max(1, lbf_variations), seed=seed + 77)
    adapters = build_engine_adapters(graph, expanded_terms, idea)

    return {
        "idea": idea,
        "scope_ids": list(scope_ids),
        "style_tier": style_tier,
        "scoring_profile": scoring_profile or style_tier,
        "synonym_expansion": synonym_summary,
        "harness": graph.to_dict(),
        "engine_prompts": adapters,
        "neural_optimized_variations": opt,
        "lighting_bg_fg_variations": lbf_matrix,
    }


def generate_all_scope_artifacts() -> Dict[str, Any]:
    """Generate all 11 executable Procedure books (procedures/) + 11 Prompt/Variation Packs (prompts/) + trained neural checkpoints."""
    proc_dir = os.path.join(ROOT, "procedures")
    prompt_dir = os.path.join(ROOT, "prompts")
    neural_dir = os.path.join(ROOT, "neural_engine")
    os.makedirs(proc_dir, exist_ok=True)
    os.makedirs(prompt_dir, exist_ok=True)

    # 1. Train & save real SIREN/Fourier neural checkpoints + GLSL & PyTorch Colab exports
    neural_demo = demo_train_high_craft_material_and_vtuber_fields()
    with open(os.path.join(neural_dir, "trained_neural_fields.json"), "w", encoding="utf-8") as f:
        json.dump(neural_demo, f, indent=2)

    from neural_engine.neural_field_mlp import DynamicNeuralFieldMLP
    net_b = DynamicNeuralFieldMLP.from_dict(neural_demo["basalt"]["model"])
    net_v = DynamicNeuralFieldMLP.from_dict(neural_demo["vtuber"]["model"])
    with open(os.path.join(neural_dir, "exported_basalt_field.glsl"), "w", encoding="utf-8") as f:
        f.write(net_b.export_glsl("evalBasaltField"))
    with open(os.path.join(neural_dir, "exported_vtuber_field.glsl"), "w", encoding="utf-8") as f:
        f.write(net_v.export_glsl("evalVTuberField"))
    with open(os.path.join(neural_dir, "colab_scaleup_trainer.py"), "w", encoding="utf-8") as f:
        f.write(net_v.export_pytorch_colab_script())

    scope_ideas = {
        "01": ("Unreal Engine 5.5 hyper-realistic multi-layer OpenPBR & Substrate photogrammetry materials with zero tiling seams", "unreal_engine_hyperreal"),
        "02": ("Unreal Engine 5.5 deep carved surface indentations, Nanite displacement, POM relief and real-world mineral glints", "unreal_engine_hyperreal"),
        "03": ("Hyper-realistic 10-octave domain-warped alpine canyon & fernwater creek with hydraulic erosion and river deltas", "unreal_engine_hyperreal"),
        "04": ("Zero-artifact BC7, ASTC, RTXNTC neural texture compression and UE5 Nanite meshlet streaming pipeline", "realtime_webgpu"),
        "05": ("Unreal Engine 5.5 MegaLights, Lumen RT, ReSTIR GI/PT and Radiance Cascades real-video cinema lighting", "unreal_engine_hyperreal"),
        "06": ("Real-video 35mm cinema Hillaire sunset sky, Nubis storm clouds, froxel god rays and FFT ocean caustics", "real_video_cinema"),
        "07": ("Real-video ARRI Alexa 35 anamorphic cinema optics, ACES 2.0 / AgX color science, natural bokeh and noisy BG/FG separation", "real_video_cinema"),
        "08": ("GPU-driven Work Graphs, Mesh Shaders, Two-Phase Hi-Z culling and Bindless Render Graph for UE5/WebGPU", "realtime_webgpu"),
        "09": ("Hyper-realistic MetaHuman / live-action digital human with FACS wrinkles, Marschner strand hair, XPBD cloth and foliage wind", "unreal_engine_hyperreal"),
        "10": ("Cooperative-Vector neural shaders, 2DGS surface splatting and TRELLIS.2 differentiable real-video inverse rendering", "offline_pathtraced"),
        "11": ("High-craft expressive VTuber anime portrait with cornea-caustic eyes, angel-ring hair, warm SSS skin and SpringBone physics", "high_craft_vtuber_anime"),
    }

    summary = []
    for sid, (idea, tier) in scope_ideas.items():
        pkg = synthesize_package(
            idea=idea,
            scope_ids=[sid],
            style_tier=tier,
            n_variations=5,
            insert_custom_sublayer=f"Scope-{sid} High-Fractal Neural Residual Refinement",
            seed=2000 + int(sid),
        )
        # Save JSON pack
        jp = os.path.join(prompt_dir, f"scope_{sid}_pack.json")
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(pkg, f, indent=2, ensure_ascii=False)

        # Save executable Markdown Harness Procedure Book
        h = pkg["harness"]
        md_lines = [
            f"# Harness Procedure {sid}: {h['name']}",
            "",
            f"> **Style Tier:** `{tier}` · **Baseline Fidelity Score:** **`{h['baseline_fidelity']['overall_score']}/100`** (`PASSED={h['baseline_fidelity']['passed']}`) · **Layers:** `{h['layer_count']}` (incl. hot-inserted sublayer)",
            f">\n> {h['description']}",
            "",
            "## 1. Multi-Layer Architecture Stack (Hot-Swappable & Insertable)",
            "",
            "| Order | Layer ID | Stage | Title | Core Techniques | Shader / Engine Hooks |",
            "|---:|---|---|---|---|---|",
        ]
        for idx, l in enumerate(h["layers"], 1):
            sub_mark = " *(inserted)*" if l["is_inserted_sublayer"] else ""
            md_lines.append(
                f"| {idx} | `{l['layer_id']}` | `{l['stage']}` | **{l['title']}**{sub_mark} | {', '.join(l['techniques'])} | `{', '.join(l['shader_hooks'])}` |"
            )

        md_lines.extend([
            "",
            "## 2. Executable 8-Step Harness Procedure",
            "",
        ])
        for st in h["procedure_steps"]:
            md_lines.append(f"### `{st['step']}` — {st['title']}\n{st['action']}\n")

        md_lines.extend([
            "## 3. Strict Anti-Robotic / Anti-Low-Poly / High-Fractal Quality Gates",
            "",
            f"- **Dimension Scores:** `{json.dumps(h['baseline_fidelity']['dimension_scores'])}`",
            f"- **Hard Rejections:** `{h['baseline_fidelity']['hard_rejections']}`",
            f"- **Mandatory Negative Constraints:** {', '.join(h['anti_slop_negatives'])}",
            "",
            "## 4. Multi-Engine Ready-to-Use Prompts",
            "",
        ])
        for eng_name, ptxt in pkg["engine_prompts"].items():
            fence = "json" if eng_name == "agent_code_harness_spec" else "text"
            md_lines.append(f"### Target: `{eng_name}`\n```{fence}\n{ptxt}\n```\n")

        md_lines.extend([
            "## 5. AI/ML Sample-Weight-Diverse Optimized Variations (`AdaptiveNeuralController`)",
            "",
            f"- **Surrogate MLP Params:** `{pkg['neural_optimized_variations']['surrogate_params']}` · **Evaluations:** `{pkg['neural_optimized_variations']['evaluations_total']}` · **Pass Rate:** `{pkg['neural_optimized_variations']['passing_rate_total'] * 100:.1f}%` · **Distinct Weight Lenses:** `{', '.join(pkg['neural_optimized_variations'].get('distinct_weight_lenses_used', []))}`",
            "",
            "| Variation ID | Weight Lens | Profile | Grade | Score (Nov+) | Octaves | Subdiv | POM | Tonemapper |",
            "|---|---|---|---|---:|---:|---:|---:|---|",
        ])
        for v in pkg["neural_optimized_variations"]["selected_variations"]:
            vp = v["params"]
            vf = v["fidelity"]
            md_lines.append(
                f"| `{v['variation_id']}` | `{v.get('weight_lens', 'default')}` | `{v.get('scoring_profile', vf.get('profile', ''))}` | `{vf.get('grade', 'PASS')}` | **{vf['overall_score']}** (+{vf.get('novelty_bonus', 0)}) | {vp['fractal_octaves']} | {vp['subdivision_level']} | {vp['pom_steps']} | `{vp['tonemapper']}` |"
            )

        md_lines.extend([
            "",
            "## 6. Dynamic Lighting Rig × Noisy Background Control × Noisy Foreground Control Variations",
            "",
            "| Var ID | Score | Lighting Rig | Key Kelvin / Angle | Background Noise Control | Foreground Noise & Framing Control |",
            "|---|---:|---|---|---|---|",
        ])
        for lv in pkg["lighting_bg_fg_variations"]:
            md_lines.append(
                f"| `{lv['variation_id']}` | **{lv['fidelity']['overall_score']}** | {lv['lighting_name']} | `{lv['key_kelvin']}K` @ `{lv['key_elevation_deg']}°/{lv['key_azimuth_deg']}°` | {lv['bg_control_name']} | {lv['fg_control_name']} |"
            )

        mp = os.path.join(proc_dir, f"procedure_{sid}.md")
        with open(mp, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines))

        summary.append({
            "scope_id": sid,
            "tier": tier,
            "baseline_score": h["baseline_fidelity"]["overall_score"],
            "baseline_passed": h["baseline_fidelity"]["passed"],
            "top_variation_score": pkg["neural_optimized_variations"]["selected_variations"][0]["fidelity"]["overall_score"],
            "variations": len(pkg["neural_optimized_variations"]["selected_variations"]),
        })

    # Also generate 4 signature cross-scope Showcase Packs (led by Hyper-Real UE5 & Real-Video Cinema!)
    combos = [
        ("combo_real_video_rain_highway_cinema", ["06", "07", "02", "05"], "real_video_cinema",
         "Real-video 35mm anamorphic ARRI Alexa wet night highway & race circuit footage with natural rain puddles, lens droplets, volumetric headlight shafts, bokeh tail-lights and AgX film grain"),
        ("combo_ue5_hyperreal_basalt_canyon_ocean", ["02", "03", "06", "05"], "unreal_engine_hyperreal",
         "Unreal Engine 5.5 hyper-realistic eroded volcanic basalt coastline & fernwater creek with Nanite displacement, 10-octave domain-warped cliffs, FFT ocean waves, underwater caustics and Lumen sunset GI"),
        ("combo_ue5_metahuman_rain_portrait_optics", ["09", "05", "07", "06"], "unreal_engine_hyperreal",
         "Hyper-realistic MetaHuman / live-action digital human in rain-soaked twilight city with dual-lobe skin SSS, FACS micro-expressions, Marschner wet hair, shallow f/1.6 bokeh BG isolation and Rembrandt rim lighting"),
        ("combo_vtuber_volumetric_rain_cinema", ["11", "06", "07"], "high_craft_vtuber_anime",
         "High-craft expressive VTuber anime character in glowing rain-streaked sunset city with cornea-caustic eyes, flowing SpringBone hair, volumetric god rays, bokeh separation and AgX optics"),
    ]
    for cname, sids, tier, idea in combos:
        pkg = synthesize_package(idea=idea, scope_ids=sids, style_tier=tier, n_variations=5, seed=9000 + len(sids))
        with open(os.path.join(prompt_dir, f"{cname}.json"), "w", encoding="utf-8") as f:
            json.dump(pkg, f, indent=2, ensure_ascii=False)

    return {
        "scopes_generated": len(summary),
        "combos_generated": len(combos),
        "neural_basalt_mae": (neural_demo["basalt"]["init_val_mae"], neural_demo["basalt"]["post_insert_val_mae"]),
        "neural_vtuber_mae": (neural_demo["vtuber"]["init_val_mae"], neural_demo["vtuber"]["final_val_mae"]),
        "summary": summary,
    }


def main():
    ap = argparse.ArgumentParser(description="Dynamic Multi-Layer Rendering Harness, Prompt & Variation Studio")
    ap.add_argument("--idea", help="Free-text scene, character, or effect idea")
    ap.add_argument("--scopes", default="11", help="Comma-separated scope IDs (e.g. 11 or 11,06,07)")
    ap.add_argument("--tier", default="unreal_engine_hyperreal", choices=["unreal_engine_hyperreal", "real_video_cinema", "photoreal_aaa", "high_craft_vtuber_anime", "cinematic_stylized", "realtime_webgpu", "offline_pathtraced"])
    ap.add_argument("--profile", help="Scoring profile (unreal_engine_hyperreal, real_video_cinema, hyperreal_digital_human, high_craft_vtuber_anime, realtime_webgpu_interactive, creative_explorer_flexible)")
    ap.add_argument("--sample-weights", help="Optional custom dimension weights e.g. 'lighting_atmosphere_optics=0.30,bg_fg_composition_optics=0.25'")
    ap.add_argument("--variations", type=int, default=5)
    ap.add_argument("--lbf-variations", type=int, default=12, help="Number of Lighting x Background-Noise x Foreground-Noise variations")
    ap.add_argument("--lighting", choices=list(LIGHTING_RIGS.keys()), help="Hot-insert a dynamic Lighting Rig sublayer")
    ap.add_argument("--bg-control", choices=list(BACKGROUND_CONTROLS.keys()), help="Hot-insert a Background / Noisy-Background Control sublayer")
    ap.add_argument("--fg-control", choices=list(FOREGROUND_CONTROLS.keys()), help="Hot-insert a Foreground / Noisy-Foreground Control sublayer")
    ap.add_argument("--insert-sublayer", help="Optional custom intermediate sublayer title to hot-insert")
    ap.add_argument("--generate-all-packs", action="store_true", help="Generate all 11 procedures, 11 scope packs, 3 cross-scope combos & trained neural fields")
    args = ap.parse_args()

    if args.generate_all_packs:
        res = generate_all_scope_artifacts()
        print(json.dumps(res, indent=2))
        return

    if not args.idea:
        ap.error("Provide --idea '...' or --generate-all-packs")

    sids = [x.strip().zfill(2) for x in args.scopes.split(",") if x.strip()]
    sw = None
    if args.sample_weights:
        sw = {}
        for pair in args.sample_weights.split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                sw[k.strip()] = float(v.strip())
    pkg = synthesize_package(
        args.idea, sids, style_tier=args.tier, n_variations=args.variations,
        insert_custom_sublayer=args.insert_sublayer,
        lighting_id=args.lighting, bg_control_id=args.bg_control, fg_control_id=args.fg_control,
        lbf_variations=args.lbf_variations,
        scoring_profile=args.profile, sample_weights=sw,
    )
    print(json.dumps(pkg, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
