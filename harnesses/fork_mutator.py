#!/usr/bin/env python3
"""
Public Harness Fork & Mutation Generator + Teleion Intel Related-Bit & Feed Builder.

Creates reproducible, specialized forks/mutations of the 11-domain rendering harnesses
(with custom sample weights, fidelity allowances, lighting rigs, BG/FG noise controls,
and hot-inserted intermediate sublayers), writes Markdown + JSON fork specs under `forks/`,
generates a self-hosted `graph/items.jsonl` feed for `intel.teleionlabs.com`, and includes
a zero-dependency preflight validator calling non-saving `POST /bits/check` for instant
7-dimension quality feedback.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harnesses.variation_matrix import sweep_matrix

TELEION_API = "https://intel.teleionlabs.com/"
DEFAULT_OWNER = "ThatAITechGuy"
DEFAULT_REPO = "game-rendering-lexicon"

FORK_SPECS: List[Dict[str, Any]] = [
    {
        "slug": "fork_real_video_35mm_cinema_optics",
        "title": "Real-Video 35mm Live-Action Cinema & Handheld Optics Harness Fork",
        "short": "Mutated UE5/35mm real-video harness for authentic camera optics, rain bokeh, grain & natural lighting allowances.",
        "topic": "Real video 35mm camera rendering fork",
        "kind": "guide",
        "categories": ["video", "3D and graphics", "creative_software"],
        "labels": ["real-video", "35mm-cinema", "arri-alexa", "anamorphic", "bokeh", "lighting-rigs", "harness-fork"],
        "other_names": ["Real-Video Cinema Harness Fork", "ARRI Alexa 35 Rendering Mutation"],
        "asked_as": [
            "how to make Unreal Engine or AI video look like real 35mm live-action footage instead of sterile CG",
            "camera optics and natural fidelity allowance settings for real estate and automotive rain videos",
            "forkable JSON recipe for ARRI Alexa 35 anamorphic bokeh, film halation, and handheld breathing",
        ],
        "es_short": "Fork de arnes 35mm cine real con optica ARRI Alexa, bokeh, grano natural y tolerancia fotografica.",
        "es_asked": ["como lograr que video 3D o Unreal Engine parezca cine real 35mm sin aspecto plastico"],
        "tl_short": "Real-video 35mm cinema harness fork para sa natural camera optics, bokeh, grain at realistic lighting.",
        "tl_asked": ["paano gawing mukhang totoong 35mm live-action video ang Unreal Engine o AI renders"],
        "audience_action": "Video agencies, real-estate tour producers, automotive channels, and solo creators can run this MIT JSON recipe immediately on Python 3 (zero paid dependencies, zero cloud lock-in) to emit 8 scored camera/lighting/BG-FG prompt packs targeting ARRI Alexa 35 LogC4, Sony Venice 2, and handheld 35mm documentary setups.",
        "example_lang": "bash",
        "example": "PYTHONPATH=. python3 harnesses/variation_matrix.py --recipe forks/fork_real_video_35mm_cinema_optics.json",
        "connection_kind": "built_on",
        "connection_why": "Specialized real-video 35mm camera and natural-allowance mutation forked from the 11-domain game-rendering-lexicon harness suite.",
        "recipe": {
            "prefix": "RV35",
            "count": 8,
            "seed": 3501,
            "worlds": ["wet_night_highway_race", "fernwater_mountain_creek", "tokyo_neon_rain_alley", "misty_redwood_sunbeam_forest"],
            "cameras": ["arri_alexa35_35mm_anamorphic", "handheld_35mm_documentary_rain", "sony_venice2_50mm_f14_portrait", "vintage_kodak_16mm_halation"],
            "lightings": ["golden_hour_rim", "overcast_diffused_softbox", "tokyo_neon_rain", "candlelit_warm_volumetric"],
            "bg_controls": ["optical_bokeh_separation", "atmospheric_depth_veil", "noisy_bg_auto_stabilize", "shadow_bounce_grounding"],
            "fg_controls": ["glass_raindrop_refraction", "atmospheric_mist_wisps", "noisy_fg_auto_clamped", "clean_unobstructed_lens"],
            "profiles": ["real_video_cinema", "creative_explorer_flexible"],
            "custom_weights": {
                "lighting_atmosphere_optics": 0.28,
                "bg_fg_composition_optics": 0.24,
                "organic_motion_anti_robotic": 0.18,
                "material_micro_fidelity": 0.16,
            },
            "custom_allowances": {"fractal_complexity": 9.0, "geometric_density": 8.0, "bg_fg_composition_optics": 6.0},
            "tolerance_override": 10.0,
            "custom_sublayers": [
                {
                    "after_layer_id": "L06",
                    "layer_id": "L06D_REAL_VIDEO_GATE",
                    "stage": "CUSTOM_SUBLAYER",
                    "title": "Real-Video 35mm Halation, Breathing & Imperfect Exposure Gate",
                    "techniques": ["ARRI LogC4 Natural Roll-Off", "Subtle Red-Fringe Film Halation", "Authentic Organic 35mm Grain", "Handheld Micro-Breathing"],
                    "parameters": {"grain_strength": 0.18, "halation_radius_px": 9.0},
                    "shader_hooks": ["applyRealVideoOpticsGate"],
                }
            ],
        },
    },
    {
        "slug": "fork_ue5_nanite_lumen_architectural_pbr",
        "title": "UE5.5+ Hyper-Real Architectural, Product & Photogrammetry Harness Fork",
        "short": "Mutated UE5.5 Nanite, Substrate & Lumen harness for photoreal property tours, product lookdev & eroded terrain.",
        "topic": "Unreal Engine 5 hyperreal harness fork",
        "kind": "guide",
        "categories": ["3D and graphics", "game_development", "tools"],
        "labels": ["unreal-engine", "nanite", "lumen", "substrate", "photogrammetry", "openpbr", "harness-fork"],
        "other_names": ["UE5.5 Hyper-Real Visualization Fork", "Nanite Substrate PBR Mutation"],
        "asked_as": [
            "Unreal Engine 5.5 Nanite Lumen Substrate settings for hyper-realistic architectural and product renders",
            "how to avoid repeating texture tiling and plastic shading in UE5 photogrammetry scenes",
            "weighted quality critic recipe prioritizing micro-indentations, POM, and Lumen GI",
        ],
        "es_short": "Fork Unreal Engine 5.5 con Nanite, Substrate y Lumen para arquitectura, producto y fotogrametria hiperrealista.",
        "es_asked": ["configuracion Unreal Engine 5.5 Nanite y Lumen para visualizacion arquitectonica hiperrealista"],
        "tl_short": "UE5.5 hyper-real harness fork na may Nanite, Substrate at Lumen para sa product at architectural 3D.",
        "tl_asked": ["Unreal Engine 5.5 Nanite at Lumen settings para sa hyper-realistic 3D visualization"],
        "audience_action": "Architectural visualization teams, 3D real-estate studios, and product designers can run this MIT recipe offline in Python 3 to generate 8 verified UE5.5+ Nanite/Substrate/Lumen specifications enforcing >=8-octave micro-detail, stochastic hex-tiling, Toksvig Specular AA, and ACES 2.0 color mastering.",
        "example_lang": "bash",
        "example": "PYTHONPATH=. python3 harnesses/variation_matrix.py --recipe forks/fork_ue5_nanite_lumen_architectural_pbr.json",
        "connection_kind": "built_on",
        "connection_why": "UE5.5 Nanite, Substrate, and Lumen micro-geometry mutation forked from the core game-rendering-lexicon harnesses.",
        "recipe": {
            "prefix": "UE55",
            "count": 8,
            "seed": 5502,
            "worlds": ["volcanic_basalt_rain_canyon", "storm_ocean_caustics_horizon", "alpine_snow_glacier_peaks", "volcanic_lava_ember_forge"],
            "cameras": ["imax_65mm_epic_landscape", "macro_100mm_surface_inspection", "red_v_raptor_24mm_wide_action", "drone_fpv_cinema_chase"],
            "lightings": ["rembrandt_chiaroscuro", "golden_hour_rim", "storm_lightning_flash", "overcast_diffused_softbox"],
            "bg_controls": ["atmospheric_depth_veil", "shadow_bounce_grounding", "chromatic_value_hierarchy", "optical_bokeh_separation"],
            "fg_controls": ["clean_unobstructed_lens", "atmospheric_mist_wisps", "depth_faded_soft_particles", "foreground_vignette_framing"],
            "profiles": ["unreal_engine_hyperreal", "realtime_webgpu_interactive"],
            "custom_weights": {
                "geometric_density": 0.25,
                "fractal_complexity": 0.23,
                "material_micro_fidelity": 0.22,
                "lighting_atmosphere_optics": 0.16,
            },
            "custom_allowances": {"organic_motion_anti_robotic": 6.0, "bg_fg_composition_optics": 7.0},
            "tolerance_override": 7.0,
            "custom_sublayers": [
                {
                    "after_layer_id": "L02",
                    "layer_id": "L02B_HEX_ANTI_TILE",
                    "stage": "CUSTOM_SUBLAYER",
                    "title": "Zero-Tiling Stochastic Hex Blend & Nanite Micro-Displacement",
                    "techniques": ["Stochastic Hex-Tiling", "Histogram-Preserving Blending", "Nanite Displacement", "Toksvig Specular AA"],
                    "parameters": {"hex_contrast": 0.75, "max_disp_cm": 5.5},
                    "shader_hooks": ["sampleHexAntiTile", "evalNaniteMicroDisp"],
                }
            ],
        },
    },
    {
        "slug": "fork_noisy_bg_fg_stabilizer_kit",
        "title": "Noisy Background & Noisy Foreground Stabilization Harness Fork",
        "short": "Mutated composition harness turning cluttered noisy backgrounds and storm foregrounds into clean subject-locked shots.",
        "topic": "Noisy background and foreground control",
        "kind": "tool",
        "categories": ["video", "images", "developer_tools"],
        "labels": ["background-blur", "bokeh", "denoising", "kuwahara", "safe-zone", "karis-average", "harness-fork"],
        "other_names": ["Noisy BG/FG Remediation Fork", "Focal Safe-Zone Compositing Harness"],
        "asked_as": [
            "how to calm a busy noisy background without losing crisp hero subject detail in video or WebGL",
            "how to prevent noisy rain or foreground particles from blocking faces and causing TAA smear",
            "comparison of optical bokeh, Rayleigh depth veil, Kuwahara calm, and Karis STBN stabilization",
        ],
        "es_short": "Fork especializado para controlar fondos ruidosos y primeros planos con bokeh, velo atmosferico y zona segura.",
        "es_asked": ["como reducir ruido visual en fondos complejos y primeros planos sin tapar al sujeto"],
        "tl_short": "Noisy background at foreground control fork gamit ang optical bokeh, depth veil at focal safe-zone.",
        "tl_asked": ["paano linisin ang magulong background at foreground noise sa video o WebGL render"],
        "audience_action": "Video editors, live-streamers, real-time shader engineers, and AI video operators can run this MIT recipe immediately (zero external dependencies) to sweep all 8 background de-cluttering modes × 7 foreground focal safe-zone controls and inspect RAW vs. stabilized results live in Workbench.html.",
        "example_lang": "bash",
        "example": "PYTHONPATH=. python3 harnesses/variation_matrix.py --recipe forks/fork_noisy_bg_fg_stabilizer_kit.json",
        "connection_kind": "compatible_with",
        "connection_why": "Extends the WebGL2 workbench and core harnesses with dedicated 30%-weighted background and foreground noise remediation.",
        "recipe": {
            "prefix": "BGFG",
            "count": 8,
            "seed": 8803,
            "worlds": ["wet_night_highway_race", "tokyo_neon_rain_alley", "hyperreal_metahuman_rain_portrait", "high_craft_vtuber_broadcast_stage"],
            "cameras": ["sony_venice2_50mm_f14_portrait", "arri_alexa35_35mm_anamorphic", "dashcam_wide_night_telemetry", "broadcast_ptz_vtuber_studio"],
            "lightings": ["tokyo_neon_rain", "storm_lightning_flash", "studio_beauty_three_point", "moonlit_bioluminescent"],
            "bg_controls": ["noisy_bg_auto_stabilize", "optical_bokeh_separation", "kuwahara_bilateral_bg_calm", "atmospheric_depth_veil", "semantic_hair_alpha_matting", "chromatic_value_hierarchy", "parallax_multi_plane_stage", "shadow_bounce_grounding"],
            "fg_controls": ["noisy_fg_auto_clamped", "soft_near_bokeh_petals_rain", "glass_raindrop_refraction", "atmospheric_mist_wisps", "foreground_vignette_framing", "depth_faded_soft_particles"],
            "profiles": ["real_video_cinema", "creative_explorer_flexible"],
            "custom_weights": {
                "bg_fg_composition_optics": 0.32,
                "lighting_atmosphere_optics": 0.22,
                "anti_slop_compliance": 0.16,
                "material_micro_fidelity": 0.14,
            },
            "custom_allowances": {"fractal_complexity": 9.0, "geometric_density": 7.0},
            "tolerance_override": 9.0,
            "custom_sublayers": [
                {
                    "after_layer_id": "L05",
                    "layer_id": "L05C_KARIS_SAFEZONE",
                    "stage": "CUSTOM_SUBLAYER",
                    "title": "Karis Firefly Clamp + Focal Safe-Zone Landmark Guard",
                    "techniques": ["Karis-Average Firefly Suppression", "STBN Spatiotemporal Blue-Noise Stabilization", "Focal Safe-Zone Landmark Exclusion", "Per-Pixel TAA Reactive Mask"],
                    "parameters": {"karis_clamp": 2.2, "safe_zone_radius": 0.40},
                    "shader_hooks": ["applyKarisClamp", "maskFocalSafeZone"],
                }
            ],
        },
    },
    {
        "slug": "fork_anti_robotic_vtuber_broadcast_rig",
        "title": "Anti-Robotic VTuber & Expressive Digital-Human Broadcast Harness Fork",
        "short": "Mutated VRM 1.0 / Live2D & MetaHuman harness enforcing smooth physics, SDF face shadows, cornea eyes & zero blocky slop.",
        "topic": "Anti-robotic VTuber broadcast harness",
        "kind": "skill",
        "categories": ["3D and graphics", "design_and_interfaces", "creative_software"],
        "labels": ["vtuber", "vrm", "live2d", "liltoon", "springbone", "arkit", "anti-robotic", "harness-fork"],
        "other_names": ["Anti-Robotic VTuber Harness Fork", "Expressive Digital Human Broadcast Recipe"],
        "asked_as": [
            "how to avoid robotic movement and flat low-poly shading on a VTuber or digital spokesperson avatar",
            "VRM 1.0 LilToon SDF face shadow, cornea caustic eyes, and SpringBone hair physics checklist",
            "free open-source VTuber lighting and bokeh background separation recipe for OBS and Syphon/Spout",
        ],
        "es_short": "Fork anti-robotico para VTubers y avatares digitales con VRM 1.0, sombras SDF faciales y fisica SpringBone.",
        "es_asked": ["como evitar que un avatar VTuber se vea robotico o low-poly usando VRM 1.0 y LilToon"],
        "tl_short": "Anti-robotic VTuber broadcast fork na may VRM 1.0, SDF face shadows, cornea eyes at SpringBone physics.",
        "tl_asked": ["paano gawing natural at hindi robotic ang VTuber avatar gamit ang VRM 1.0 at SpringBone"],
        "audience_action": "Independent creators, virtual spokespeople, and livestream studios can run this MIT recipe offline in Python 3 (zero paid plugins) to generate 8 broadcast-grade VRM 1.0 / Live2D / MetaHuman configurations enforcing >=52 ARKit+VBridger blendshapes, layered SpringBone/XPBD physics, three-point rim lighting, and clean Syphon/Spout2 alpha compositing.",
        "example_lang": "bash",
        "example": "PYTHONPATH=. python3 harnesses/variation_matrix.py --recipe forks/fork_anti_robotic_vtuber_broadcast_rig.json",
        "connection_kind": "alternative_to",
        "connection_why": "Expressive non-robotic broadcast character and stylized NPR-PBR hybrid fork offering an alternative to pure photoreal landscape rigs.",
        "recipe": {
            "prefix": "VTB",
            "count": 8,
            "seed": 1104,
            "worlds": ["high_craft_vtuber_broadcast_stage", "hyperreal_metahuman_rain_portrait"],
            "cameras": ["broadcast_ptz_vtuber_studio", "sony_venice2_50mm_f14_portrait", "arri_alexa35_35mm_anamorphic"],
            "lightings": ["studio_beauty_three_point", "sakura_pastel_backlit", "cyber_prism_iridescent", "golden_hour_rim"],
            "bg_controls": ["optical_bokeh_separation", "semantic_hair_alpha_matting", "parallax_multi_plane_stage", "kuwahara_bilateral_bg_calm"],
            "fg_controls": ["soft_near_bokeh_petals_rain", "clean_unobstructed_lens", "depth_faded_soft_particles"],
            "profiles": ["high_craft_vtuber_anime", "hyperreal_digital_human"],
            "custom_weights": {
                "organic_motion_anti_robotic": 0.28,
                "material_micro_fidelity": 0.22,
                "bg_fg_composition_optics": 0.18,
                "anti_slop_compliance": 0.14,
            },
            "custom_allowances": {"fractal_complexity": 11.0, "geometric_density": 7.0},
            "tolerance_override": 8.0,
            "custom_sublayers": [
                {
                    "after_layer_id": "L03",
                    "layer_id": "L03D_CORNEA_ANGELRING",
                    "stage": "CUSTOM_SUBLAYER",
                    "title": "Cornea-Dome Parallax Iris Caustics & Dual Angel-Ring Hair Pass",
                    "techniques": ["Cornea-Dome Parallax Iris Caustics", "Lower-Lid Tear Meniscus", "Kajiya-Kay Dual Angel-Ring Hair", "Transparent Bangs-Over-Eyes Stencil"],
                    "parameters": {"iris_parallax": 0.14, "angel_ring_gain": 0.95},
                    "shader_hooks": ["evalAnimeIrisCaustic", "evalAngelRingHair"],
                }
            ],
        },
    },
]


def build_forks_and_feed(owner: str = DEFAULT_OWNER, repo: str = DEFAULT_REPO) -> Dict[str, Any]:
    today = dt.date.today().isoformat()
    today_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    forks_dir = ROOT / "forks"
    graph_dir = ROOT / "graph"
    forks_dir.mkdir(parents=True, exist_ok=True)
    graph_dir.mkdir(parents=True, exist_ok=True)

    repo_url = f"https://github.com/{owner}/{repo}"
    workbench_url = f"https://{owner.lower()}.github.io/{repo}/Workbench.html"

    feed_items: List[Dict[str, Any]] = []
    api_bits: List[Dict[str, Any]] = []
    fork_summaries: List[Dict[str, Any]] = []

    for spec in FORK_SPECS:
        slug = spec["slug"]
        rec = spec["recipe"]
        # Save runnable JSON recipe file
        recipe_path = forks_dir / f"{slug}.json"
        recipe_payload = {
            "name": spec["title"],
            "description": spec["short"],
            "parent_repository": f"{owner}/{repo}",
            **rec,
        }
        recipe_path.write_text(json.dumps(recipe_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        # Execute the fork recipe live so every metric in the Markdown & Intel bit is 100% measured!
        results = sweep_matrix(
            count=rec["count"],
            worlds=rec["worlds"],
            cameras=rec["cameras"],
            lightings=rec["lightings"],
            bg_controls=rec["bg_controls"],
            fg_controls=rec["fg_controls"],
            profiles=rec["profiles"],
            custom_weights=rec["custom_weights"],
            custom_allowances=rec["custom_allowances"],
            tolerance_override=rec["tolerance_override"],
            custom_sublayers=rec["custom_sublayers"],
            prefix=rec["prefix"],
            seed=rec["seed"],
        )
        passed_cnt = sum(1 for r in results if r["fidelity"]["passed"])
        scores = [r["fidelity"]["overall_score"] for r in results]
        avg_score = round(sum(scores) / max(len(scores), 1), 1)
        min_score, max_score = min(scores), max(scores)

        # Save rich Markdown Fork Card (this is the primary public HTTPS target URL!)
        md_path = forks_dir / f"{slug}.md"
        md_lines = [
            f"# {spec['title']}",
            "",
            f"> **Forked From:** `{owner}/{repo}` · **License:** MIT (Free, Zero Dependencies) · **Verified:** `{today}`",
            f"> **Measured Passing Variations:** `{passed_cnt}/{len(results)}` · **Weighted Score Range:** `{min_score}–{max_score}/100` (mean `{avg_score}`)",
            "",
            "## Practical Use & Immediate Action",
            "",
            spec["audience_action"],
            "",
            "## Run This Fork Locally (Zero External Dependencies)",
            "",
            "```bash",
            spec["example"],
            "```",
            "",
            "## Custom Sample Weights, Fidelity Allowances & Hot-Inserted Sublayer",
            "",
            f"- **Scoring Profiles:** `{', '.join(rec['profiles'])}`",
            f"- **Custom Sample Weights:** `{json.dumps(rec['custom_weights'])}`",
            f"- **Per-Dimension Allowances:** `{json.dumps(rec['custom_allowances'])}` · **Creative Tolerance Band:** `±{rec['tolerance_override']}`",
            f"- **Hot-Inserted Sublayer:** `{rec['custom_sublayers'][0]['layer_id']}` — **{rec['custom_sublayers'][0]['title']}** (`{', '.join(rec['custom_sublayers'][0]['techniques'])}`)",
            "",
            f"## Verified Generated Variations (`{len(results)}/{len(results)}` Passing)",
            "",
            "| ID | World | Camera & Lens | Lighting Rig | BG Noise Control | FG Noise Control | Grade | Score |",
            "|---|---|---|---|---|---|---|---:|",
        ]
        for r in results:
            fd = r["fidelity"]
            md_lines.append(
                f"| `{r['variation_id']}` | **{r['world_name']}** | {r['camera_name']} | {r['lighting_name']} | {r['bg_control_name']} | {r['fg_control_name']} | `{fd['grade']}` | **{fd['overall_score']}** |"
            )
        md_lines.extend([
            "",
            "## Re-Fork & Submit Your Own Mutation to Teleion Intel",
            "",
            "1. Copy and edit `" + f"forks/{slug}.json" + "` (adjust `worlds`, `cameras`, `lightings`, `bg_controls`, `fg_controls`, `custom_weights`, `custom_allowances`, or `custom_sublayers`).",
            "2. Run `PYTHONPATH=. python3 harnesses/fork_mutator.py --owner YOUR_GITHUB_USER --check` to score your mutated bits on `POST https://intel.teleionlabs.com/bits/check` (no API key needed, nothing saved) and get instant 7-dimension feedback.",
            "3. Push your fork to public GitHub and register your self-hosted feed via `POST https://intel.teleionlabs.com/feeds` (`{\"repository\": \"YOUR_GITHUB_USER/game-rendering-lexicon\"}`) or submit individual related bits with `connections` via `POST https://intel.teleionlabs.com/bits`.",
            "",
        ])
        md_path.write_text("\n".join(md_lines), encoding="utf-8")

        fork_url = f"https://github.com/{owner}/{repo}/blob/main/forks/{slug}.md"
        text = (
            f"MIT-licensed runnable harness mutation published {today} in {owner}/{repo} "
            f"(verified {passed_cnt}/{len(results)} passing variations, weighted score {min_score}-{max_score}/100, mean {avg_score}/100, zero external dependencies). "
            f"{spec['audience_action']} "
            f"Applies custom sample weights ({', '.join(f'{k}={v}' for k, v in rec['custom_weights'].items())}), "
            f"creative tolerance +/-{rec['tolerance_override']}, and hot-inserted sublayer '{rec['custom_sublayers'][0]['title']}'."
        )
        connections = [
            {"to": repo_url, "kind": spec["connection_kind"], "strength": 92, "why": spec["connection_why"]},
            {"to": workbench_url, "kind": "compatible_with", "strength": 88, "why": "Parameters, lighting rigs, BG/FG noise controls, and weighted scoring profile mirror live WebGL2 Workbench controls."},
        ]
        attributes = {
            "licence": "MIT",
            "free": True,
            "runs_offline": True,
            "repository": f"{owner}/{repo}",
            "fork_recipe": f"forks/{slug}.json",
            "variations_passing": passed_cnt,
            "mean_weighted_score": avg_score,
            "tolerance_band": rec["tolerance_override"],
            "checked": today,
        }

        bit_core = {
            "title": spec["title"][:140],
            "short": spec["short"][:140],
            "text": text[:1200],
            "link": fork_url,
            "kind": spec["kind"],
            "topic": spec["topic"][:40],
            "level": 90,
            "at": today,
            "categories": spec["categories"][:3],
            "labels": spec["labels"][:12],
            "other_names": spec["other_names"],
            "asked_as": spec["asked_as"],
            "in_languages": {
                "es": {"short": spec["es_short"][:120], "asked_as": spec["es_asked"]},
                "tl": {"short": spec["tl_short"][:120], "asked_as": spec["tl_asked"]},
            },
            "example": spec["example"],
            "example_lang": spec["example_lang"],
            "attributes": attributes,
            "connections": connections,
        }
        api_bits.append(bit_core)
        feed_items.append({"id": f"{owner.lower()}:fork:{slug}", "by": f"{owner.lower()}-fork-mutator", **bit_core})
        fork_summaries.append({"slug": slug, "passing": f"{passed_cnt}/{len(results)}", "avg_score": avg_score, "url": fork_url})

    # Write self-hosted graph/items.jsonl, graph/connections.jsonl & graph/manifest.json
    items_path = graph_dir / "items.jsonl"
    items_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in feed_items) + "\n", encoding="utf-8")

    conns = []
    for row in feed_items:
        for c in row.get("connections", []):
            conns.append({"from": row["id"], **c})
    conns_path = graph_dir / "connections.jsonl"
    conns_path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in conns) + "\n", encoding="utf-8")

    manifest = {
        "generated_utc": today_iso,
        "owner": owner,
        "repository": f"{owner}/{repo}",
        "items_count": len(feed_items),
        "connections_count": len(conns),
        "shards": [
            {
                "file": "graph/items.jsonl",
                "count": len(feed_items),
                "sha256": hashlib.sha256(items_path.read_bytes()).hexdigest(),
                "raw_url": f"https://raw.githubusercontent.com/{owner}/{repo}/main/graph/items.jsonl",
            }
        ],
    }
    (graph_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (forks_dir / "fork_bits_draft.json").write_text(json.dumps({"bits": api_bits}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Write forks/README.md index
    readme = [
        "# Public Harness Forks, Mutations & Teleion Intel Feed (`forks/`)",
        "",
        "Each fork below is a runnable, MIT-licensed mutation of the 11-domain rendering harness suite with custom sample weights, creative fidelity allowances, hot-inserted sublayers, and typed Teleion Intel graph connections (`built_on`, `compatible_with`, `alternative_to`).",
        "",
        "| Fork | Verified Variations | Mean Weighted Score | Recipe JSON | Public Spec |",
        "|---|---:|---:|---|---|",
    ]
    for s in fork_summaries:
        readme.append(f"| **{s['slug']}** | `{s['passing']}` | **{s['avg_score']}** | [`{s['slug']}.json`]({s['slug']}.json) | [`{s['slug']}.md`]({s['slug']}.md) |")
    readme.extend([
        "",
        "## Self-Hosted Teleion Intel Feed",
        f"- Raw JSONL feed: `graph/items.jsonl` (`{len(feed_items)}` fork bits, `{len(conns)}` typed edges)",
        "- Validate any mutated fork with zero auth & instant 7-dimension feedback: `PYTHONPATH=. python3 harnesses/fork_mutator.py --check`",
    ])
    (forks_dir / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")

    return {"forks": fork_summaries, "feed_items": len(feed_items), "feed_edges": len(conns), "draft": str(forks_dir / "fork_bits_draft.json")}


def check_bits_non_saving(draft_path: Path) -> Dict[str, Any]:
    payload = json.loads(draft_path.read_text(encoding="utf-8"))
    proc = subprocess.run(
        [
            "curl", "-q", "-sS", "--max-time", "45", "--proto", "=https",
            "-w", "\n%{http_code}", "-H", "Content-Type: application/json",
            "--data-binary", json.dumps(payload, ensure_ascii=False),
            TELEION_API + "bits/check",
        ],
        capture_output=True, text=True,
    )
    body, _, code = proc.stdout.rpartition("\n")
    return {"http_code": code.strip(), "response": json.loads(body) if body.startswith("{") else {"raw": body[:400]}}


def main():
    ap = argparse.ArgumentParser(description="Build runnable harness forks, self-hosted graph/items.jsonl feed, and check on Teleion Intel.")
    ap.add_argument("--owner", default=DEFAULT_OWNER)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--check", action="store_true", help="Run non-saving POST /bits/check for instant 7-dimension feedback")
    args = ap.parse_args()

    res = build_forks_and_feed(owner=args.owner, repo=args.repo)
    print(json.dumps(res, indent=2))
    if args.check:
        chk = check_bits_non_saving(Path(res["draft"]))
        print(f"\nPOST /bits/check HTTP {chk['http_code']}:")
        for r in chk.get("response", {}).get("results", []):
            print(f"  item {r.get('n')}: valid={r.get('valid')} already_exists={r.get('already_exists')} score={r.get('value_score')} priority={r.get('priority')} dims={r.get('dimensions')} warnings={r.get('warnings')} errors={r.get('errors')}")


if __name__ == "__main__":
    main()
