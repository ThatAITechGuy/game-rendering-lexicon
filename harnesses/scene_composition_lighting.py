#!/usr/bin/env python3
"""
Dynamic Multi-Preset Lighting Rig, Noisy Background Control, and Noisy Foreground Control Engine.

Solves real-world visual composition failure modes across all 11 rendering scopes (including
High-Craft VTuber / Anime portraits, Photoreal Environments, Wet Night Racing, and Neural Scenes):
  1. Noisy / cluttered backgrounds competing with hero silhouettes
  2. Noisy / flickering foreground elements (rain, dust, foliage, bokeh, sparks, glass drops)
     obscuring eyes/faces or causing TAA ghosting and firefly shimmer
  3. Flat, repetitive, or mismatched lighting rigs across moods, times of day, and genres

Provides:
  - 10 physically grounded + stylized cinematic Lighting Rigs
  - 8 Background & Noisy-Background Control Modes
  - 7 Foreground & Noisy-Foreground Framing & Stabilization Modes
  - Hot-insertable RenderLayerGraph sublayer injection (`apply_lighting_and_composition`)
  - Multi-axis Pareto-diverse Variation Matrix generator (`generate_lighting_bg_fg_variations`)
"""
from __future__ import annotations

import copy
import random
from typing import Any, Dict, List, Optional, Sequence

from harnesses.layer_graph import LayerNode, RenderLayerGraph

# ---------------------------------------------------------------------------
# 10 Dynamic Multi-Layer Lighting Rigs
# ---------------------------------------------------------------------------
LIGHTING_RIGS: Dict[str, Dict[str, Any]] = {
    "studio_beauty_three_point": {
        "name": "Studio Beauty Three-Point Portrait",
        "best_for": ["11", "09", "01"],
        "key_kelvin": 5200,
        "key_color": [1.00, 0.96, 0.92],
        "fill_color": [0.76, 0.84, 1.00],
        "rim_color": [0.96, 0.88, 1.00],
        "key_elevation_deg": 32.0,
        "key_azimuth_deg": 38.0,
        "rim_intensity": 1.35,
        "ambient_shadow_tint": [0.22, 0.24, 0.36],
        "volumetric_scatter": 0.22,
        "tonemapper": "AgX",
        "catchlight": "dual softbox window + star micro-glint",
        "techniques": [
            "Three-Point Key/Fill/Rim Studio Lighting",
            "Shadow-Masked Fresnel Hair & Cheek Rim",
            "Warm-Shifted Subsurface Skin Terminator",
            "Cool-Lavender Colored Ambient Shadow Harmony",
            "Dual-Softbox Cornea Catchlight Reflection",
        ],
        "param_overrides": {"volumetric_samples": 44, "gi_bounces": 3, "subsurface_scatter_weight": 0.65, "tonemapper": "AgX"},
    },
    "golden_hour_rim": {
        "name": "Golden Hour Low-Sun Rim & God Rays",
        "best_for": ["06", "03", "11", "09"],
        "key_kelvin": 3100,
        "key_color": [1.00, 0.72, 0.42],
        "fill_color": [0.46, 0.66, 0.98],
        "rim_color": [1.00, 0.84, 0.56],
        "key_elevation_deg": 11.0,
        "key_azimuth_deg": 145.0,
        "rim_intensity": 1.85,
        "ambient_shadow_tint": [0.16, 0.22, 0.38],
        "volumetric_scatter": 0.68,
        "tonemapper": "AgX",
        "catchlight": "low horizon golden sun arc + cerulean sky dome",
        "techniques": [
            "Hillaire Low-Angle Sunset Rayleigh/Mie Sky",
            "Backlit Golden Subsurface Hair & Ear Halo",
            "Crepuscular Froxel God Rays (Dual-Lobe Henyey-Greenstein)",
            "Warm Key / Cool Cerulean Shadow Value Separation",
            "Anamorphic Warm Sun Halation",
        ],
        "param_overrides": {"volumetric_samples": 72, "gi_bounces": 3, "subsurface_scatter_weight": 0.58, "tonemapper": "AgX"},
    },
    "tokyo_neon_rain": {
        "name": "Tokyo Neon Rain Split-Color Night",
        "best_for": ["07", "06", "11", "02", "10"],
        "key_kelvin": 6500,
        "key_color": [0.24, 0.92, 1.00],
        "fill_color": [1.00, 0.24, 0.68],
        "rim_color": [1.00, 0.42, 0.88],
        "key_elevation_deg": 24.0,
        "key_azimuth_deg": -52.0,
        "rim_intensity": 1.95,
        "ambient_shadow_tint": [0.06, 0.08, 0.16],
        "volumetric_scatter": 0.56,
        "tonemapper": "ACES 2.0",
        "catchlight": "vertical neon signage bars + wet street bounce",
        "techniques": [
            "Split Cyan/Magenta Area-Light Neon Bounce (LTC)",
            "Porosity Wet-Asphalt Dual-Lobe Specular Streaks",
            "Purkinje Mesopic Night Adaptation",
            "Shadowed Volumetric Streetlamp Rain Shafts",
            "Chromatic Rim Bloom & Red-Fringe Halation",
        ],
        "param_overrides": {"volumetric_samples": 64, "gi_bounces": 3, "specular_aa_strength": 0.95, "tonemapper": "ACES 2.0"},
    },
    "rembrandt_chiaroscuro": {
        "name": "Rembrandt Chiaroscuro Raking Sculpt",
        "best_for": ["02", "05", "09", "01"],
        "key_kelvin": 3800,
        "key_color": [1.00, 0.84, 0.64],
        "fill_color": [0.22, 0.28, 0.40],
        "rim_color": [0.85, 0.90, 1.00],
        "key_elevation_deg": 42.0,
        "key_azimuth_deg": 48.0,
        "rim_intensity": 1.15,
        "ambient_shadow_tint": [0.07, 0.08, 0.12],
        "volumetric_scatter": 0.34,
        "tonemapper": "ACES 2.0",
        "catchlight": "single directional tall atelier window",
        "techniques": [
            "45-Degree Chiaroscuro Raking Grazing Light",
            "Deep Micro-Indentation POM Soft Self-Shadowing",
            "Screen-Space Contact Shadows & Cavity GTAO",
            "High-Contrast Value Hierarchy Subject Lock",
            "PCSS Variable Penumbra Sculpted Shadows",
        ],
        "param_overrides": {"volumetric_samples": 48, "gi_bounces": 4, "pom_steps": 64, "tonemapper": "ACES 2.0"},
    },
    "overcast_diffused_softbox": {
        "name": "Overcast Diffused Sky-Dome Softbox",
        "best_for": ["01", "03", "09", "11"],
        "key_kelvin": 6200,
        "key_color": [0.88, 0.93, 1.00],
        "fill_color": [0.74, 0.80, 0.88],
        "rim_color": [0.95, 0.98, 1.00],
        "key_elevation_deg": 68.0,
        "key_azimuth_deg": 15.0,
        "rim_intensity": 0.85,
        "ambient_shadow_tint": [0.20, 0.24, 0.30],
        "volumetric_scatter": 0.42,
        "tonemapper": "Khronos PBR Neutral",
        "catchlight": "wide overhead cloud canopy reflection",
        "techniques": [
            "Multi-Scattering Diffuse Sky-Dome IBL",
            "Bent-Normal Specular Occlusion & Soft Ambient Wrap",
            "Zero Harsh Terminator Shadow Transitions",
            "Wet Foliage & Skin Micro-Sheen Specular AA",
            "Khronos PBR Neutral True-Albedo Preservation",
        ],
        "param_overrides": {"volumetric_samples": 44, "gi_bounces": 3, "subsurface_scatter_weight": 0.50, "tonemapper": "Khronos PBR Neutral"},
    },
    "moonlit_bioluminescent": {
        "name": "Moonlit Mist & Bioluminescent Caustics",
        "best_for": ["06", "03", "11", "07"],
        "key_kelvin": 7200,
        "key_color": [0.64, 0.78, 1.00],
        "fill_color": [0.16, 0.94, 0.78],
        "rim_color": [0.46, 0.98, 0.90],
        "key_elevation_deg": 36.0,
        "key_azimuth_deg": -125.0,
        "rim_intensity": 1.65,
        "ambient_shadow_tint": [0.05, 0.10, 0.18],
        "volumetric_scatter": 0.62,
        "tonemapper": "AgX",
        "catchlight": "silver moon crescent + cyan bioluminescent under-bounce",
        "techniques": [
            "Cool Silver Moonlight Directional Rim",
            "Upward Bioluminescent Water & Mist Bounce GI",
            "Chromatic Dispersion Underwater/Wet Caustic Projection",
            "Froxel Night Valley Mist with Blue-Noise Jitter",
            "Delicate Dual-Kawase Emissive Halo",
        ],
        "param_overrides": {"volumetric_samples": 64, "gi_bounces": 3, "tonemapper": "AgX"},
    },
    "cyber_prism_iridescent": {
        "name": "Cyber Prism Thin-Film Spectral Studio",
        "best_for": ["11", "01", "07", "10"],
        "key_kelvin": 5800,
        "key_color": [0.94, 0.96, 1.00],
        "fill_color": [0.58, 0.74, 1.00],
        "rim_color": [0.98, 0.62, 1.00],
        "key_elevation_deg": 28.0,
        "key_azimuth_deg": 62.0,
        "rim_intensity": 1.75,
        "ambient_shadow_tint": [0.14, 0.16, 0.28],
        "volumetric_scatter": 0.36,
        "tonemapper": "ACES 2.0",
        "catchlight": "prismatic diamond ring-light + rainbow caustic glint",
        "techniques": [
            "Thin-Film Airy Interference Iridescent Rim",
            "Spectral Chromatic Caustic Accent Projection",
            "Anisotropic Angel-Ring Hair Prism Highlight",
            "Kulla-Conty Energy-Conserved Glossy Clearcoat",
            "Crisp Specular Micro-Glint Sparkle",
        ],
        "param_overrides": {"volumetric_samples": 48, "gi_bounces": 3, "specular_aa_strength": 0.96, "tonemapper": "ACES 2.0"},
    },
    "storm_lightning_flash": {
        "name": "Storm Front Overcast + Grazing Lightning Flash",
        "best_for": ["06", "02", "03", "05"],
        "key_kelvin": 8600,
        "key_color": [0.80, 0.90, 1.00],
        "fill_color": [0.22, 0.30, 0.42],
        "rim_color": [0.92, 0.96, 1.00],
        "key_elevation_deg": 19.0,
        "key_azimuth_deg": -75.0,
        "rim_intensity": 2.20,
        "ambient_shadow_tint": [0.06, 0.09, 0.14],
        "volumetric_scatter": 0.78,
        "tonemapper": "ACES 2.0",
        "catchlight": "high-energy forked lightning reflection",
        "techniques": [
            "High-Dynamic-Range Grazing Lightning Key Pulse",
            "Dense Volumetric Storm-Cloud Multiple Scattering",
            "Wet Surface Porosity Darkening & Sharp Specular Glints",
            "Wind-Driven Volumetric Rain Sheet In-Scattering",
            "EV100 Physical Auto-Exposure Flash Adaptation",
        ],
        "param_overrides": {"volumetric_samples": 80, "gi_bounces": 3, "tonemapper": "ACES 2.0"},
    },
    "sakura_pastel_backlit": {
        "name": "Sakura Spring Pastel Backlit Dream",
        "best_for": ["11", "09", "07"],
        "key_kelvin": 4600,
        "key_color": [1.00, 0.92, 0.94],
        "fill_color": [0.96, 0.80, 0.88],
        "rim_color": [1.00, 0.95, 0.86],
        "key_elevation_deg": 22.0,
        "key_azimuth_deg": 135.0,
        "rim_intensity": 1.50,
        "ambient_shadow_tint": [0.34, 0.26, 0.38],
        "volumetric_scatter": 0.48,
        "tonemapper": "AgX",
        "catchlight": "soft sunlit blossom-filtered sky window",
        "techniques": [
            "AgX Pastel-Safe Highlight Desaturation Roll-Off",
            "Translucent Subsurface Peach-Pink Ear/Cheek/Petal Glow",
            "Dappled Foliage Caustic Gobo Projection",
            "Dreamy Warm Backlit Hair Halo",
            "Soft Lavender-Rose Shadow Fill Harmony",
        ],
        "param_overrides": {"volumetric_samples": 52, "gi_bounces": 3, "subsurface_scatter_weight": 0.72, "tonemapper": "AgX"},
    },
    "candlelit_warm_volumetric": {
        "name": "Intimate Candlelit Amber & Deep Indigo Shadow",
        "best_for": ["05", "09", "11", "02"],
        "key_kelvin": 2100,
        "key_color": [1.00, 0.58, 0.24],
        "fill_color": [0.16, 0.24, 0.44],
        "rim_color": [0.46, 0.62, 0.96],
        "key_elevation_deg": 8.0,
        "key_azimuth_deg": 28.0,
        "rim_intensity": 0.95,
        "ambient_shadow_tint": [0.06, 0.09, 0.18],
        "volumetric_scatter": 0.52,
        "tonemapper": "AgX",
        "catchlight": "warm flickering flame pinpoint + window moonlight rim",
        "techniques": [
            "2100K Blackbody Flickering Point-Light Key",
            "Deep Subsurface Warm Skin & Wax Transmission",
            "Cool Indigo Moonlit Window Rim Counter-Balance",
            "Micro-Dust Volumetric Light Cone Scattering",
            "ReSTIR GI Multi-Bounce Warm Interior Radiance",
        ],
        "param_overrides": {"volumetric_samples": 56, "gi_bounces": 4, "subsurface_scatter_weight": 0.68, "tonemapper": "AgX"},
    },
}

# ---------------------------------------------------------------------------
# 8 Background & Noisy-Background Control Strategies
# ---------------------------------------------------------------------------
BACKGROUND_CONTROLS: Dict[str, Dict[str, Any]] = {
    "optical_bokeh_separation": {
        "name": "Physical Shallow-DoF Optical Bokeh Separation",
        "solves": "Turns cluttered, high-frequency, noisy backgrounds into smooth luminous cinematic bokeh orbs while keeping hero micro-detail razor sharp.",
        "shader_mode": 0,
        "parameters": {"aperture_fstop": 1.6, "bg_coc_px": 22.0, "bg_contrast_scale": 0.72, "bg_saturation_scale": 0.85, "rim_separation_boost": 0.35},
        "techniques": [
            "Physical Scatter-as-Gather Cat's-Eye Bokeh DoF (f/1.6)",
            "Depth-Gated High-Frequency Spatial Attenuation",
            "Highlight Bokeh Thresholding (Zero Muddy Gray Blur)",
            "Shadow-Masked Silhouette Fresnel Rim Boost",
        ],
    },
    "atmospheric_depth_veil": {
        "name": "Aerial Perspective & Directional Froxel Depth Veil",
        "solves": "Pushes dense, chaotic backgrounds back in depth using physically grounded Rayleigh/Mie aerial perspective and luminance compression.",
        "shader_mode": 1,
        "parameters": {"aerial_veil_density": 0.42, "bg_contrast_scale": 0.62, "bg_luma_lift": 0.08, "froxel_scatter": 0.55},
        "techniques": [
            "Hillaire Aerial Perspective Depth-Contrast Compression",
            "Depth-Thresholded Froxel Mist Layering",
            "Background Value Grouping (Dark-on-Light or Light-on-Dark Separation)",
            "Subject Micro-Contrast Local Clarity Preservation",
        ],
    },
    "kuwahara_bilateral_bg_calm": {
        "name": "Depth-Gated Anisotropic Kuwahara / Bilateral Background Calming",
        "solves": "Eliminates distracting noisy micro-clutter in busy backgrounds by turning background high-frequency noise into cohesive painterly brush strokes while preserving full hero crispness.",
        "shader_mode": 2,
        "parameters": {"kuwahara_bg_radius": 6, "bilateral_depth_sigma": 0.12, "bg_freq_cutoff": 0.35, "hero_detail_preserve": 1.0},
        "techniques": [
            "Depth-Gated Anisotropic Kuwahara Background Simplification",
            "Edge-Preserving Joint Bilateral Noise Suppression",
            "Hero-Mask Frequency Protection (100% Eye/Hair/Surface Detail)",
            "Cohesive Painterly Background Color Harmonization",
        ],
    },
    "noisy_bg_auto_stabilize": {
        "name": "Noisy Background Stress-Test -> Karis + STBN + Bilateral De-Clutter",
        "solves": "Handles extreme high-frequency noisy backgrounds (dense foliage, flashing neon crowds, rain spray, specular cityscapes) without aliasing crawl, fireflies, or visual chaos.",
        "shader_mode": 3,
        "parameters": {"karis_firefly_clamp": 2.4, "stbn_temporal_blend": 0.88, "bg_despeckle_strength": 0.78, "bg_luma_suppress": 0.58},
        "techniques": [
            "Karis-Average Firefly & Specular Shimmer Suppression",
            "STBN Spatiotemporal Blue-Noise Dithered Stabilization",
            "Variance-Guided Background Clutter Attenuation",
            "Mip-Bias + Toksvig Specular AA Background Pre-Filtering",
            "Strong Subject Value & Edge Rim Lock",
        ],
    },
    "semantic_hair_alpha_matting": {
        "name": "Clean Hair-Strand Alpha Matting & Virtual Studio Plate Isolation",
        "solves": "Cleanly separates VTuber / digital-human hair strands and translucent fabrics from noisy webcam or real-world plates with zero green-halo fringe.",
        "shader_mode": 4,
        "parameters": {"alpha_to_coverage": True, "despill_strength": 0.85, "edge_relight_wrap": 0.38, "plate_blur_px": 14.0},
        "techniques": [
            "Strand-Preserving Alpha-to-Coverage & Trimap Hair Matting",
            "Background Spill-Suppression & Edge Color Decontamination",
            "Light-Wrap Boundary Integration (Zero Cutout Sticker Look)",
            "Syphon / Spout2 / NDI Premultiplied Alpha Compositing",
        ],
    },
    "chromatic_value_hierarchy": {
        "name": "Chromatic & Value Hierarchy Subject Isolation",
        "solves": "Uses complementary hue separation and strict background saturation/value compression so dense sci-fi or fantasy worlds stay rich yet effortlessly readable.",
        "shader_mode": 5,
        "parameters": {"bg_sat_compress": 0.55, "bg_val_compress": 0.65, "hue_opposition_deg": 155.0, "hero_chroma_boost": 1.12},
        "techniques": [
            "Complementary Key-vs-Background Color Script",
            "Depth-Driven Background Saturation & Value Compression",
            "Luminance Silhouette Anchoring (2.5:1 Hero/BG Contrast Ratio)",
            "Selective Filmic Color Grading Masks",
        ],
    },
    "shadow_bounce_grounding": {
        "name": "Contact-Shadow & Colored Bounce Environmental Grounding",
        "solves": "Prevents crisp subjects from looking detached or pasted over complex backgrounds by weaving real ambient occlusion, contact shadows, and colored bounce light.",
        "shader_mode": 6,
        "parameters": {"contact_shadow_len": 0.25, "ground_bounce_gain": 0.45, "gtao_radius": 0.85},
        "techniques": [
            "Screen-Space Contact Micro-Shadows",
            "XeGTAO Bent-Normal Ambient Grounding",
            "Environment-Sampled Colored Floor/Wall Bounce Radiance",
            "Depth-Matched Fog & Specular IBL Integration",
        ],
    },
    "parallax_multi_plane_stage": {
        "name": "2.5D Multi-Plane Depth-Parallax Stage Layering",
        "solves": "Organizes busy environments into 4 distinct depth bands (near/mid/far/sky) with progressive contrast falloff and gentle camera parallax — ideal for VTuber streams & stylized cinema.",
        "shader_mode": 7,
        "parameters": {"parallax_planes": 4, "plane_contrast_decay": [1.0, 0.78, 0.56, 0.38], "parallax_gain": 0.22},
        "techniques": [
            "4-Band Multi-Plane Depth-Parallax Composition",
            "Per-Plane Progressive Contrast & Detail Falloff",
            "Subtle Inertial Camera Parallax Tracking",
            "Curated Midground Framing Silhouettes",
        ],
    },
}

# ---------------------------------------------------------------------------
# 7 Foreground & Noisy-Foreground Control Strategies
# ---------------------------------------------------------------------------
FOREGROUND_CONTROLS: Dict[str, Dict[str, Any]] = {
    "clean_unobstructed_lens": {
        "name": "Clean Unobstructed Hero Optics",
        "solves": "Maximum clarity with subtle natural lens vignette and zero distracting foreground occluders.",
        "shader_mode": 0,
        "parameters": {"fg_density": 0.0, "focal_safe_zone_radius": 0.45, "fg_max_alpha": 0.0, "vignette_strength": 0.16},
        "techniques": [
            "Zero-Clutter Unobstructed Focal Plane",
            "Gentle Physical Cos^4 Optical Lens Vignette",
            "Clean Reactive Transparency Mask",
        ],
    },
    "soft_near_bokeh_petals_rain": {
        "name": "Soft Near-Field Bokeh Framing (Petals / Sparks / Rain)",
        "solves": "Adds rich depth parallax in front of the subject while strongly defocusing near-field elements and steering them outside the face/eye focal safe-zone.",
        "shader_mode": 1,
        "parameters": {"fg_density": 0.42, "near_coc_px": 28.0, "focal_safe_zone_radius": 0.38, "fg_max_alpha": 0.38},
        "techniques": [
            "Near-Field Large-CoC Out-of-Focus Foreground Bokeh",
            "Eye/Face Focal Safe-Zone Exclusion Field (Zero Landmark Blocking)",
            "Soft Depth-Faded Translucent Particles",
            "Reactive TAA Mask (Zero Foreground Motion Ghosting)",
        ],
    },
    "atmospheric_mist_wisps": {
        "name": "Low-Frequency Atmospheric Foreground Mist Wisps",
        "solves": "Weaves cinematic moving fog/steam wisps across the lower frame edges without hazing out high-frequency subject contrast.",
        "shader_mode": 2,
        "parameters": {"fg_density": 0.35, "mist_bottom_bias": 0.72, "focal_safe_zone_radius": 0.44, "fg_max_alpha": 0.28},
        "techniques": [
            "Curl-Advected Soft Foreground Mist Wisps",
            "Lower-Third / Frame-Edge Density Masking",
            "Depth-Fade Soft Intersection Blending",
            "Subject Local Contrast Protection",
        ],
    },
    "glass_raindrop_refraction": {
        "name": "Camera Lens / Window Glass Raindrop Refraction",
        "solves": "Creates tactile rainy atmosphere via subtle refractive bokeh droplets concentrated near frame margins while keeping the central viewport optically clear.",
        "shader_mode": 3,
        "parameters": {"fg_density": 0.48, "edge_ring_bias": 0.80, "refraction_ior": 1.333, "focal_safe_zone_radius": 0.36},
        "techniques": [
            "Margin-Biased Refractive Raindrop Heightfield",
            "Physical Defocused Wet-Glass Specular Micro-Beads",
            "Center-Cleared Optical Safe Aperture",
            "Animated Gravity Raindrop Trail Advection",
        ],
    },
    "noisy_fg_auto_clamped": {
        "name": "Noisy Foreground Stress-Test -> Safe-Zone + Alpha/Luma Auto-Clamping",
        "solves": "Tames chaotic, noisy foreground debris (heavy rainstorm, dense snow, sparks, foliage branches) by automatically defocusing, clamping luminance/alpha, masking out the focal safe-zone, and flagging TAA reactive masks.",
        "shader_mode": 4,
        "parameters": {"fg_density": 0.85, "focal_safe_zone_radius": 0.40, "fg_max_alpha": 0.32, "fg_luma_clamp": 1.35, "taa_reactive_weight": 0.95},
        "techniques": [
            "Automatic Focal Safe-Zone Occluder Repulsion & Fade",
            "Foreground Alpha & Karis Luminance Clamping (Kills Harsh Noise)",
            "Near-Plane Optical CoC Softening on Debris/Rain",
            "Per-Pixel TAA Reactive Mask (Zero Temporal Smear/Trails)",
            "STBN Spatiotemporal Blue-Noise Dithered Fade",
        ],
    },
    "foreground_vignette_framing": {
        "name": "Architectural / Botanical Silhouette Edge Framing",
        "solves": "Frames the outer 15% corners with soft dark out-of-focus foreground silhouettes (leaves, beams, railings) that draw the viewer's eye straight to the lit subject.",
        "shader_mode": 5,
        "parameters": {"fg_density": 0.32, "corner_frame_width": 0.16, "near_coc_px": 24.0, "fg_max_alpha": 0.55},
        "techniques": [
            "Soft Out-of-Focus Corner Silhouette Framing",
            "Dark-Foreground-to-Lit-Subject Tunnel Depth Cue",
            "Gentle Wind Sway on Botanical Framing Leaves",
        ],
    },
    "depth_faded_soft_particles": {
        "name": "Audio/Beat-Reactive Soft Volumetric Motes & Depth Fade",
        "solves": "Adds living dust motes, glowing embers, or phonk beat-reactive bokeh specks with guaranteed zero hard geometry clipping and clean depth fading.",
        "shader_mode": 6,
        "parameters": {"fg_density": 0.38, "depth_fade_dist": 0.35, "focal_safe_zone_radius": 0.36, "audio_react_gain": 0.30},
        "techniques": [
            "Soft Depth-Buffer Intersection Particle Fade",
            "Blue-Noise Jittered Dust Mote Light-Cone Catch",
            "Subtle Beat-Reactive Rim & Mote Luminance Pulse",
            "Center-Safe Density Falloff",
        ],
    },
}


def apply_lighting_and_composition(
    graph: RenderLayerGraph,
    lighting_id: str = "studio_beauty_three_point",
    bg_control_id: str = "optical_bokeh_separation",
    fg_control_id: str = "soft_near_bokeh_petals_rain",
) -> RenderLayerGraph:
    """
    Return a new RenderLayerGraph with the selected Lighting Rig, Noisy-Background Control,
    and Noisy-Foreground Control hot-inserted as dedicated intermediate sublayers!
    """
    if lighting_id not in LIGHTING_RIGS:
        raise ValueError(f"Unknown lighting_id '{lighting_id}'. Choices: {list(LIGHTING_RIGS.keys())}")
    if bg_control_id not in BACKGROUND_CONTROLS:
        raise ValueError(f"Unknown bg_control_id '{bg_control_id}'. Choices: {list(BACKGROUND_CONTROLS.keys())}")
    if fg_control_id not in FOREGROUND_CONTROLS:
        raise ValueError(f"Unknown fg_control_id '{fg_control_id}'. Choices: {list(FOREGROUND_CONTROLS.keys())}")

    g = copy.deepcopy(graph)
    rig = LIGHTING_RIGS[lighting_id]
    bg = BACKGROUND_CONTROLS[bg_control_id]
    fg = FOREGROUND_CONTROLS[fg_control_id]

    # Apply parameter overrides (never lowering high-craft floors)
    for k, v in rig.get("param_overrides", {}).items():
        if isinstance(v, (int, float)) and isinstance(g.global_params.get(k), (int, float)):
            g.global_params[k] = max(g.global_params[k], v)
        else:
            g.global_params[k] = v

    g.global_params["lighting_rig"] = lighting_id
    g.global_params["bg_noise_control"] = bg_control_id
    g.global_params["fg_noise_control"] = fg_control_id
    g.global_params["key_kelvin"] = rig["key_kelvin"]
    g.global_params["key_elevation_deg"] = rig["key_elevation_deg"]
    g.global_params["key_azimuth_deg"] = rig["key_azimuth_deg"]
    g.global_params["rim_intensity"] = rig["rim_intensity"]

    # Hot-insert Lighting Rig sublayer right after L04
    g.insert_sublayer(
        "L04",
        LayerNode(
            layer_id=f"L04B_LIGHT_{lighting_id[:12].upper()}",
            stage="LIGHTING_RIG",
            title=f"Dynamic Lighting Rig: {rig['name']}",
            techniques=list(rig["techniques"]),
            parameters={
                "key_kelvin": rig["key_kelvin"],
                "key_elevation_deg": rig["key_elevation_deg"],
                "key_azimuth_deg": rig["key_azimuth_deg"],
                "rim_intensity": rig["rim_intensity"],
                "volumetric_scatter": rig["volumetric_scatter"],
                "catchlight": rig["catchlight"],
            },
            shader_hooks=["evalDynamicLightingRig", "evalShadowMaskedRim"],
            notes=f"Hot-swapped lighting rig ({lighting_id}); catchlight={rig['catchlight']}.",
        ),
    )

    # Hot-insert Background Noise Control sublayer right after L05
    g.insert_sublayer(
        "L05",
        LayerNode(
            layer_id=f"L05B_BG_{bg_control_id[:12].upper()}",
            stage="BG_NOISE_CONTROL",
            title=f"Background Control: {bg['name']}",
            techniques=list(bg["techniques"]),
            parameters=dict(bg["parameters"]),
            shader_hooks=["applyBackgroundNoiseControl", "protectHeroSilhouette"],
            notes=bg["solves"],
        ),
    )

    # Hot-insert Foreground Noise & Framing Control sublayer right after L06
    g.insert_sublayer(
        "L06",
        LayerNode(
            layer_id=f"L06B_FG_{fg_control_id[:12].upper()}",
            stage="FG_NOISE_CONTROL",
            title=f"Foreground Control: {fg['name']}",
            techniques=list(fg["techniques"]),
            parameters=dict(fg["parameters"]),
            shader_hooks=["applyForegroundNoiseControl", "maskFocalSafeZone", "emitTAAReactiveMask"],
            notes=fg["solves"],
        ),
    )

    # Add anti-clutter / anti-noise negatives automatically
    for neg in (
        "chaotic noisy background competing with subject silhouette",
        "harsh noisy foreground occluders blocking eyes or focal landmarks",
        "firefly specular shimmer and temporal TAA ghosting",
        "flat unmotivated single-direction ambient lighting",
    ):
        if neg not in g.anti_slop_negatives:
            g.anti_slop_negatives.append(neg)

    g.harness_id = f"{g.harness_id}__{lighting_id[:10]}__{bg_control_id[:10]}__{fg_control_id[:10]}"
    return g


def generate_lighting_bg_fg_variations(
    base_graph: RenderLayerGraph,
    count: int = 12,
    seed: int = 2026,
    preferred_lighting: Optional[Sequence[str]] = None,
    preferred_bg: Optional[Sequence[str]] = None,
    preferred_fg: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Generate `count` maximally diverse, critic-verified multi-axis variations sweeping:
      - Dynamic Lighting Rigs (10 moods)
      - Background / Noisy-Background Control Strategies (8 strategies)
      - Foreground / Noisy-Foreground Framing & Auto-Clamping Strategies (7 strategies)
      - High-craft continuous parameter micro-variations (octaves, warp, rim, exposure, bokeh)
    """
    rng = random.Random(seed)
    lights = list(preferred_lighting) if preferred_lighting else list(LIGHTING_RIGS.keys())
    bgs = list(preferred_bg) if preferred_bg else list(BACKGROUND_CONTROLS.keys())
    fgs = list(preferred_fg) if preferred_fg else list(FOREGROUND_CONTROLS.keys())

    # Sort preferred lights so scope-matched rigs appear first while guaranteeing full diversity
    primary_sid = base_graph.scope_id.split("+")[0]
    lights_sorted = sorted(lights, key=lambda lid: (0 if primary_sid in LIGHTING_RIGS[lid]["best_for"] else 1, lid))

    variations: List[Dict[str, Any]] = []
    for idx in range(count):
        lid = lights_sorted[idx % len(lights_sorted)]
        bid = bgs[(idx * 3 + (idx // len(bgs))) % len(bgs)]
        fid = fgs[(idx * 2 + (idx // len(fgs))) % len(fgs)]

        g = apply_lighting_and_composition(base_graph, lid, bid, fid)
        # Subtle high-craft continuous parameter sweep (always above anti-slop floors)
        g.global_params["fractal_octaves"] = max(6, min(11, int(g.global_params.get("fractal_octaves", 8)) + rng.choice([-1, 0, 1])))
        g.global_params["domain_warp_strength"] = round(max(0.35, min(0.92, float(g.global_params.get("domain_warp_strength", 0.5)) + rng.uniform(-0.10, 0.14))), 3)
        g.global_params["key_azimuth_deg"] = round(float(g.global_params.get("key_azimuth_deg", 35.0)) + rng.uniform(-18.0, 18.0), 1)
        g.global_params["rim_intensity"] = round(max(0.75, float(g.global_params.get("rim_intensity", 1.3)) + rng.uniform(-0.18, 0.25)), 2)

        rep = g.evaluate()
        variations.append({
            "variation_id": f"LBF-{idx + 1:02d}",
            "lighting_id": lid,
            "lighting_name": LIGHTING_RIGS[lid]["name"],
            "bg_control_id": bid,
            "bg_control_name": BACKGROUND_CONTROLS[bid]["name"],
            "fg_control_id": fid,
            "fg_control_name": FOREGROUND_CONTROLS[fid]["name"],
            "key_kelvin": LIGHTING_RIGS[lid]["key_kelvin"],
            "key_elevation_deg": g.global_params["key_elevation_deg"],
            "key_azimuth_deg": g.global_params["key_azimuth_deg"],
            "rim_intensity": g.global_params["rim_intensity"],
            "fractal_octaves": g.global_params["fractal_octaves"],
            "domain_warp_strength": g.global_params["domain_warp_strength"],
            "tonemapper": g.global_params["tonemapper"],
            "fidelity": rep.to_dict(),
            "positive_prompt": g.render_prompt_stack(),
            "negative_prompt": g.render_negative_prompt(),
            "layer_count": len(g.layers),
        })

    variations.sort(key=lambda x: x["fidelity"]["overall_score"], reverse=True)
    return variations


if __name__ == "__main__":
    from harnesses.scope_harnesses import build_scope_harness
    g11 = build_scope_harness("11", style_tier="high_craft_vtuber_anime")
    vars12 = generate_lighting_bg_fg_variations(g11, count=12)
    print(f"Generated {len(vars12)} diverse Lighting x BG-Noise x FG-Noise variations for Scope 11:")
    for v in vars12:
        print(f"  {v['variation_id']} score={v['fidelity']['overall_score']:5.1f} pass={v['fidelity']['passed']} | {v['lighting_id']} | BG:{v['bg_control_id']} | FG:{v['fg_control_id']}")
