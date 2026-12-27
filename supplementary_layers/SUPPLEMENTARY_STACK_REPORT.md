# Supplementary Multi-Modal Guidance, Cinema Adjustments & Stack Composer Report

- **Generated (UTC):** `2026-12-27T20:59:40.052932+00:00`
- **Scene Grid Resolution:** `48x48` (`hyperreal_heightfield` + `hyperreal_anisotropic_signal` + `overhanging_arch_sdf`)
- **Total Benchmark Runtime:** `5268.25 ms` (100% Pure Python 3 Stdlib)
- **Guidance Channels:** `7/7 PASS` (`all_passed=True`)
- **Cinema/Neural Adjustments:** `10/10 ACTIVE` (`10-stage chain=249.82 ms`)
- **Signature End-to-End Presets:** `6/6 PASS` (`100%` Weighted Fidelity Critic PASS)
- **Sibling Integration Status:** `lenses_and_optics=True`, `transformers_and_adapters=True`

---

## 1. Seven Multi-Modal Guided Control & Conditioning Channels

| # | Channel ID | Control Mode | Key Measured Telemetry | Runtime | Status |
|---|---|---|---|---|---|
| 1 | `depth_z_parallax_guide` | `metric_depth_multilayer_z_lock` | depth_lock_mae=`0.00189` (0.0605m), parallax=`99.66%`, overhangs=`229px` | `6.36 ms` | **PASS** |
| 2 | `normal_curvature_guide` | `tangent_normal_mean_curvature_projection` | normal_cosine_sim=`0.9963` (ridge=`0.9981`), curv_pres=`99.61%` | `12.5 ms` | **PASS** |
| 3 | `multiscale_ridge_edge_guide` | `multiscale_sobel_hessian_ridge_lock` | edge_recall=`96.25%`, sharpness=`0.859` (+131.11%) | `150.14 ms` | **PASS** |
| 4 | `semantic_safe_zone_mask_guide` | `semantic_hero_safe_zone_fg_bg_gate` | hero_snr_gain=`+9.12 dB`, fg_violation=`0.0%`, bg_atten=`76.89%` | `73.32 ms` | **PASS** |
| 5 | `relighting_hdri_shadow_guide` | `physical_hdri_3point_raymarched_shadow_steer` | light_align=`0.9946`, shadow_iou=`0.9615`, contrast=`3.1x` | `32.08 ms` | **PASS** |
| 6 | `dual_negative_cfg_anti_slop_guide` | `per_depth_dual_negative_cfg_schedule` | anti_slop_margin=`0.6942`, oversat_prevented=`88.58%`, psnr_gain=`+10.61 dB` | `57.52 ms` | **PASS** |
| 7 | `wind_fluid_flow_field_guide` | `divergence_free_curl_noise_velocity_field` | max_divergence=`3.775e-15`, flow_coherence=`0.965`, adv_stab=`0.999` | `155.1 ms` | **PASS** |

---

## 2. Ten Cinema & Neural Adjustment Operators

| Pipeline Order | Adjustment ID | Stage | RMS RGB Delta | Mean Luma Delta | Runtime | Active |
|---|---|---|---|---|---|---|
| 1 | `wetness_clearcoat_boost` | `pre_tonemap_material` | `0.04369` | `-0.03566` | `3.7 ms` | **YES** |
| 2 | `subsurface_scatter_warmth` | `pre_tonemap_material` | `0.02918` | `+0.01547` | `1.75 ms` | **YES** |
| 3 | `depth_aerial_haze` | `pre_tonemap_atmosphere` | `0.03971` | `-0.00022` | `5.04 ms` | **YES** |
| 4 | `per_depth_style_mixer` | `pre_tonemap_style` | `0.02167` | `+0.00867` | `46.29 ms` | **YES** |
| 5 | `optical_halation_bloom` | `pre_tonemap_optics` | `0.01651` | `+0.00735` | `25.17 ms` | **YES** |
| 6 | `local_laplacian_micro_contrast` | `pre_tonemap_detail` | `0.01009` | `+0.00084` | `16.28 ms` | **YES** |
| 7 | `bg_fg_noise_cleanliness_gate` | `pre_tonemap_cleanliness` | `0.04409` | `+0.00192` | `18.65 ms` | **YES** |
| 8 | `aces2_agx_tonemap` | `display_tonemap` | `0.35086` | `+0.33642` | `7.64 ms` | **YES** |
| 9 | `split_toning_3way` | `post_tonemap_grade` | `0.00565` | `+0.00021` | `5.35 ms` | **YES** |
| 10 | `film_sensor_photon_grain` | `post_tonemap_sensor` | `0.00554` | `-0.00025` | `24.21 ms` | **YES** |

---

## 3. Six Signature End-to-End Supplementary Stack Presets

| Preset | Base Arch | Scoring Profile | Hero Sharpness | BG Clutter Red. | DR (Stops) | Temporal Stab. | Anti-Slop Margin | Critic Score & Grade |
|---|---|---|---|---|---|---|---|---|
| `ue5_rain_basalt_canyon` | `Arch 10+14` | `unreal_engine_hyperreal` | `+56.19%` | `-51.14%` | `7.19` | `0.9421` | `0.8268` | **100.0 (`PLATINUM_CRAFT`)** |
| `cinema_35mm_nocturnal_street` | `Arch 11+08` | `real_video_cinema` | `+62.14%` | `-63.58%` | `11.09` | `0.9528` | `0.8139` | **100.0 (`PLATINUM_CRAFT`)** |
| `vtuber_high_craft_studio` | `Arch 10+13` | `high_craft_vtuber_anime` | `+84.22%` | `-47.45%` | `15.6` | `0.8709` | `0.821` | **100.0 (`PLATINUM_CRAFT`)** |
| `gigascale_overhang_nbvh_pathtrace` | `Arch 09+12` | `unreal_engine_hyperreal` | `+65.52%` | `-36.27%` | `7.42` | `0.9074` | `0.8352` | **100.0 (`PLATINUM_CRAFT`)** |
| `world_physics_flow_explorer` | `Arch 11+14` | `creative_explorer_flexible` | `+58.24%` | `-63.98%` | `7.44` | `0.8959` | `0.8388` | **100.0 (`PLATINUM_CRAFT`)** |
| `depth_split_style_swap_lab` | `Arch 10+14` | `realtime_webgpu_interactive` | `+115.65%` | `-30.83%` | `15.91` | `0.9258` | `0.8027` | **100.0 (`PLATINUM_CRAFT`)** |

### Preset Layer Breakdown & Non-Negotiable Anti-Slop Verification

#### `ue5_rain_basalt_canyon` — `PLATINUM_CRAFT` (100.0/100)
- **Description:** UE5.5+ Rain-Soaked Basalt Canyon: Arch 10 + 14 + Anamorphic + Grazing Fresnel + Per-Depth Cross-Attention + Depth/Normal/Relight Guided.
- **Architectures:** Per-Depth Multi-Layer Substrate / OpenPBR Appearance Engine, Adaptive Multi-Scale Layer-Between-Layer Style & Variation Composer
- **Lenses:** `anamorphic_2x_cinema` (sibling_lens_registry), `grazing_fresnel_clearcoat` (sibling_lens_registry)
- **Transformers:** `per_depth_cross_attention` (sibling_transformer_registry)
- **Guides:** `depth_z_parallax_guide`, `normal_curvature_guide`, `relighting_hdri_shadow_guide`
- **Adjustments (7):** `wetness_clearcoat_boost`, `depth_aerial_haze`, `local_laplacian_micro_contrast`, `bg_fg_noise_cleanliness_gate`, `aces2_agx_tonemap`, `split_toning_3way`, `film_sensor_photon_grain`
- **Safety Guards:** `fg_occlusion_violation_pct=0.0%`, `unclipped_pixels=97.14%`, `hard_rejections=0`

#### `cinema_35mm_nocturnal_street` — `PLATINUM_CRAFT` (100.0/100)
- **Description:** Real-Video 35mm Nocturnal Cinema Street: Arch 11 + 08 + Scheimpflug + Halation + Temporal Transformer + Dual-Negative CFG.
- **Architectures:** World-Physics Temporal Radiance & Live-Action Optical Flow Engine, 4-Cascade Radiance Cascades GI + Variance-Guided ReSTIR & VRS
- **Lenses:** `scheimpflug_tilt_shift` (sibling_lens_registry), `macro_diopter_shallow_dof` (sibling_lens_registry)
- **Transformers:** `temporal_flow_consistency_transformer` (sibling_transformer_registry)
- **Guides:** `dual_negative_cfg_anti_slop_guide`, `relighting_hdri_shadow_guide`, `multiscale_ridge_edge_guide`
- **Adjustments (8):** `wetness_clearcoat_boost`, `depth_aerial_haze`, `optical_halation_bloom`, `local_laplacian_micro_contrast`, `bg_fg_noise_cleanliness_gate`, `aces2_agx_tonemap`, `split_toning_3way`, `film_sensor_photon_grain`
- **Safety Guards:** `fg_occlusion_violation_pct=0.0%`, `unclipped_pixels=98.83%`, `hard_rejections=0`

#### `vtuber_high_craft_studio` — `PLATINUM_CRAFT` (100.0/100)
- **Description:** Anti-Robotic High-Craft VTuber Studio Portrait: Arch 10 + 13 + Foveated Saliency + Zero-Init LoRA + Semantic Safe-Zone & SSS Guided.
- **Architectures:** Per-Depth Multi-Layer Substrate / OpenPBR Appearance Engine, Anti-Robotic Expressive Character / High-Craft VTuber & MetaHuman Rig
- **Lenses:** `foveated_saliency_neural` (sibling_lens_registry)
- **Transformers:** `zero_init_lora_style_adapter` (sibling_transformer_registry), `semantic_pbr_palette_transformer` (sibling_transformer_registry)
- **Guides:** `semantic_safe_zone_mask_guide`, `normal_curvature_guide`, `multiscale_ridge_edge_guide`
- **Adjustments (6):** `subsurface_scatter_warmth`, `per_depth_style_mixer`, `local_laplacian_micro_contrast`, `bg_fg_noise_cleanliness_gate`, `aces2_agx_tonemap`, `split_toning_3way`
- **Safety Guards:** `fg_occlusion_violation_pct=0.0%`, `unclipped_pixels=95.88%`, `hard_rejections=0`

#### `gigascale_overhang_nbvh_pathtrace` — `PLATINUM_CRAFT` (100.0/100)
- **Description:** Giga-Scale 3D Overhang NBVH Path-Tracing: Arch 09 + 12 + Wavelet Inspector + Bi-Dir Geo/Light Co-Attention + Depth/Normal/Relight Guided.
- **Architectures:** Neural BVH (NBVH) Giga-Scale 3D Overhang Path-Tracing Engine, Sparse Giga-DAG Bidirectional Geometry-Light Transport Engine
- **Lenses:** `wavelet_frequency_inspector` (sibling_lens_registry)
- **Transformers:** `bidirectional_geo_light_coattention` (sibling_transformer_registry)
- **Guides:** `depth_z_parallax_guide`, `normal_curvature_guide`, `relighting_hdri_shadow_guide`
- **Adjustments (5):** `depth_aerial_haze`, `local_laplacian_micro_contrast`, `bg_fg_noise_cleanliness_gate`, `aces2_agx_tonemap`, `split_toning_3way`
- **Safety Guards:** `fg_occlusion_violation_pct=0.0%`, `unclipped_pixels=98.96%`, `hard_rejections=0`

#### `world_physics_flow_explorer` — `PLATINUM_CRAFT` (100.0/100)
- **Description:** World-Physics Curl-Flow Atmospheric Explorer: Arch 11 + 14 + Spectral Aerial + Triplane-Octree Bridge + Wind/Fluid Flow-Field Guided.
- **Architectures:** World-Physics Temporal Radiance & Live-Action Optical Flow Engine, Adaptive Multi-Scale Layer-Between-Layer Style & Variation Composer
- **Lenses:** `spectral_dispersion_aerial` (sibling_lens_registry)
- **Transformers:** `triplane_to_octree_bridge` (sibling_transformer_registry)
- **Guides:** `wind_fluid_flow_field_guide`, `depth_z_parallax_guide`, `semantic_safe_zone_mask_guide`
- **Adjustments (7):** `wetness_clearcoat_boost`, `subsurface_scatter_warmth`, `depth_aerial_haze`, `local_laplacian_micro_contrast`, `bg_fg_noise_cleanliness_gate`, `aces2_agx_tonemap`, `film_sensor_photon_grain`
- **Safety Guards:** `fg_occlusion_violation_pct=0.0%`, `unclipped_pixels=99.74%`, `hard_rejections=0`

#### `depth_split_style_swap_lab` — `PLATINUM_CRAFT` (100.0/100)
- **Description:** Depth-Split Multi-Aesthetic Swap Lab: Arch 10 + 14 + Stochastic Critic Lens + Per-Depth Style Mixer (L0-L2 Real-Video + L3-L5 UE5 + L6-L9 Tactile Craft).
- **Architectures:** Per-Depth Multi-Layer Substrate / OpenPBR Appearance Engine, Adaptive Multi-Scale Layer-Between-Layer Style & Variation Composer
- **Lenses:** `stochastic_sample_weight_critic` (sibling_lens_registry)
- **Transformers:** `per_depth_cross_attention` (sibling_transformer_registry), `zero_init_lora_style_adapter` (sibling_transformer_registry)
- **Guides:** `dual_negative_cfg_anti_slop_guide`, `multiscale_ridge_edge_guide`, `semantic_safe_zone_mask_guide`
- **Adjustments (6):** `per_depth_style_mixer`, `optical_halation_bloom`, `local_laplacian_micro_contrast`, `bg_fg_noise_cleanliness_gate`, `aces2_agx_tonemap`, `split_toning_3way`
- **Safety Guards:** `fg_occlusion_violation_pct=0.0%`, `unclipped_pixels=93.71%`, `hard_rejections=0`

---

## 4. Sample Exported GLSL Uniform Block (`ue5_rain_basalt_canyon`)

```glsl
// Auto-generated SupplementaryStackComposer GLSL Block — ue5_rain_basalt_canyon
// Base Arch: 10+14 | Profile: unreal_engine_hyperreal
layout(std140, binding = 7) uniform SupplementaryStackUniforms {
    vec4 uExposurePunchTonemap;   // x=exposureEV(0.550), y=punch(1.120), z=curveMode(0), w=microClarity(0.720)
    vec4 uWetnessSSSParams;       // x=wetness(0.780), y=ior(1.520), z=sssStrength(0.000), w=halation(0.000)
    vec4 uHazeCleanGrainParams;   // x=hazeDensity(0.400), y=bgCalm(0.800), z=fgCeil(0.880), w=grainAmt(0.0180)
    vec4 uDualNegCFGSchedule;     // x=L0_L2(7.50), y=L3_L4(5.00), z=L5_L6(3.20), w=splitStrength(0.340)
    vec4 uDepthStyleMacro;        // rgb=(ue5, real_video, vtuber_craft) for L0-L2
    vec4 uDepthStyleMid;          // rgb=(ue5, real_video, vtuber_craft) for L3-L5
    vec4 uDepthStyleMicro;        // rgb=(ue5, real_video, vtuber_craft) for L6-L9
};

// Split-Toning Wheels: shadow=vec3(0.850, 0.950, 1.140), mid=vec3(1.000, 1.000, 1.000), highlight=vec3(1.090, 1.020, 0.910)

// --- Active Lens Hooks ---
// GLSL 300 es — Anamorphic 2x Cinema Lens Hook
vec3 lensAnamorphic2xCinema(sampler2D uColorTex, sampler2D uDepthTex, vec2 uv, vec2 texel, float strength) {
    vec2 ndc = uv * 2.0 - 1.0;
    float r2 = dot(ndc, ndc);
    vec2 wuv = (ndc * (1.0 + 0.032 * strength * r2)) * 0.5 + 0.5;
    float z = texture(uDepthTex, wuv).r;
    float coc = clamp((max(0.0, abs(z - 0.48) - 0.10)) * 5.8, 0.0, 2.6) * strength;
    vec2 anam = vec2(coc * 0.58, coc * 1.16) * texel;
    vec3 acc = vec3(0.0);
    float wSum = 0.0;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            vec2 off = vec2(float(i), float(j)) * 0.5;
            if (dot(off, off) > 1.0) continue;
            if (length(ndc) > 0.35 && dot(off, ndc) < -0.55) continue; // cat's-eye clip
            vec3 s = texture(uColorTex, wuv + off * anam).rgb;
            float wt = 1.0 + 0.35 * dot(s, vec3(0.2126, 0.7152, 0.0722));
            acc += s * wt; wSum += wt;
        }
    }
    vec3 col = (acc / max(wSum, 1e-4)) * clamp(1.0 - 0.24 * strength * r2 * 0.55, 0.55, 1.0);
    vec3 streak = vec3(0.0);
    for (int k = -8; k <= 8; ++k) {
        vec3 s = texture(uColorTex, wuv + vec2(float(k) * texel.x, 0.0)).rgb;
        float lum = dot(s, vec3(0.2126, 0.7152, 0.0722));
        float g = max(0.0, lum - 0.78) / 0.22;
        float eCyan = exp(-abs(float(k)) * 0.24);
        float eAmb = exp(-abs(float(k)) * 0.13) * 0.32;
        streak += g * (vec3(0.14, 0.76, 1.0) * eCyan + vec3(0.92, 0.56, 0.16) * eAmb);
    }
    return clamp(col + streak * 0.17 * strength, 0.0, 1.0);
}
// GLSL 300 es — Grazing Schlick Fresnel + Toksvig Specular AA Clearcoat Hook
vec3 lensGrazingFresnelClearcoat(sampler2D uColorTex, sampler2D uHeightTex, vec2 uv, vec2 texel, float strength) {
    float hx = (texture(uHeightTex, uv + vec2(texel.x, 0.0)).r - texture(uHeightTex, uv - vec2(texel.x, 0.0)).r) * 1.4;
    float hy = (texture(uHeightTex, uv + vec2(0.0, texel.y)).r - texture(uHeightTex, uv - vec2(0.0, texel.y)).r) * 1.4;
    vec3 N = normalize(vec3(-hx, -hy, 1.0));
    vec3 V = normalize(vec3(-(uv.x - 0.5) * 0.65, 0.58 - (uv.y - 0.5) * 0.45, 0.62));
    vec3 L = normalize(vec3(0.58, -0.52, 0.626));
    vec3 H = normalize(V + L);
    float ndotv = clamp(dot(N, V), 0.001, 1.0);
    float F = 0.04 + 0.96 * pow(1.0 - ndotv, 5.0);
    // Toksvig normal variance damping from local derivative length
    float nLen = clamp(1.0 - 0.18 * (hx * hx + hy * hy), 0.72, 0.9999);
    float s0 = 100.0;
    float tok = nLen / (nLen + s0 * (1.0 - nLen));
    float sEff = max(2.0, s0 * tok);
    float spec = ((sEff + 2.0) * 0.125) * pow(max(dot(N, H), 0.0), sEff) * F * (0.45 + 0.55 * tok);
    vec3 c = texture(uColorTex, uv).rgb;
    vec3 sheen = F * 0.28 * 0.55 * strength * vec3(0.72, 0.86, 1.05);
    return clamp(c * (1.0 - 0.12 * F * strength) + sheen + min(0.55, spec * 0.55 * strength) * vec3(1.0, 0.94, 0.85), 0.0, 1.0);
}

// --- Active Guidance Hooks ---
vec2 guideDepthParallax(vec2 uv, float rawZ, sampler2D uDepthFront, sampler2D uDepthOverhang, float uLockStrength) {
    float zF = texture(uDepthFront, uv).r;
    float zB = texture(uDepthOverhang, uv).r;
    float lockedZ = mix(rawZ, zF, clamp(uLockStrength, 0.55, 1.0));
    return vec2(lockedZ, max(zB, lockedZ + 0.02));
}
vec3 guideNormalCurvature(vec3 nPred, vec3 nRef, float meanCurv, float uStrength) {
    float ridgeBoost = clamp(abs(meanCurv) * 1.45, 0.0, 0.25);
    float w = clamp(uStrength + ridgeBoost, 0.50, 0.99);
    return normalize(mix(normalize(nPred), normalize(nRef), w));
}
vec3 guideRelightHDRI(vec3 albedo, vec3 nrm, vec3 Lkey, vec3 Lrim, float softShadow, float skyAO, float uStrength) {
    float ndl = max(dot(nrm, Lkey), 0.0) * softShadow;
    float rim = pow(1.0 - max(nrm.z, 0.0), 3.0) * max(dot(nrm, Lrim) * 0.5 + 0.5, 0.0);
    vec3 irr = vec3(1.25, 1.06, 0.88) * ndl + vec3(0.32, 0.46, 0.68) * skyAO + vec3(0.75, 0.88, 1.15) * rim * 0.45;
    return mix(albedo, albedo * irr, uStrength);
}

// --- Active Adjustment Hooks ---
vec3 adjWetnessClearcoat(vec3 col, vec3 nrm, float wetness, float porosity) {
    vec3 darkAlb = pow(max(col, 1e-4), vec3(1.0 + porosity * wetness * 0.65));
    float fres = 0.04 + 0.96 * pow(1.0 - max(nrm.z, 0.0), 5.0);
    return darkAlb + vec3(0.88, 0.94, 1.0) * fres * wetness * 0.42;
}
vec3 adjDepthAerialHaze(vec3 col, float zNorm, float hVal, float density, vec3 inscatter) {
    float opticalDepth = max(0.0, zNorm - 0.18) * density * (1.0 + 0.35 * (1.0 - hVal));
    vec3 T = exp(-opticalDepth * vec3(0.78, 0.94, 1.18));
    return col * T + inscatter * (1.0 - T);
}
vec3 adjLocalLaplacianClarity(vec3 col, vec3 edgeAwareMean, float strength) {
    vec3 d = col - edgeAwareMean;
    vec3 mapped = d / (1.0 + abs(d) * 3.5);
    return max(vec3(0.0), col + mapped * strength);
}
vec3 adjBgFgCleanlinessGate(vec3 col, vec3 bgSmooth, float mHero, float mBg, float mFg, float ceilFg) {
    vec3 c = mix(col, bgSmooth, mBg * (1.0 - mHero) * 0.80);
    float fgGate = mFg * (1.0 - step(0.05, mHero));
    return mix(c, min(c, vec3(ceilFg)), fgGate);
}
vec3 adjAces2AgxTonemap(vec3 hdr, float ev, float punch) {
    vec3 x = max(hdr * exp2(ev), vec3(0.0));
    vec3 mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    return pow(clamp(mapped, 0.0, 1.0), vec3(1.0 / max(punch, 0.5)));
}
vec3 adjSplitToning3Way(vec3 col, vec3 shTint, vec3 midTint, vec3 hiTint, float strength) {
    float l = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float wSh = pow(1.0 - smoothstep(0.05, 0.48, l), 2.0);
    float wHi = pow(smoothstep(0.45, 0.92, l), 2.0);
    vec3 wheel = shTint * wSh + midTint * max(0.0, 1.0 - wSh - wHi) + hiTint * wHi;
    return clamp(mix(col, col * wheel, strength), 0.0, 1.0);
}
vec3 adjPhotonGrain35mm(vec3 col, vec2 px, float amount, float frame) {
    float l = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float sigma = amount * sqrt(max(l * (1.0 - l), 0.0) + 0.04) * (1.0 - 0.55 * l * l);
    float n = fract(sin(dot(px + frame, vec2(12.9898, 78.233))) * 43758.5453) * 2.0 - 1.0;
    return clamp(col + vec3(n * sigma), 0.0, 1.0);
}
```
