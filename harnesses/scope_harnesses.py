#!/usr/bin/env python3
"""
All 11 Custom Scope Harnesses (Domains 01-11, including High-Craft VTuber / Anime Digital Humans)
plus Cross-Scope Intelligent Multi-Layer Composer (`compose_scopes`).

Every harness enforces strict Anti-Robotic, Anti-Low-Poly, High-Fractal craft quality standards.
"""
from __future__ import annotations

import copy
import json
from typing import Any, Dict, List, Sequence

from harnesses.layer_graph import LayerNode, RenderLayerGraph

UNIVERSAL_ANTI_SLOP_NEGATIVES = [
    "low-poly",
    "faceted blocky geometry",
    "primitive cubes or spheres",
    "robotic stiff pose",
    "stiff linear joint keyframes",
    "flat shaded plastic surfaces",
    "single-octave smooth noise",
    "low-fractal blobby terrain",
    "uncanny dead stare",
    "uniform roughness without micro-detail",
    "harsh aliased edges",
    "unblended UV seams",
]


def _base_procedure(scope_id: str, scope_name: str, verify_metric: str) -> List[Dict[str, str]]:
    return [
        {
            "step": "01_PREFLIGHT",
            "title": "Workspace, Hardware & Synonym Expansion Preflight",
            "action": f"Load Scope {scope_id} ({scope_name}) synonym graph, verify GPU/VRAM/disk budget, lock target color space (Linear/ACEScg), and assert Anti-Slop Negative Guards.",
        },
        {
            "step": "02_HIGH_DENSITY_GEOMETRY",
            "title": "Establish High-Subdivision / Organic Silhouette Baseline",
            "action": "Reject coarse low-poly base primitives. Enforce Catmull-Clark/OpenSubdiv >=3, Nanite/Tessellation, MikkTSpace weighted normals, or high-density strand/ArtMesh silhouettes.",
        },
        {
            "step": "03_FRACTAL_AND_MICRO_DETAIL",
            "title": "Stack Multi-Octave Fractal & Micro-Indentation Sublayers",
            "action": "Apply >=6-octave domain-warped fBm/Worley/erosion harmonics plus POM/Cone-Step/VDM micro-indentations and Reoriented Normal Mapping (RNM) micro-detail.",
        },
        {
            "step": "04_NEURAL_AND_PBR_MATERIAL",
            "title": "Bind Multi-Layer PBR / Anime-PBR / Neural Appearance Fields",
            "action": "Attach >=4 material sublayers (base, micro-roughness/cavity, SSS or anisotropic angel-ring/sheen, clearcoat/wetness) with Toksvig/Kaplanyan-Hill Specular AA or SIREN neural residuals.",
        },
        {
            "step": "05_LIGHTING_VOLUMETRICS_PHYSICS",
            "title": "Integrate Multi-Bounce GI, Volumetrics & Secondary Organic Physics",
            "action": "Enable soft penumbra shadows, GI/IBL/sky atmosphere, froxel volumetrics, and secondary XPBD/SpringBone/wind/fluid motion so zero elements look frozen or robotic.",
        },
        {
            "step": "06_SUBLAYER_INSERTION",
            "title": "Hot-Insert Custom Intermediate Refinement Sublayers",
            "action": "Use `RenderLayerGraph.insert_sublayer()` or `DynamicNeuralFieldMLP.insert_residual_sublayer()` to inject domain-specific corrective passes (e.g., cornea caustics, wet specular glints, edge curvature wear) without disturbing verified base layers.",
        },
        {
            "step": "07_CRITIC_AND_NEURAL_OPTIMIZATION",
            "title": "Run FidelityCritic Gate & AdaptiveNeuralController Sweep",
            "action": f"Evaluate all 6 fidelity dimensions (must clear overall >=82 and 0 hard rejections). Run surrogate-guided evolutionary mutations to emit Pareto-diverse passing variations measured via {verify_metric}.",
        },
        {
            "step": "08_EXPORT_AND_PUBLISH",
            "title": "Export Multi-Engine Artifacts, Shaders & Verification Receipts",
            "action": "Export GLSL/WGSL/PyTorch code, engine-specific prompts, deterministic seeds, visual contact proofs, and SHA-256 verification receipts.",
        },
    ]


def build_scope_harness(scope_id: str, style_tier: str = "photoreal_aaa") -> RenderLayerGraph:
    sid = str(scope_id).zfill(2)

    specs: Dict[str, Dict[str, Any]] = {
        "01": {
            "name": "PBR Multi-Layer Material, Texture Map & Virtual-Texturing Harness",
            "desc": "High-craft multi-channel PBR material synthesis with zero visible tiling, micro-variation masks, OpenPBR/Substrate layering, and calibrated delighting.",
            "char": False,
            "verify": "Delta-E CIE2000 albedo calibration, texel density uniformity, zero UV seam discontinuity",
            "params": {
                "fractal_octaves": 8, "domain_warp_strength": 0.48, "micro_detail_frequency": 20.0,
                "subdivision_level": 4, "pom_steps": 48, "displacement_strength": 0.25,
                "silhouette_continuity_g2": 0.92, "secondary_physics_layers": 2,
                "micro_motion_richness": 0.65, "facial_blendshape_count": 0,
                "material_sublayers": 7, "subsurface_scatter_weight": 0.35,
                "specular_aa_strength": 0.90, "volumetric_samples": 36, "gi_bounces": 3,
                "tonemapper": "Khronos PBR Neutral",
            },
            "layers": [
                LayerNode("L01", "GEOMETRY", "Calibrated High-Density Material Mesh & UDIM Layout", ["UDIM Multi-Tile UV", "MikkTSpace Tangent Basis", "Texel Density Lock", "OpenSubdiv Adaptive Patch"], {"udim_tiles": 4, "texel_px_per_m": 1024}, ["mikktspace"]),
                LayerNode("L02", "MICRO_DETAIL", "Tiling-Eliminated Macro/Micro Surface Maps", ["Stochastic Hex-Tiling", "Histogram-Preserving Blending", "Triplanar Mapping", "Curvature & Cavity Masks", "Edge-Wear & Dirt Grunge Masks"], {"hex_blend_contrast": 0.72}, ["hexTileSample", "triplanarGrad"]),
                LayerNode("L03", "MATERIAL", "OpenPBR / UE5 Substrate Multi-Slab Material Stack", ["OpenPBR Surface", "UE5 Substrate Slab BSDF", "Packed ORM/MRAO Maps", "Bent Normal Map", "Clearcoat & Iridescence Thin-Film", "Toksvig Specular AA"], {"slabs": 3, "f0_dielectric": 0.04}, ["evalOpenPBR", "toksvigRoughness"]),
                LayerNode("L04", "LIGHTING", "Calibrated HDR IBL & Multi-Bounce Lookdev Rig", ["Split-Sum IBL", "Multi-Scattering IBL Energy Compensation", "Macbeth ColorChecker Calibration", "Bent-Normal Specular Occlusion"], {"env_res": 2048}, ["evalIBLMultiScatter"]),
                LayerNode("L05", "VOLUMETRICS", "Subtle Studio Air Depth & Wetness Porosity", ["Porosity Roughness Darkening", "Height-Lerp Puddle Blending", "Aerial Perspective Micro-Haze"], {"wetness": 0.35}, ["applyPorosityWetness"]),
                LayerNode("L06", "MOTION", "Dynamic Environmental Surface Weathering", ["Animated Rain-Streak Flowmap", "Runtime Virtual Texturing RVT Blend"], {"flow_speed": 0.2}, ["sampleDualFlowmap"]),
                LayerNode("L07", "POSTFX", "Color-Managed Lookdev Optics", ["ACEScg Working Space", "Khronos PBR Neutral Tonemapper", "Subtle Dual-Kawase Bloom", "TAA / DLAA"], {"ev100": 0.0}, ["tonemapPBRNeutral"]),
            ],
        },
        "02": {
            "name": "Deep Surface Indentations, Microgeometry, Displacement & Glint Harness",
            "desc": "True geometric & parallax surface indentations (cracks, chisel marks, carved relief, micro-scratches, pores) with Hardware DMM/Tessellation, POM, and sparkling micro-glints.",
            "char": False,
            "verify": "POM silhouette error, normal-variance specular AA stability, displacement crack-free audit",
            "params": {
                "fractal_octaves": 9, "domain_warp_strength": 0.62, "micro_detail_frequency": 24.0,
                "subdivision_level": 5, "pom_steps": 64, "displacement_strength": 0.45,
                "silhouette_continuity_g2": 0.96, "secondary_physics_layers": 2,
                "micro_motion_richness": 0.70, "facial_blendshape_count": 0,
                "material_sublayers": 6, "subsurface_scatter_weight": 0.30,
                "specular_aa_strength": 0.95, "volumetric_samples": 40, "gi_bounces": 3,
                "tonemapper": "ACES 2.0",
            },
            "layers": [
                LayerNode("L01", "GEOMETRY", "Adaptive Subdivision, Nanite Tessellation & Hardware DMM", ["Nanite Displacement", "Hardware Displaced Micro-Meshes DMM", "Crack-Free Adaptive Tessellation", "Opacity Micro-Maps OMM"], {"max_disp_cm": 6.5}, ["evalDMM", "tessEdgeFactor"]),
                LayerNode("L02", "MICRO_DETAIL", "Deep Indentation POM, Cone-Step & Reoriented Micro-Normals", ["Parallax Occlusion Mapping POM", "Relaxed Cone Step Mapping RCSM", "POM Soft Self-Shadowing", "Pixel Depth Offset PDO", "Vector Displacement Mapping VDM", "Reoriented Normal Mapping RNM"], {"pom_steps": 64, "shadow_steps": 24}, ["raymarchPOM", "blendRNM"]),
                LayerNode("L03", "MATERIAL", "Microfacet Energy Compensation & Stochastic Glints", ["Anisotropic GGX", "Kulla-Conty Multiple-Scattering Microfacet", "Chermain/Yan Specular Micro-Glints", "Kaplanyan-Hill Geometric Specular AA", "LEAN/LEADR Mapping", "DBuffer Impact & Scratch Decals"], {"glint_density": 1e5}, ["evalGlintBRDF", "kullaContyComp"]),
                LayerNode("L04", "LIGHTING", "Raking Grazing Light & Contact Micro-Shadowing", ["Screen-Space Contact Shadows", "PCSS Variable Penumbra", "Virtual Shadow Maps", "GTAO Cavity Occlusion"], {"contact_steps": 16}, ["traceContactShadow"]),
                LayerNode("L05", "VOLUMETRICS", "Cavity Moisture & Fine Dust Scattering", ["Height-Masked Cavity Wetness", "Froxel Micro-Dust Scattering"], {"cavity_wetness": 0.4}, ["cavityDustScatter"]),
                LayerNode("L06", "MOTION", "Dynamic Indentation & Wear Response", ["Runtime SDF Surface Carving", "Deformable Footprint/Track Heightfield"], {"carve_res": 1024}, ["sdfCarveUpdate"]),
                LayerNode("L07", "POSTFX", "Crisp Anti-Aliased Micro-Detail Preservation", ["Temporal Super Resolution TSR", "Contrast Adaptive Sharpening RCAS", "ACES 2.0 Tonemapper"], {"rcas_sharpness": 0.35}, ["applyRCAS"]),
            ],
        },
        "03": {
            "name": "High-Fractal Procedural Noise, Geomorphology Erosion & PCG World Harness",
            "desc": "Multi-octave domain-warped procedural terrain, hydraulic/thermal/aeolian erosion, STBN blue-noise sampling, and constraint-based WFC/SDF organic architecture.",
            "char": False,
            "verify": "Power-spectral fractal slope (1/f^beta), watershed drainage continuity, zero grid-axis artifacts",
            "params": {
                "fractal_octaves": 10, "domain_warp_strength": 0.78, "micro_detail_frequency": 22.0,
                "subdivision_level": 5, "pom_steps": 48, "displacement_strength": 0.55,
                "silhouette_continuity_g2": 0.94, "secondary_physics_layers": 3,
                "micro_motion_richness": 0.78, "facial_blendshape_count": 0,
                "material_sublayers": 6, "subsurface_scatter_weight": 0.28,
                "specular_aa_strength": 0.85, "volumetric_samples": 48, "gi_bounces": 3,
                "tonemapper": "AgX",
            },
            "layers": [
                LayerNode("L01", "GEOMETRY", "Continuous CDLOD / Dual-Contouring Voxel Overhang Terrain", ["CDLOD Continuous Terrain", "Dual Contouring QEF Sharp Ridges", "Transvoxel Stitch Cells", "SDF CSG Smooth-Min Overhangs"], {"tile_res": 512, "overhang_voxels": True}, ["evalTerrainSDF", "dualContourQEF"]),
                LayerNode("L02", "MICRO_DETAIL", "10-Octave Domain-Warped Ridged & Eroded Noise Stack", ["OpenSimplex2S Analytical Derivatives", "Iq Multi-Level Domain Warping", "Ridged Multifractal", "Swiss & Jordan Turbulence", "Worley Voronoi Crackle", "Gabor & Phasor Anisotropic Noise", "STBN Spatiotemporal Blue Noise"], {"octaves": 10, "lacunarity": 2.08, "gain": 0.51}, ["fbmDerivWarp", "voronoiCrackle"]),
                LayerNode("L03", "MATERIAL", "Geomorphometric Erosion & Whittaker Biome Splatting", ["Hydraulic Pipe-Model Erosion", "Thermal Talus-Angle Scree", "Aeolian Wind Dunes", "D-Infinity Flow Accumulation Maps", "Slope/Curvature/TPI Biome Autotiling", "Rock-Moss-Snow Height-Lerp"], {"erosion_iters": 400}, ["simulatePipeErosion", "biomeSplat"]),
                LayerNode("L04", "LIGHTING", "Horizon-Mapped Mountain Self-Shadowing & Sky Radiance", ["Horizon Mapping", "Cascaded Shadow Maps CSM", "Lumen / DDGI Bounce Radiance", "Snow Sparkle Micro-Glints"], {"cascades": 4}, ["evalHorizonShadow"]),
                LayerNode("L05", "VOLUMETRICS", "Alpine Valley Mist & Orographic Cloud Plumes", ["Exponential Height Valley Fog", "Hillaire Aerial Perspective LUT", "Orographic Cloud Advection"], {"valley_fog_density": 0.018}, ["sampleAerialPerspective"]),
                LayerNode("L06", "MOTION", "Flowing River Networks & Wind-Swept Alpine Grass", ["Dendritic River Flowmap", "Wind-Advected Curl-Noise Pollen/Snow"], {"river_vel": 1.6}, ["advectCurlParticles"]),
                LayerNode("L07", "POSTFX", "Wide-Landscape Cinema Optics", ["AgX Tonemapper", "Atmospheric Distance Contrast", "Subtle Anamorphic Lens Flare"], {"focal_mm": 35}, ["tonemapAgX"]),
            ],
        },
        "04": {
            "name": "Zero-Artifact Real-Time GPU Compression, Neural Texture & Streaming Harness",
            "desc": "Rate-distortion optimal BC7/ASTC/RTXNTC texture encoding, Octahedral normal packing, meshoptimizer/Draco cluster codecs, and DirectStorage GPU decompression validated on high-frequency organic assets.",
            "char": False,
            "verify": "PSNR >= 42 dB / FLIP <= 0.04 vs uncompressed master, VRAM & disk bytes-per-texel budget",
            "params": {
                "fractal_octaves": 8, "domain_warp_strength": 0.50, "micro_detail_frequency": 20.0,
                "subdivision_level": 4, "pom_steps": 48, "displacement_strength": 0.30,
                "silhouette_continuity_g2": 0.94, "secondary_physics_layers": 2,
                "micro_motion_richness": 0.72, "facial_blendshape_count": 0,
                "material_sublayers": 6, "subsurface_scatter_weight": 0.35,
                "specular_aa_strength": 0.92, "volumetric_samples": 48, "gi_bounces": 3,
                "tonemapper": "Khronos PBR Neutral",
            },
            "layers": [
                LayerNode("L01", "GEOMETRY", "Quantized Nanite/Meshlet & Cache-Optimal Geometry Streams", ["Nanite Cluster Bitstream Delta Coding", "meshoptimizer Vertex/Index Codecs", "KHR_mesh_quantization", "EXT_meshopt_compression", "Tessellation Displacement Bounds", "Post-Transform Forsyth Vertex Cache"], {"pos_bits": 14, "uv_bits": 12}, ["meshopt_encodeVertexBuffer"]),
                LayerNode("L02", "MICRO_DETAIL", "Precision Normal, fBm Micro-Detail & POM Height Packing", ["BC5 ATI2 Normal XY", "Precise Signed Octahedral Normal Encoding", "Multi-Octave fBm & Blue Noise Dithered Quantization", "POM Heightfield 16-Bit Packing", "Morton Z-Order Swizzling"], {"normal_bits": 16}, ["octEncodePrecise", "reconstructNormalZ"]),
                LayerNode("L03", "MATERIAL", "RDO Block, Universal KTX2 & OpenPBR Neural Texture Compression", ["BC7 Modes 0-7 RDO", "ASTC 4x4/6x6 HDR & 3D", "Basis Universal UASTC + KTX2 Zstd", "NVIDIA RTX Neural Texture Compression RTXNTC", "OpenPBR Subsurface/Roughness Channel Packing", "Toksvig Specular AA Mip Preservation"], {"target_bpt": 4.0, "rdo_lambda": 1.2}, ["ntcDecodeCoopVec", "transcodeUASTC"]),
                LayerNode("L04", "LIGHTING", "Compressed HDR IBL, SH Lightmaps & Lumen/RT Quantized BVH", ["BC6H Unsigned HDR IBL Env Maps", "R9G9B9E5 Shared-Exponent Irradiance", "SH L2 CoCg Lightmap Packing", "8-Bit Quantized BVH8 BLAS", "ReSTIR / Lumen Surface Cache Compression"], {"sh_bands": 3}, ["unpackRGB9E5"]),
                LayerNode("L05", "VOLUMETRICS", "Sparse NanoVDB & FP16 Froxel Volumetric Compression", ["NanoVDB Compressed Sparse Volumes", "R11G11B10F Froxel Volumetric Packing", "Hillaire Aerial Perspective LUT Compression"], {"vdb_quant_bits": 8}, ["nanovdbSample"]),
                LayerNode("L06", "MOTION", "ACL Secondary-Motion Animation & VAT Half-Float Streams", ["Animation Compression Library ACL", "Quaternion Smallest-Three Packing", "Half-Float Cloth/Fluid VAT Compression", "SpringBone Secondary Motion Preservation"], {"acl_error_mm": 0.1}, ["aclDecompressPose"]),
                LayerNode("L07", "POSTFX", "Bandwidth Compression, ACES/PBR Neutral & FLIP Error Auditing", ["AMD DCC / ARM AFBC Lossless Framebuffer Compression", "DirectStorage GDeflate Streaming", "Khronos PBR Neutral / ACES 2.0 Master Validation", "NVIDIA FLIP / SSIM Quality Audit"], {"max_flip": 0.04}, ["computeFLIP"]),
            ],
        },
        "05": {
            "name": "Stochastic Direct Lighting, Global Illumination, Shadows & Ray Tracing Harness",
            "desc": "Cinema-grade real-time light transport combining MegaLights/ReSTIR DI-GI-PT, Radiance Cascades, Virtual Shadow Maps, Hardware RT reflections, and NRD/SVGF denoising.",
            "char": False,
            "verify": "Temporal denoising stability, shadow penumbra accuracy, energy conservation residual <1%",
            "params": {
                "fractal_octaves": 7, "domain_warp_strength": 0.42, "micro_detail_frequency": 16.0,
                "subdivision_level": 4, "pom_steps": 44, "displacement_strength": 0.30,
                "silhouette_continuity_g2": 0.94, "secondary_physics_layers": 2,
                "micro_motion_richness": 0.72, "facial_blendshape_count": 0,
                "material_sublayers": 6, "subsurface_scatter_weight": 0.45,
                "specular_aa_strength": 0.92, "volumetric_samples": 48, "gi_bounces": 4,
                "tonemapper": "ACES 2.0",
            },
            "layers": [
                LayerNode("L01", "GEOMETRY", "Visibility-Buffer & TLAS/BLAS RT Acceleration", ["Visibility Buffer V-Buffer", "PLOC BVH Build", "Shader Execution Reordering SER", "Ray Cones Texture LOD"], {"blas_compact": True}, ["traceRayInline", "serReorder"]),
                LayerNode("L02", "MICRO_DETAIL", "Normal-Offset & Receiver-Plane Shadow Precision", ["Receiver-Plane Depth Bias", "Normal-Offset Shadow Bias", "Screen-Space Contact Shadows", "Micro-Geometry Self-Shadowing"], {"normal_bias": 0.015}, ["computeReceiverBias"]),
                LayerNode("L03", "MATERIAL", "Physically Conserved Multi-Lobe BSDF & SSS", ["Cook-Torrance GGX VNDF", "Burley Normalized Diffusion SSS", "Random-Walk Subsurface Scattering", "LTC Linearly Transformed Cosines Area Lights", "IES Photometric Profiles"], {"sss_samples": 16}, ["evalLTCRect", "sampleGGX_VNDF"]),
                LayerNode("L04", "LIGHTING", "MegaLights + ReSTIR GI/PT + Radiance Cascades + VSM", ["MegaLights Stochastic Direct Lighting", "ReSTIR DI / GI / PT", "Radiance Cascades", "Lumen Hardware RT + Surface Cache", "Virtual Shadow Maps VSM", "PCSS Soft Shadows", "XeGTAO / Visibility Bitmask AO"], {"restir_m_cap": 20, "rc_cascades": 6}, ["restirSpatialReuse", "mergeRadianceCascade"]),
                LayerNode("L05", "VOLUMETRICS", "Shadowed Volumetric In-Scattering & Reflections", ["Ray-Traced Reflections RTR", "Hi-Z Stochastic SSR Fallback", "Volumetric Shadow Maps", "Neural Radiance Caching NRC"], {"ssr_max_rough": 0.45}, ["traceHiZSSR", "queryNRC"]),
                LayerNode("L06", "MOTION", "Dynamic Light & Emissive Propagation", ["Dynamic TLAS Refit", "Temporal Disocclusion Clamping"], {"tl_refit": True}, ["refitTLAS"]),
                LayerNode("L07", "POSTFX", "Spatiotemporal Denoising & HDR Mastering", ["NRD ReBLUR / ReLAX", "SVGF Atrous Wavelet Filter", "DLSS 3.5 Ray Reconstruction", "ACES 2.0 Output Transform"], {"atrous_iters": 4}, ["denoiseSVGF"]),
            ],
        },
        "06": {
            "name": "Volumetric Lighting, Physical Sky Maps, Nubis Clouds & FFT Ocean Harness",
            "desc": "Physically based planetary atmosphere (Hillaire/Bruneton), Worley-Perlin eroded volumetric clouds, froxel god rays, Tessendorf FFT/Gerstner oceans, and underwater caustics.",
            "char": False,
            "verify": "Physical Rayleigh/Mie chromaticity, temporal cloud ghosting <2%, wave Jacobian foam balance",
            "params": {
                "fractal_octaves": 9, "domain_warp_strength": 0.68, "micro_detail_frequency": 18.0,
                "subdivision_level": 5, "pom_steps": 40, "displacement_strength": 0.48,
                "silhouette_continuity_g2": 0.95, "secondary_physics_layers": 4,
                "micro_motion_richness": 0.90, "facial_blendshape_count": 0,
                "material_sublayers": 6, "subsurface_scatter_weight": 0.50,
                "specular_aa_strength": 0.88, "volumetric_samples": 72, "gi_bounces": 3,
                "tonemapper": "AgX",
            },
            "layers": [
                LayerNode("L01", "GEOMETRY", "Multi-Cascade Ocean Patch & Planetary Horizon Dome", ["Multi-Cascade Projected Water Grid", "Tessendorf FFT Butterfly Compute", "JONSWAP / TMA Wave Spectra", "Gerstner Trochoidal Crest Displacement"], {"fft_cascades": 3, "fft_size": 512}, ["ifft2DButterfly", "evalGerstnerWave"]),
                LayerNode("L02", "MICRO_DETAIL", "3D Cloud Erosion & Fine Capillary Wave Ripples", ["3D Perlin-Worley Shape Noise", "High-Frequency Worley Curl Erosion", "Capillary Micro-Wave Normal Cascade", "Raindrop Ripple Concentric Heightfield"], {"cloud_octaves": 7}, ["erodeCloudDensity", "sampleRippleNormals"]),
                LayerNode("L03", "MATERIAL", "Water Refraction, Beer-Lambert Absorption & Chromatic Caustics", ["Fresnel Schlick Water Grazing", "Snell Screen-Space Refraction", "Beer-Lambert Depth Absorption", "Chromatic Dispersion Underwater Caustics", "Jacobian Folding Foam & Whitecaps", "Wetness Porosity Darkening"], {"ior_water": 1.333}, ["evalWaterAbsorption", "projectChromaticCaustics"]),
                LayerNode("L04", "LIGHTING", "Hillaire/Bruneton Physical Sky & Multi-Octave Cloud Scattering", ["Hillaire Sky & Atmosphere LUTs", "Bruneton Transmittance & Multi-Scattering LUT", "Rayleigh Molecular + Mie Aerosol + Ozone Chappuis", "Dual-Lobe Henyey-Greenstein + Powder Effect", "Cloud Shadow Maps"], {"sun_elevation_deg": 14.0}, ["sampleSkyViewLUT", "evalDualHG"]),
                LayerNode("L05", "VOLUMETRICS", "Froxel God Rays, Nubis Clouds & VDB Smoke/Fire", ["Frustum-Aligned Froxel Volumetric Fog", "Blue-Noise Jittered Ray Marching", "Temporal Checkerboard Cloud Reprojection", "Crepuscular God Rays", "Blackbody Radiation Ramp & 6-Way Smoke Lightmaps"], {"froxel_z_slices": 128, "cloud_steps": 64}, ["marchFroxels", "marchNubisClouds"]),
                LayerNode("L06", "MOTION", "Dynamic Weather, Wind Advection & Kelvin Wakes", ["Shallow Water Equations SWE", "Boat Kelvin Wake Field", "Windshield Raindrop Trails", "Aurora Borealis Ribbon Curtains"], {"wind_mps": 11.5}, ["advectWeatherMap"]),
                LayerNode("L07", "POSTFX", "Atmospheric Halos, Sun Dogs & HDR Grading", ["Physical Camera EV100 Auto-Exposure", "AgX Filmic Tonemapping", "Atmospheric Diffraction Halos & Rainbows", "Dual-Kawase Sun Bloom"], {"bloom_intensity": 0.28}, ["tonemapAgX", "applyDualKawaseBloom"]),
            ],
        },
        "07": {
            "name": "Post-Processing, Temporal AA/Upscaling, Cinema Optics & High-Craft Stylized VFX Harness",
            "desc": "Artifact-free temporal reconstruction (TSR/DLSS 4/FSR 4), ACES 2.0/AgX color science, physical bokeh/motion blur, and rich high-craft painterly/comic NPR (NEVER flat cheap toon).",
            "char": False,
            "verify": "Zero TAA ghosting on disocclusions, histogram luminance balance, clean sub-pixel edge AA",
            "params": {
                "fractal_octaves": 8, "domain_warp_strength": 0.50, "micro_detail_frequency": 18.0,
                "subdivision_level": 4, "pom_steps": 36, "displacement_strength": 0.25,
                "silhouette_continuity_g2": 0.94, "secondary_physics_layers": 3,
                "micro_motion_richness": 0.85, "facial_blendshape_count": 0,
                "material_sublayers": 5, "subsurface_scatter_weight": 0.35,
                "specular_aa_strength": 0.92, "volumetric_samples": 48, "gi_bounces": 3,
                "tonemapper": "ACES 2.0",
            },
            "layers": [
                LayerNode("L01", "GEOMETRY", "Clean Velocity-Tracked & OIT-Ready Scene Passes", ["Per-Object Dynamic Motion Vectors", "Closest-Depth Velocity Dilation", "Weighted Blended / Moment OIT", "Reactive Transparency Mask"], {"jitter_seq": "Halton23"}, ["dilateVelocity3x3"]),
                LayerNode("L02", "MICRO_DETAIL", "Analytical Edge Fidelity & Painterly Brush Micro-Texture", ["Anisotropic Kuwahara Painterly Filter", "Tonal Art Maps TAM Cross-Hatching", "Blue-Noise Threshold Dithering", "Watercolor Paper Granulation & Wet-Edge"], {"kuwahara_radius": 5}, ["anisotropicKuwahara"]),
                LayerNode("L03", "MATERIAL", "Stylized Surface Response & MSDF Typography", ["High-Craft Ramp + Subsurface Rim", "Depth-Normal Discontinuity Ink Outlines", "MTSDF Sharp Vector Typography", "Iridescent Hologram & Dissolve Glow"], {"outline_px": 1.25}, ["evalEdgeOutline", "sampleMTSDF"]),
                LayerNode("L04", "LIGHTING", "HDR Physical Exposure & Purkinje Adaptation", ["EV100 Physical Camera", "Luminance Histogram Auto-Exposure", "Purkinje Mesopic Night Shift", "Karis Average Firefly Suppression"], {"iso": 200, "shutter": 1/48}, ["karisAverage4"]),
                LayerNode("L05", "VOLUMETRICS", "GPU Curl Particles, Heat Haze & Soft Depth Particles", ["GPU Compute Curl-Noise Particles", "Soft Depth-Faded Particles", "Screen-Space Heat Haze Refraction", "Ribbon Beam Trails"], {"particle_count": 200000}, ["stepCurlParticles"]),
                LayerNode("L06", "MOTION", "McGuire Tile-Max Motion Blur & Optical Flow", ["McGuire Tile-Max / Neighbor-Max Motion Blur", "180-Degree Cinema Shutter Angle", "DLSS 4 / FSR 4 / XeSS 2 Temporal Reconstruction"], {"shutter_angle": 180}, ["mcguireMotionBlur"]),
                LayerNode("L07", "POSTFX", "Anamorphic Bokeh, Halation, 3D LUT & ACES 2.0", ["Cat's-Eye Anamorphic Scatter-as-Gather Bokeh DoF", "FFT / Dual-Kawase Physical Bloom", "Red-Fringe Film Halation", "Tetrahedral 3D LUT Grading", "ACES 2.0 / AgX Tonemapper", "Scanned Film Grain"], {"lut_size": 33}, ["tetrahedralLUT3D", "applyHalation"]),
            ],
        },
        "08": {
            "name": "GPU-Driven Rendering, Work Graphs, Hi-Z Culling & Performance Engineering Harness",
            "desc": "Modern DX12/Vulkan/Metal/WebGPU GPU-driven architecture using Mesh Shaders, Work Graphs, Two-Phase Hi-Z Occlusion Culling, Bindless descriptors, and Render Graphs at cinema craft density.",
            "char": False,
            "verify": "GPU occupancy >=65%, quad overshading <1.4x, zero CPU draw-call bottleneck, zero PSO stutter",
            "params": {
                "fractal_octaves": 8, "domain_warp_strength": 0.50, "micro_detail_frequency": 20.0,
                "subdivision_level": 4, "pom_steps": 48, "displacement_strength": 0.30,
                "silhouette_continuity_g2": 0.94, "secondary_physics_layers": 2,
                "micro_motion_richness": 0.78, "facial_blendshape_count": 0,
                "material_sublayers": 6, "subsurface_scatter_weight": 0.35,
                "specular_aa_strength": 0.92, "volumetric_samples": 48, "gi_bounces": 3,
                "tonemapper": "ACES 2.0",
            },
            "layers": [
                LayerNode("L01", "GEOMETRY", "Nanite/Task/Mesh Shaders, Work Graphs & Cluster Culling", ["Task & Mesh Shaders (64v/126t Meshlets)", "DX12 Work Graphs Tier 1.1 Mesh Nodes", "Nanite Adaptive Tessellation & Displacement", "Cluster Normal-Cone Backface Culling", "Subpixel Triangle Culling"], {"meshlet_verts": 64, "meshlet_tris": 126}, ["meshShaderMain", "cullMeshletCone"]),
                LayerNode("L02", "MICRO_DETAIL", "Reverse-Z Depth Prepass, STBN Blue Noise & Two-Phase Hi-Z Occlusion", ["Reverse-Z Floating-Point Depth [1..0]", "Two-Phase Hi-Z Occlusion Culling", "STBN Blue Noise & Multi-Octave fBm Procedural Amplification", "Parallax Occlusion POM Detail Bounds", "Masked Software Occlusion Culling MOC"], {"reverse_z": True}, ["buildHiZPyramid", "testHiZBounds"]),
                LayerNode("L03", "MATERIAL", "Bindless OpenPBR/Substrate Classification & Wave Intrinsics", ["Bindless Descriptor Indexing", "Tile-Based OpenPBR / Substrate Material Classification", "WaveActiveBallot / WavePrefixSum Compaction", "Toksvig Specular AA & Subsurface Tile Dispatch", "FP16x2 Packed Shading"], {"bindless_heap": 65536}, ["WaveActiveBallot", "classifyMaterialTile"]),
                LayerNode("L04", "LIGHTING", "Async Compute Clustered Light Culling, VSM & ReSTIR GI", ["Clustered 3D Frustum Light Culling", "Async Compute Queue Overlap (Lumen / ReSTIR / VSM)", "Render Graph Automatic Barrier Insertion", "Transient Resource Heap Aliasing"], {"cluster_dims": [16, 9, 24]}, ["cullClusteredLights"]),
                LayerNode("L05", "VOLUMETRICS", "Content-Adaptive VRS & Async Froxel Volumetric Dispatch", ["Variable Rate Shading VRS Tier 2", "Async Compute Froxel Volumetric & Hillaire Sky Integration"], {"vrs_shading_rate": "adaptive"}, ["computeVRSImage"]),
                LayerNode("L06", "MOTION", "GPU Indirect Instancing, Wind/Cloth Compute & HLOD Streaming", ["MultiDrawIndirect / ExecuteIndirect", "GPU Compute Wind & XPBD Cloth Dispatch", "World Partition HLOD Streaming", "Dithered Blue-Noise LOD Transitions"], {"indirect_cmds": 32768}, ["buildIndirectArgs"]),
                LayerNode("L07", "POSTFX", "PSO Prewarming, ACES 2.0 Frame Pacing & GPU Profiler Telemetry", ["Graphics Pipeline Libraries GPL / PSO Prewarming", "Flip-Model Swapchain + VRR + ACES 2.0 Output", "Reflex 2 / Anti-Lag 2 Latency Queue", "GPU Timestamp & Overdraw Heatmap Queries"], {"pso_prewarm": True}, ["emitGPUTimestamp"]),
            ],
        },
        "09": {
            "name": "Digital Human, Strand Hair, XPBD Cloth, Foliage Wind & Physics Rendering Harness",
            "desc": "Anti-robotic character & living-nature pipeline with Dual-Quaternion/Delta-Mush skinning, Motion Matching, FACS wrinkle maps, Marschner strand hair, XPBD cloth, and Pivot Painter wind.",
            "char": True,
            "verify": "Zero candy-wrapper skinning collapse, continuous spring follow-through, FACS/wrinkle sync",
            "params": {
                "fractal_octaves": 8, "domain_warp_strength": 0.45, "micro_detail_frequency": 20.0,
                "subdivision_level": 4, "pom_steps": 36, "displacement_strength": 0.24,
                "silhouette_continuity_g2": 0.97, "secondary_physics_layers": 6,
                "micro_motion_richness": 0.94, "facial_blendshape_count": 72,
                "material_sublayers": 7, "subsurface_scatter_weight": 0.62,
                "specular_aa_strength": 0.90, "volumetric_samples": 40, "gi_bounces": 3,
                "tonemapper": "AgX",
            },
            "layers": [
                LayerNode("L01", "GEOMETRY", "Organic High-Subdivision Anatomy, Strand Groom & Foliage Mesh", ["Dual-Quaternion Skinning DQS", "Delta Mush Smoothing", "Pose-Space Deformation PSD + RBF Correctives", "Strand-Based Hair Groom", "GPU Instanced Grass Blades"], {"subdiv": 4, "hair_strands": 85000}, ["evalDQS", "applyRBFCorrective"]),
                LayerNode("L02", "MICRO_DETAIL", "Dynamic Pore Micro-Normals, Wrinkle Tension & Bark Detail", ["FACS Dynamic Wrinkle Maps", "Micro-Normal Pore Maps", "Blood-Flow Hemoglobin Flushing Maps", "Anisotropic Fabric Knit/Weave Normals", "Procedural Bark Blending"], {"wrinkle_regions": 16}, ["blendWrinkleNormals"]),
                LayerNode("L03", "MATERIAL", "Dual-Lobe Skin SSS, Dual-Layer Eyes & Marschner Hair", ["Dual-Lobe Skin Roughness + Random-Walk SSS", "Peach-Fuzz Vellus Sheen", "Dual-Layer Cornea Refraction Eye Shader", "Tear-Line Meniscus & Limbus Darkening", "Chiang / Marschner Hair R/TT/TRT Scattering", "Two-Sided Backlit Foliage Transmission"], {"eye_ior": 1.376, "hair_melanin": 0.35}, ["evalChiangHair", "evalCorneaRefraction"]),
                LayerNode("L04", "LIGHTING", "Deep Opacity Hair Shadows & Portrait Studio GI", ["Deep Opacity Maps Hair Self-Shadowing", "Ear/Nose/Finger Thin-Region Translucency", "Soft Contact Neck/Collar AO", "Three-Point Key/Fill/Rim Studio Lighting"], {"dom_layers": 4}, ["sampleDeepOpacity"]),
                LayerNode("L05", "VOLUMETRICS", "Atmospheric Backlit Hair Halo & Deformable Snow/Mud", ["Backlit Hair Rim Halo", "Deformable Snow/Mud Render-Target Trails", "Interactive Foliage Bend Fields"], {"trail_res": 1024}, ["updateFoliageBendField"]),
                LayerNode("L06", "MOTION", "Anti-Robotic Motion Matching, Inertialization & XPBD Physics", ["Learned Motion Matching + Inertialization", "Full-Body IK + Foot Locking + Stride Warping", "XPBD Hair & Garment Cloth Simulation", "Eye Micro-Saccades + Asymmetric Blinks + Breathing", "Pivot Painter Multi-Frequency Wind"], {"xpbd_substeps": 8}, ["stepXPBDCloth", "inertializePose"]),
                LayerNode("L07", "POSTFX", "Portrait Cinema Optics & Clean Hair Alpha-to-Coverage", ["Alpha-to-Coverage / Visibility-Buffer Hair AA", "Shallow f/1.8 Portrait Bokeh DoF", "AgX Filmic Skin-Tone Preservation"], {"aperture_f": 1.8}, ["tonemapAgX"]),
            ],
        },
        "10": {
            "name": "Neural, Differentiable, Gaussian-Splatting & Multi-Engine Architecture Harness",
            "desc": "Next-gen AI/ML hybrid rendering combining Cooperative-Vector Neural Shaders, SIREN/Hash-Grid fields, 3DGS/2DGS surface splats, differentiable inverse rendering, and TRELLIS/StableMaterials.",
            "char": False,
            "verify": "PSNR >= 34 dB / SSIM >= 0.96 / LPIPS <= 0.06 on held-out novel views + WebGL/NumPy parity <1e-5",
            "params": {
                "fractal_octaves": 8, "domain_warp_strength": 0.50, "micro_detail_frequency": 22.0,
                "subdivision_level": 4, "pom_steps": 48, "displacement_strength": 0.32,
                "silhouette_continuity_g2": 0.95, "secondary_physics_layers": 3,
                "micro_motion_richness": 0.82, "facial_blendshape_count": 0,
                "material_sublayers": 6, "subsurface_scatter_weight": 0.40,
                "specular_aa_strength": 0.92, "volumetric_samples": 48, "gi_bounces": 3,
                "tonemapper": "ACES 2.0",
            },
            "layers": [
                LayerNode("L01", "GEOMETRY", "2DGS/SuGaR Surface-Aligned Splats & Image-to-3D Meshes", ["2D Gaussian Splatting 2DGS", "SuGaR Surface-Aligned Mesh Extraction", "Mip-Splatting Anti-Aliased Splats", "TRELLIS.2 / Hunyuan3D Structured Latent Meshes"], {"splat_sh_deg": 3}, ["project2DGaussian", "extractSuGaRMesh"]),
                LayerNode("L02", "MICRO_DETAIL", "Multiresolution Hash-Grid & SIREN Micro-Displacement", ["Instant-NGP Multiresolution Hash Encoding", "SIREN Periodic-Activation Neural Field", "Marigold / DepthPro2 Surface Normals & Depth"], {"hash_levels": 16, "fourier_bands": 4}, ["evalSIRENField", "hashGridLookup"]),
                LayerNode("L03", "MATERIAL", "Cooperative-Vector Neural Appearance & Diffusion PBR", ["Cooperative Vectors VK_NV_cooperative_vector / HLSL CoopVec", "Neural Appearance Models NAM", "StableMaterials / Chord Diffusion PBR Decomposition", "Neural BRDF Weight-Space Blending"], {"coop_dtype": "fp16"}, ["evalNeuralBRDFCoopVec"]),
                LayerNode("L04", "LIGHTING", "Neural Radiance Caching & Differentiable Relighting", ["Neural Radiance Caching NRC", "DiffusionLight / IC-Light HDR Relighting", "MIS + VNDF Differentiable Path Tracing (Mitsuba 3)"], {"nrc_online_lr": 0.005}, ["queryNRC", "misBalanceHeuristic"]),
                LayerNode("L05", "VOLUMETRICS", "4D Dynamic Neural Volumes & Stereo Disparity Depth", ["4D Dynamic Gaussian Splatting", "RAFT Optical Flow Temporal Anchoring", "Depth-Anchored Noise Continuity"], {"flow_consistency": True}, ["warpTemporalFeatures"]),
                LayerNode("L06", "MOTION", "Differentiable Optimization & Multi-Engine Parity", ["nvdiffrast Differentiable Rasterization", "Slang Automatic Differentiation", "WebGPU / Three.js TSL / Vulkan Parity Verification"], {"max_parity_err": 1e-5}, ["slangBackwardPass"]),
                LayerNode("L07", "POSTFX", "Perceptual Metrics & GPU Frame-Capture Validation", ["NVIDIA FLIP / LPIPS / SSIM / PSNR Automated Gate", "RenderDoc / PIX / Metal Debugger Capture", "ACES 2.0 / OpenColorIO OCIO"], {"min_ssim": 0.96}, ["computePerceptualSuite"]),
            ],
        },
        "11": {
            "name": "High-Craft VTuber, Anime NPR/PBR Hybrid & Expressive Digital-Human Harness",
            "desc": "Broadcast-grade, deeply organic VTuber & high-craft anime character system — ZERO robotic motion, ZERO blocky low-poly meshes, ZERO flat cel slop — featuring SDF face shadows, cornea-caustic anime eyes, angel-ring strand hair, soft warm subsurface skin, ARKit 52 + VBridger tracking, and layered SpringBone/XPBD physics.",
            "char": True,
            "verify": "Zero harsh nose/cheek polygon shadows, smooth G2 silhouette flow, >=52 expressive FACS/VBridger blendshapes, layered hair/cloth spring follow-through",
            "params": {
                "fractal_octaves": 8, "domain_warp_strength": 0.45, "micro_detail_frequency": 18.0,
                "subdivision_level": 5, "pom_steps": 36, "displacement_strength": 0.22,
                "silhouette_continuity_g2": 0.99, "secondary_physics_layers": 6,
                "micro_motion_richness": 0.96, "facial_blendshape_count": 78,
                "material_sublayers": 7, "subsurface_scatter_weight": 0.65,
                "specular_aa_strength": 0.90, "volumetric_samples": 44, "gi_bounces": 3,
                "tonemapper": "AgX",
            },
            "layers": [
                LayerNode("L01", "GEOMETRY", "G2-Continuous High-Subdivision Anime Sculpt, Layered Hair & Live2D ArtMesh", ["High-Subdivision Organic Silhouette Flow (G2/G3)", "VRM 1.0 Specification (VRMC_vrm)", "Face Normal Transfer / Proxy Ellipsoid Normals", "Layered Bangs/Side-Locks/Back-Hair Strands", "Live2D Cubism High-Density ArtMesh & Warp Deformers", "Transparent Bangs-Over-Eyes Stencil Reveal"], {"subdiv_level": 5, "bangs_eye_stencil": True}, ["proxyEllipsoidNormal", "stencilEyeReveal"]),
                LayerNode("L02", "MICRO_DETAIL", "Subtle Micro-Pore Skin, Embroidered Fabric & Crease Ink Control", ["Distance-Compensated Screen-Space Outline Masking", "Crease & Inner-Line ILM Masking", "Silk/Satin Anisotropic Weave Micro-Normals", "Embroidered Metallic Thread & Organza Layering", "Multi-Octave Hair Strand Micro-Grooves"], {"outline_min_px": 0.75, "outline_max_px": 1.8}, ["evalILMMap", "distanceCompensatedOutline"]),
                LayerNode("L03", "MATERIAL", "LilToon / MToon 1.0 Anime-PBR Hybrid, Cornea-Caustic Eyes & Angel-Ring Hair", ["LilToon / MToon 1.0 PBR-NPR Hybrid", "SDF Face Shadow Map (Clean Light-Angle Terminator)", "Warm-Shifted Subsurface Skin Terminator & Cheek/Ear Glow", "Dual-Layer Cornea Dome + Parallax Iris Caustics + Limbal Ring", "Lower-Lid Tear Meniscus & Dynamic Star/Window Catchlights", "Kajiya-Kay Anisotropic Angel-Ring Hair Specular", "Velvet Fuzz Fresnel & Iridescent Gem Glints"], {"sss_terminator_warmth": 0.68, "iris_parallax_depth": 0.14}, ["sampleSDFFaceShadow", "evalAnimeIrisCaustic", "evalAngelRingHair"]),
                LayerNode("L04", "LIGHTING", "Three-Point Beauty Portrait Rig & Colored Shadow Harmony", ["Three-Point Character Key/Fill/Rim Studio Lighting", "Shadow-Masked Fresnel Rim Light", "Colored Cool-Ambient Shadow Tinting", "Soft Neck/Collar/Eyelid Contact AO", "MatCap Subtle Silk/Metal Specular Accents"], {"rim_power": 3.4, "shadow_hue_shift": -14.0}, ["evalPortraitThreePoint", "coloredShadowRamp"]),
                LayerNode("L05", "VOLUMETRICS", "Atmospheric Hair Halo, Bokeh Stage & Interactive Stream Atmosphere", ["Backlit Hair Subsurface Halo", "Virtual Studio Parallax Depth Layers", "AudioLink Beat-Reactive Subtle Emission", "Floating Atmospheric Dust Motes / Petals"], {"halo_strength": 0.35}, ["evalHairBacklightHalo"]),
                LayerNode("L06", "MOTION", "Anti-Robotic VBridger + ARKit 52 + Layered SpringBone/XPBD Physics", ["Apple ARKit 52 + VBridger High-Res Mouth/Cheek Tracking", "VRM SpringBone + XPBD Multi-Chain Hair/Ribbon/Cloth Physics", "One-Euro Filter + Kalman Smooth Tracking (Zero Jitter/Stiffness)", "Micro-Saccades + Natural Asymmetric Blinks + Eyelid-Follow-Gaze", "Breath-Coupled Chest/Shoulder Micro-Motion + Idle Weight Shift", "Expression State-Machine Smoothing (Blush/Tear/Squint Overlays)"], {"spring_chains": 14, "arkit_shapes": 52, "vbridger_shapes": 26}, ["oneEuroFilter", "stepVRMSpringBone", "updateEyeMicroSaccade"]),
                LayerNode("L07", "POSTFX", "Broadcast-Grade Portrait Optics & Zero-Copy Spout/Syphon Output", ["Alpha-to-Coverage Clean Eyelash & Hair AA", "Soft Portrait Bokeh Depth-of-Field Separation", "Chromatic Rim Bloom & Gentle Halation", "AgX / Soft-Shoulder Pastel-Safe Tonemapping", "Syphon / Spout2 / NDI Transparent Capture"], {"bokeh_fstop": 2.0, "syphon_alpha": True}, ["tonemapAgX", "softPortraitBokeh"]),
            ],
        },
    }

    if sid not in specs:
        raise ValueError(f"Unknown scope_id '{scope_id}'. Valid scopes: 01..11")

    s = specs[sid]
    neg = list(UNIVERSAL_ANTI_SLOP_NEGATIVES)
    if sid == "11":
        neg.extend([
            "harsh polygonal nose or cheek shadow artifacts",
            "dead unblinking glass eyes",
            "stiff helmet hair with zero physics",
            "thick uniform black marker outlines",
            "flat unshaded MS-Paint cel colors",
        ])

    return RenderLayerGraph(
        harness_id=f"HARNESS_{sid}_{style_tier}",
        scope_id=sid,
        name=s["name"],
        style_tier=style_tier,
        description=s["desc"],
        require_character_motion=bool(s["char"]),
        layers=s["layers"],
        global_params=dict(s["params"]),
        anti_slop_negatives=neg,
        procedure_steps=_base_procedure(sid, s["name"], s["verify"]),
    )


def compose_scopes(scope_ids: Sequence[str], style_tier: str = "photoreal_aaa") -> RenderLayerGraph:
    """
    Intelligently compose ANY combination of scopes (e.g. ['11', '06', '07'] = VTuber Portrait
    in Volumetric Rain/Sunset with Cinematic Optics) into a single unified multi-layer harness.
    """
    if not scope_ids:
        raise ValueError("Provide at least one scope_id (01..11)")
    graphs = [build_scope_harness(sid, style_tier=style_tier) for sid in scope_ids]
    primary = copy.deepcopy(graphs[0])
    if len(graphs) == 1:
        return primary

    primary.harness_id = f"HARNESS_COMPOSED_{'_'.join(g.scope_id for g in graphs)}_{style_tier}"
    primary.scope_id = "+".join(g.scope_id for g in graphs)
    primary.name = " + ".join(g.name.replace(" Harness", "") for g in graphs) + " (Unified Multi-Layer Harness)"
    primary.description = "Cross-scope composed multi-layer harness uniting: " + "; ".join(f"[{g.scope_id}] {g.description}" for g in graphs)
    primary.require_character_motion = any(g.require_character_motion for g in graphs)

    # Merge stage-by-stage techniques & shader hooks without duplicating
    by_stage = {l.stage: l for l in primary.layers}
    for extra in graphs[1:]:
        for el in extra.layers:
            if el.stage in by_stage:
                target = by_stage[el.stage]
                existing_low = {t.lower() for t in target.techniques}
                for t in el.techniques:
                    if t.lower() not in existing_low:
                        target.techniques.append(t)
                        existing_low.add(t.lower())
                for sh in el.shader_hooks:
                    if sh not in target.shader_hooks:
                        target.shader_hooks.append(sh)
                target.parameters.update(el.parameters)
            else:
                primary.layers.append(copy.deepcopy(el))
                by_stage[el.stage] = primary.layers[-1]
        # Take max high-craft floor across numeric parameters
        for k, v in extra.global_params.items():
            if isinstance(v, (int, float)) and isinstance(primary.global_params.get(k), (int, float)):
                primary.global_params[k] = max(primary.global_params[k], v)
            elif k not in primary.global_params:
                primary.global_params[k] = v
        for neg in extra.anti_slop_negatives:
            if neg not in primary.anti_slop_negatives:
                primary.anti_slop_negatives.append(neg)

    return primary


if __name__ == "__main__":
    for i in range(1, 12):
        g = build_scope_harness(f"{i:02d}")
        rep = g.evaluate()
        print(f"Scope {g.scope_id}: passed={rep.passed} score={rep.overall_score:5.1f} layers={len(g.layers)} | {g.name}")
    combo = compose_scopes(["11", "06", "02", "07"], style_tier="high_craft_vtuber_anime")
    crep = combo.evaluate()
    print(f"Composed {combo.scope_id}: passed={crep.passed} score={crep.overall_score:5.1f} techniques={len(combo.active_techniques())}")
