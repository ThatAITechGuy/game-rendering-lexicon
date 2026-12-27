# Adaptive Multi-Scale Hyperrealism Benchmark Arena (8 Architectures vs. Classic Quadtree)

> **Generated (UTC):** `2026-12-27T19:05:31.811175+00:00` · **Zero External Dependencies (Pure Python 3 Stdlib + WebGL2)**
> **Live Interactive Split-Screen GPU Demo:** [`AdaptiveWorkbench.html`](../AdaptiveWorkbench.html)

## Baseline Failure Mode: Classic Recursive Adaptive Quadtree
- **Leaves / Triangles:** `1021` leaves (`2042` triangles), max depth `5`
- **T-Junction Cracks Detected:** **`8`** (depth-mismatch boundary gaps)
- **3D Overhangs / Caves Supported:** **`False`** (strictly 2.5D heightfield)
- **Reconstruction Quality:** `PSNR = 32.15 dB` (`MSE = 0.000609`)

## Head-to-Head Measured Results Across All 8 Modern Architectures

| # | Architecture | Specialist Persona | T-Junction Cracks | 3D Overhangs | Measured Key Highlight | Weighted Critic | Runtime |
|---|---|---|---:|:---:|---|---|---:|
| `01` | **Concurrent Binary Tree (CBT) Longest-Edge Bisection + CDLOD Morphing** | Dr. Evelyn Kestrel — GPU Geometry Architect | `0` | No | PSNR=33.57 dB | `PLATINUM_CRAFT` (**97.75949999999999**) | `369.5 ms` |
| `02` | **Nanite-Style Hierarchical Cluster DAG (Virtualized Micro-Polygon Meshlets)** | Dr. Evelyn Kestrel — GPU Geometry Architect | `0` | YES | PSNR=60.66 dB; 9.49x far-cut reduction | `PLATINUM_CRAFT` (**98.45949999999999**) | `263.3 ms` |
| `03` | **NanoVDB 3-Level Sparse Voxel Tree + SVDAG + QEF Dual Contouring** | Marcus Vance — Volumetric & SDF Physicist | `0` | YES | 15.4x sparse compression; 2.36x SVDAG dedup | `PLATINUM_CRAFT` (**98.45949999999999**) | `1216.9 ms` |
| `04` | **Screen-Space Cone-Clamped Spectral SDF + QDM Min-Max Pyramid + RCSM** | Marcus Vance — Volumetric & SDF Physicist | `0` | YES | 4.45x raymarch speedup; -67.4% alias shimmer | `PLATINUM_CRAFT` (**99.059**) | `330.0 ms` |
| `05` | **Instant-NGP Multiresolution Hash-Grid (L=6) + BACON 3-Band Spectral Cascade** | Dr. Sora Takahashi — Neural & Splatting Scientist | `0` | YES | PSNR=29.02 dB; -50.5% neural FLOPs | `PLATINUM_CRAFT` (**100.0**) | `2840.2 ms` |
| `06` | **Hierarchical Anisotropic 2D Gaussian Splatting (2DGS) + Mip-Splatting Filter** | Dr. Sora Takahashi — Neural & Splatting Scientist | `0` | YES | 2DGS PSNR=25.13 dB; +7.43 dB vs Quadtree | `PLATINUM_CRAFT` (**99.21300000000001**) | `3405.1 ms` |
| `07` | **Multi-Band Laplacian Wavelet + Saliency-Guided Feathered Multi-Diffusion ROI Refiner** | Elena Rostova — Real-Video Optics & GI Director | `0` | YES | seam=0.0000; -60.0% ROI compute | `PLATINUM_CRAFT` (**98.57300000000001**) | `284.3 ms` |
| `08` | **4-Cascade Radiance Cascades GI + Variance-Guided ReSTIR & VRS Tier-2 Shading Map** | Elena Rostova — Real-Video Optics & GI Director | `0` | YES | -56.1% VRS shaded px; -95.4% ReSTIR var | `PLATINUM_CRAFT` (**98.45949999999999**) | `411.5 ms` |

## Detailed Per-Architecture Engineering Readouts & GLSL Hooks

### 01. Concurrent Binary Tree (CBT) Longest-Edge Bisection + CDLOD Morphing (`01_cbt_leb_cdlod`)
- **Architect:** Dr. Evelyn Kestrel — GPU Geometry Architect
- **Key Advantage Over Quadtrees:** 1-bit/leaf flat GPU CBT bitfield with matched diamond Longest-Edge Bisection guarantees mathematically 0 T-junction cracks, diagonal canyon alignment, and C0 pop-free CDLOD concentric ring morphing.
- **Measured Telemetry:** `{"triangles": 1932, "t_junction_cracks": 0, "supports_3d_overhangs": false, "mse": 0.000439, "psnr_db": 33.57, "cdlod_rings": 6, "max_morph_pop": 0.0, "compute_speedup": 8.48, "cbt_max_depth": 14, "cbt_bitfield_bytes": 2048, "refinement_passes": 15, "unique_vertices": 1014, "area_error": 0.0, "runtime_ms": 369.5, "weighted_critic": {"profile": "unreal_engine_hyperreal", "grade": "PLATINUM_CRAFT", "overall_score": 97.75949999999999, "passed": true}}`
```glsl
// GLSL 4.60 — CBT Longest-Edge Bisection Decoder + CDLOD Vertex Morphing
layout(std430, binding = 0) readonly buffer CBTHeap { uint u_CbtHeap[]; };

// O(D) lock-free thread-to-leaf CBT decode
uint cbt_DecodeNode(uint leafRank) {
    uint node = 1u;
    while (u_CbtHeap[node] > 1u) {
        uint left = node << 1u;
        uint leftCount = u_CbtHeap[left];
        bool goRight = (leafRank >= leftCount);
        leafRank -= goRight ? leftCount : 0u;
        node = left | uint(goRight);
    }
    return node;
}

// Decode right-isosceles LEB triangle (v0 = right-angle apex, v1-v2 = hypotenuse)
mat3x2 leb_DecodeTriangle(uint nodeID) {
    int depth = findMSB(nodeID);
    uint rootBit = (nodeID >> (depth - 1)) & 1u;
    vec2 v0 = (rootBit == 0u) ? vec2(0.0, 1.0) : vec2(1.0, 0.0);
    vec2 v1 = (rootBit == 0u) ? vec2(0.0, 0.0) : vec2(1.0, 1.0);
    vec2 v2 = (rootBit == 0u) ? vec2(1.0, 1.0) : vec2(0.0, 0.0);
    for (int s = depth - 2; s >= 0; --s) {
        vec2 m = 0.5 * (v1 + v2);
        if (((nodeID >> s) & 1u) == 0u) { v2 = v1; v1 = v0; v0 = m; }
        else                            { v1 = v2; v2 = v0; v0 = m; }
    }
    return mat3x2(v0, v1, v2);
}

// Strugar CDLOD pop-free concentric ring morph
vec2 cdlod_MorphGrid(vec2 gridPos, float cellSize, float camDist, vec2 morphStartEnd) {
    float morph = clamp((camDist - morphStartEnd.x) / (morphStartEnd.y - morphStartEnd.x), 0.0, 1.0);
    vec2 fracPart = fract(gridPos / (2.0 * cellSize)) * (2.0 * cellSize);
    return gridPos - fracPart * morph;
}
```

### 02. Nanite-Style Hierarchical Cluster DAG (Virtualized Micro-Polygon Meshlets) (`02_nanite_cluster_dag`)
- **Architect:** Dr. Evelyn Kestrel — GPU Geometry Architect
- **Key Advantage Over Quadtrees:** True 3D virtualized micro-polygon Cluster DAG captures overhanging arches & caves impossible in 2.5D quadtrees, with O(1) parallel monotonic cut solving, 0 holes, and 0 boundary cracks across mixed LOD seams via boundary-locked QEM regrouping.
- **Measured Telemetry:** `{"total_source_tris": 5502, "dag_levels": 7, "meshlet_clusters": 225, "leaf_clusters": 115, "dag_groups": 57, "avg_leaf_cluster_tris": 47.8, "active_cut_tris_near": 4830, "active_cut_tris_mid": 2726, "active_cut_tris_far": 580, "active_lod_levels_near": [0, 1], "active_lod_levels_mid": [0, 1, 2], "active_lod_levels_far": [4], "cut_coverage_errors": 0, "t_junction_cracks": 0, "supports_3d_overhangs": true, "overhang_tris_captured": 499, "overhang_multi_layer_columns": 72, "compute_reduction_ratio": 9.49, "dag_storage_overhead_ratio": 2.11, "mse": 8.6e-07, "psnr_db": 60.66, "runtime_ms": 263.3, "weighted_critic": {"profile": "unreal_engine_hyperreal", "grade": "PLATINUM_CRAFT", "overall_score": 98.45949999999999, "passed": true}}`
```glsl
// GLSL 4.60 — Nanite Cluster DAG View-Dependent Cut Solver + Meshlet Dispatch
#extension GL_EXT_mesh_shader : require

struct ClusterNode {
    vec4 ownSphere;     // xyz = center, w = radius
    vec4 parentSphere;  // xyz = monotonic enclosing center, w = radius
    float ownError;     // monotonic world-space QEM error
    float parentError;  // +FLT_MAX for root cluster
    uint triOffset;
    uint triCount;
};

layout(std430, binding = 0) readonly buffer ClusterDAG { ClusterNode u_Clusters[]; };
layout(std430, binding = 1) writeonly buffer VisibleQueue { uint u_VisibleClusters[]; };
layout(std430, binding = 2) buffer DrawCounters { uint u_VisibleCount; };

uniform vec3 u_CameraPos;
uniform float u_FocalPixels; // (0.5 * viewportH) / tan(0.5 * fovY)
uniform float u_ErrorTauPx;  // e.g. 1.5 pixels

float projectScreenError(vec4 sphere, float geomErr) {
    if (geomErr <= 0.0) return 0.0;
    float d = max(length(u_CameraPos - sphere.xyz) - sphere.w, 1e-4);
    return (geomErr * u_FocalPixels) / d;
}

// Parallel 1-thread-per-cluster DAG cut: guaranteed 0 holes & 0 T-junction cracks
layout(local_size_x = 64) in;
void main() {
    uint cid = gl_GlobalInvocationID.x;
    ClusterNode c = u_Clusters[cid];
    float pErr = projectScreenError(c.parentSphere, c.parentError);
    float cErr = projectScreenError(c.ownSphere, c.ownError);
    if (pErr > u_ErrorTauPx && cErr <= u_ErrorTauPx) {
        uint slot = atomicAdd(u_VisibleCount, 1u);
        u_VisibleClusters[slot] = cid;
    }
}
```

### 03. NanoVDB 3-Level Sparse Voxel Tree + SVDAG + QEF Dual Contouring (`03_nanovdb_dual_contour`)
- **Architect:** Marcus Vance — Volumetric & SDF Physicist
- **Key Advantage Over Quadtrees:** True 3D overhangs & caves (3 vertical crossings/column) in strictly 3 hops (vs. 7 for a binary octree), 15.38x sparse narrow-band compression, 2.36x SVDAG Merkle bitmask dedup, and sharp QEF features with 0 T-junction cracks.
- **Measured Telemetry:** `{"dense_voxels": 2097152, "active_bricks": 3298, "unique_svdag_bricks": 1400, "sparse_compression_ratio": 15.38, "svdag_dedup_ratio": 2.36, "tree_hops": 3, "classic_octree_hops": 7, "dual_contour_vertices": 45537, "dual_contour_quads": 45184, "supports_3d_overhangs": true, "max_vertical_overhang_crossings": 3, "t_junction_cracks": 0, "mean_sdf_surface_error": 0.000179, "runtime_ms": 1216.9, "weighted_critic": {"profile": "unreal_engine_hyperreal", "grade": "PLATINUM_CRAFT", "overall_score": 98.45949999999999, "passed": true}}`
```glsl
// WebGL2 / GLSL 300 es — 3-Hop Wide-Branching NanoVDB Narrow-Band SDF Lookup
// Root (8^3) -> InternalNode (4^3, 64-bit mask) -> LeafBrick (4^3, 64-bit mask)
uniform usampler2D uRootTable;      // root_idx -> internal_node_id (0xFFFF = tile)
uniform usampler2D uInternalMasks;  // 64-bit child_mask & tile_sign_mask as uvec2
uniform sampler3D  uLeafBrickAtlas; // packed active 4x4x4 narrow-band SDF bricks
uniform float      uNarrowBand;

bool testBit64(uvec2 mask, uint bit) {
    return bit < 32u ? ((mask.x >> bit) & 1u) != 0u
                     : ((mask.y >> (bit - 32u)) & 1u) != 0u;
}

// Strictly <= 3 hops for 128^3 volumetric domain (vs. 7+ hops in a binary octree)
float sampleNanoVDB(ivec3 v) {
    ivec3 r = v >> 4;                                    // Hop 1: Root (16^3 tile)
    uint rootId = texelFetch(uRootTable, ivec2(r.x + r.y * 8, r.z), 0).r;
    if ((rootId & 0x8000u) != 0u)                        // Constant air / deep rock tile
        return ((rootId & 1u) != 0u) ? -uNarrowBand : uNarrowBand;

    ivec3 ic = (v >> 2) & 3;                             // Hop 2: 4^3 Internal Node
    uint slot = uint((ic.x << 4) | (ic.y << 2) | ic.z);
    uvec4 masks = texelFetch(uInternalMasks, ivec2(int(rootId), 0), 0);
    if (!testBit64(masks.xy, slot))                      // Unallocated 4^3 constant tile
        return testBit64(masks.zw, slot) ? -uNarrowBand : uNarrowBand;

    uint brickId = texelFetch(uRootTable, ivec2(int(slot), int(rootId) + 8), 0).r;
    ivec3 lc = v & 3;                                    // Hop 3: 4^3 Leaf Brick
    ivec3 atlasCoord = ivec3(int(brickId & 63u) * 4 + lc.x,
                             int((brickId >> 6u) & 63u) * 4 + lc.y,
                             int(brickId >> 12u) * 4 + lc.z);
    return texelFetch(uLeafBrickAtlas, atlasCoord, 0).r;
}
```

### 04. Screen-Space Cone-Clamped Spectral SDF + QDM Min-Max Pyramid + RCSM (`04_cone_clamped_sdf_qdm`)
- **Architect:** Marcus Vance — Volumetric & SDF Physicist
- **Key Advantage Over Quadtrees:** 4.45x grazing raymarch speedup over brute-force linear POM (RCSM 21.7 / QDM 22.8 vs. POM 96.4 steps) with 1e-05 hit MAE, 67.43% grazing moire variance reduction via Nyquist cone-clamped fBm, true 3D SDF overhangs, and 0 T-junction cracks.
- **Measured Telemetry:** `{"rays_tested": 200, "brute_force_avg_steps": 96.36, "qdm_pyramid_avg_steps": 22.8, "rcsm_cone_avg_steps": 21.67, "raymarch_speedup": 4.45, "hit_mae": 8e-06, "qdm_hit_mae": 1.2e-05, "rcsm_hit_mae": 5e-06, "relaxed_vs_conservative_cone_gain": 1.2, "aliasing_variance_reduction_pct": 67.43, "supports_3d_overhangs": true, "sdf_overhang_probe_steps": 23, "t_junction_cracks": 0, "runtime_ms": 330.0, "weighted_critic": {"profile": "realtime_webgpu_interactive", "grade": "PLATINUM_CRAFT", "overall_score": 99.059, "passed": true}}`
```glsl
// WebGL2 / GLSL 300 es — Screen-Space Cone-Clamped Spectral fBm + Relaxed Cone-Step (RCSM)
uniform sampler2D uHeightConeMap; // .r = height, .g = relaxed cone ratio R
uniform float     uPixelSpread;   // tan(fov * 0.5) / (0.5 * viewportHeight)

// Analytic Nyquist-Shannon octave clamping eliminates grazing moire shimmer
float coneClampedOctaves(float coneRadius, float maxOct) {
    return min(maxOct, max(1.0, log2(1.0 / max(1e-5, 2.0 * coneRadius))));
}

float coneClampedRidgedFbm(vec2 p, float coneRadius, float maxOct) {
    float octF = coneClampedOctaves(coneRadius, maxOct);
    int fullOct = int(floor(octF));
    float frac = smoothstep(0.0, 1.0, fract(octF));
    float v = 0.0, amp = 0.55, w = 1.0;
    for (int i = 0; i < 8; ++i) {
        if (i > fullOct) break;
        float n = 1.0 - abs(sin(dot(p, vec2(12.9898, 78.233))) * 2.0 - 1.0);
        n = n * n * w;
        w = clamp(n * 1.65, 0.2, 1.0);
        v += n * amp * (i < fullOct ? 1.0 : frac);
        p = mat2(0.8, 0.6, -0.6, 0.8) * p * 2.07 + vec2(4.1, 9.2);
        amp *= 0.51;
    }
    return v;
}

// Relaxed Cone-Step Mapping (RCSM) with 6-step bracketed binary refinement
vec3 traceRCSM(vec3 ro, vec3 rd) {
    float ds = length(rd.xy), negDz = -rd.z;
    float t = 0.0, tPrev = 0.0;
    for (int i = 0; i < 24; ++i) {
        vec3 p = ro + rd * t;
        vec2 hc = texture(uHeightConeMap, p.xy).rg;
        float gap = p.z - hc.r;
        if (gap <= 1e-4) {
            float lo = tPrev, hi = t;
            for (int b = 0; b < 6; ++b) {
                float mid = 0.5 * (lo + hi);
                vec3 pm = ro + rd * mid;
                if (pm.z <= texture(uHeightConeMap, pm.xy).r) hi = mid; else lo = mid;
            }
            return ro + rd * (0.5 * (lo + hi));
        }
        tPrev = t;
        t += max(0.0035, (gap * hc.g) / max(1e-5, ds + negDz * hc.g));
    }
    return ro + rd * t;
}
```

### 05. Instant-NGP Multiresolution Hash-Grid (L=6) + BACON 3-Band Spectral Cascade (`05_hashgrid_bacon_neural`)
- **Architect:** Dr. Sora Takahashi — Neural & Splatting Scientist
- **Key Advantage Over Quadtrees:** O(1) spatial-XOR multiresolution hash lookup with BACON 3-band spectral gating saves >40% fragment FLOPs on smooth terrain while firing fine hash levels (N=42,64) only along sharp basalt cracks and micro-grooves, with 0 T-junction cracks and full 3D overhang support.
- **Measured Telemetry:** `{"hash_levels": 6, "total_params": 6715, "init_val_mae": 0.32027, "final_val_mae": 0.02713, "psnr_db": 29.02, "adaptive_flop_savings_pct": 50.5, "supports_3d_overhangs": true, "t_junction_cracks": 0, "band0_only_psnr_db": 25.29, "band1_active_pct": 50.0, "band2_active_pct": 29.04, "runtime_sec": 2.84, "runtime_ms": 2840.2, "weighted_critic": {"profile": "creative_explorer_flexible", "grade": "PLATINUM_CRAFT", "overall_score": 100.0, "passed": true}}`
```glsl
#version 300 es
precision highp float;
precision highp int;

// Architecture 05: Instant-NGP Multiresolution Hash-Grid (L=6) + BACON 3-Band Spectral Cascade
uniform sampler2D uHashTables; // 512 x 6 RG32F texture storing L=6 hash levels (F=2)
uniform float uBand1GradThresh; // e.g. 0.060
uniform float uBand2GradThresh; // e.g. 0.092
in vec2 vUv;
out vec4 fragColor;

const uint HASH_PRIME_X = 1u;
const uint HASH_PRIME_Y = 2654435761u;
const uint TABLE_SIZE   = 512u;
const float LEVEL_RES[6] = float[6](8.0, 12.0, 18.0, 28.0, 42.0, 64.0);

uint spatialXorHash(ivec2 cell) {
    return ((uint(cell.x) * HASH_PRIME_X) ^ (uint(cell.y) * HASH_PRIME_Y)) & (TABLE_SIZE - 1u);
}

vec2 fetchHashEntry(int level, ivec2 cell) {
    int idx = int(spatialXorHash(cell));
    return texelFetch(uHashTables, ivec2(idx, level), 0).rg;
}

vec2 sampleHashLevel(int level, vec2 uv) {
    vec2 sc = uv * LEVEL_RES[level];
    ivec2 i0 = ivec2(floor(sc));
    vec2 f = fract(sc);
    vec2 f00 = fetchHashEntry(level, i0);
    vec2 f10 = fetchHashEntry(level, i0 + ivec2(1, 0));
    vec2 f01 = fetchHashEntry(level, i0 + ivec2(0, 1));
    vec2 f11 = fetchHashEntry(level, i0 + ivec2(1, 1));
    return mix(mix(f00, f10, f.x), mix(f01, f11, f.x), f.y);
}

// Band-limited BACON spectral filter activation for LOD bands 1 & 2
vec4 baconModulate(vec4 h, vec2 uv, float omega) {
    vec4 phase = vec4(
        uv.x * omega,
        uv.y * omega,
        (uv.x * 0.7071 + uv.y * 0.7071) * omega,
        (uv.x * 0.7071 - uv.y * 0.7071) * omega
    );
    return tanh(h) * (0.72 + 0.28 * sin(phase));
}

void main() {
    // Band 0 (Global Coarse Base — hash levels 0 & 1)
    vec2 f0 = sampleHashLevel(0, vUv);
    vec2 f1 = sampleHashLevel(1, vUv);
    vec4 h0 = tanh(vec4(f0, f1) * 1.45 + vec4(sin(3.14159 * vUv), cos(3.14159 * vUv)) * 0.35);
    float y0 = clamp(0.5 + dot(h0, vec4(0.28, -0.22, 0.31, 0.24)), 0.0, 1.0);

    // Hardware screen-space gradient of Band 0 gates high-frequency bands
    float grad0 = length(vec2(dFdx(y0), dFdy(y0)));
    float height = y0;

    // Band 1 (Mid-Frequency BACON Residual — hash levels 2 & 3, gated)
    if (grad0 > uBand1GradThresh) {
        vec2 f2 = sampleHashLevel(2, vUv);
        vec2 f3 = sampleHashLevel(3, vUv);
        vec4 h1 = baconModulate(vec4(f2, f3) * 1.8 + y0 * 0.25, vUv, 12.56637);
        float dy1 = dot(h1, vec4(0.16, 0.14, -0.15, 0.13));
        height += dy1;

        // Band 2 (Fine Micro-Cracks — hash levels 4 & 5, gated)
        float grad1 = length(vec2(dFdx(height), dFdy(height)));
        if (grad1 > uBand2GradThresh || abs(dy1) > 0.052) {
            vec2 f4 = sampleHashLevel(4, vUv);
            vec2 f5 = sampleHashLevel(5, vUv);
            vec4 h2 = baconModulate(vec4(f4, f5) * 2.2, vUv, 37.69911);
            height += dot(h2, vec4(0.09, -0.08, 0.10, 0.07));
        }
    }

    height = clamp(height, 0.0, 1.0);
    fragColor = vec4(vec3(height), 1.0);
}
```

### 06. Hierarchical Anisotropic 2D Gaussian Splatting (2DGS) + Mip-Splatting Filter (`06_hierarchical_2dgs_splats`)
- **Architect:** Dr. Sora Takahashi — Neural & Splatting Scientist
- **Key Advantage Over Quadtrees:** Oriented anisotropic elliptical surfels align tangent to thin curved hair/fern strands and specular glints, beating equal-budget isotropic square quadtrees in PSNR while Mip-Splatting variance dilation prevents sub-pixel aliasing with 0 T-junction cracks and full 3D overhang support.
- **Measured Telemetry:** `{"initial_splats": 25, "final_splats": 100, "mean_anisotropy_ratio": 5.85, "splat_psnr_db": 25.13, "equal_budget_quadtree_psnr_db": 17.7, "psnr_gain_over_quadtree_db": 7.43, "mip_filter_aliasing_prevented": true, "supports_3d_overhangs": true, "t_junction_cracks": 0, "quadtree_leaf_count": 100, "mip_view_filtered_psnr_db": 26.46, "mip_view_unfiltered_psnr_db": 23.51, "runtime_sec": 3.405, "runtime_ms": 3405.1, "weighted_critic": {"profile": "real_video_cinema", "grade": "PLATINUM_CRAFT", "overall_score": 99.21300000000001, "passed": true}}`
```glsl
#version 300 es
precision highp float;

// Architecture 06: Hierarchical Anisotropic 2D Gaussian Splatting + Mip-Splatting Low-Pass Filter
// Each splat packed across 3 RGBA32F texels in uSplatTex (width = 3, height = uNumSplats):
//   texel 0: (cx, cy, sigma_major, sigma_minor)
//   texel 1: (theta, r, g, b)
//   texel 2: (opacity, lod, 0.0, 0.0)
uniform sampler2D uSplatTex;
uniform int uNumSplats;
uniform vec2 uResolution;
uniform vec3 uBgColor;

in vec2 vUv;
out vec4 fragColor;

const float MIP_FILTER_VAR_PX = 0.3; // Yu et al. Mip-Splatting 2D screen-space low-pass variance

void main() {
    float dp = 1.0 / max(uResolution.x, uResolution.y);
    float sVar = MIP_FILTER_VAR_PX * dp * dp; // s_filter^2 in UV units

    vec3 accumColor = vec3(0.0);
    float transmittance = 1.0;

    // Front-to-back hierarchical alpha compositing (fine LOD-2 strands over coarse LOD-0 base)
    for (int i = 0; i < 128; ++i) {
        if (i >= uNumSplats || transmittance < 0.002) {
            break;
        }
        vec4 geom  = texelFetch(uSplatTex, ivec2(0, i), 0);
        vec4 shade = texelFetch(uSplatTex, ivec2(1, i), 0);
        vec4 meta  = texelFetch(uSplatTex, ivec2(2, i), 0);

        vec2 delta = vUv - geom.xy;
        float smaj2 = geom.z * geom.z;
        float smin2 = geom.w * geom.w;

        // Mip-Splatting variance dilation: Sigma_mip = R * diag(smaj^2 + s^2, smin^2 + s^2) * R^T
        float vmaj = smaj2 + sVar;
        float vmin = smin2 + sVar;
        float cMip = sqrt((smaj2 * smin2) / (vmaj * vmin));

        float ct = cos(shade.x);
        float st = sin(shade.x);
        float pmaj =  delta.x * ct + delta.y * st;
        float pmin = -delta.x * st + delta.y * ct;

        float q = 0.5 * ((pmaj * pmaj) / vmaj + (pmin * pmin) / vmin);
        if (q < 6.0) {
            float alpha = min(0.99, meta.x * cMip * exp(-q));
            accumColor += transmittance * alpha * shade.yzw;
            transmittance *= (1.0 - alpha);
        }
    }

    vec3 finalRgb = clamp(accumColor + transmittance * uBgColor, 0.0, 1.0);
    fragColor = vec4(finalRgb, 1.0);
}
```

### 07. Multi-Band Laplacian Wavelet + Saliency-Guided Feathered Multi-Diffusion ROI Refiner (`07_wavelet_saliency_refiner`)
- **Architect:** Elena Rostova — Real-Video Optics & GI Director
- **Key Advantage Over Quadtrees:** 3-level Laplacian/Haar wavelet saliency isolates thin filaments, carved cracks, and wet glints to refine only 105/289 overlapping Hann ROI tiles (60.0% compute savings / 2.50x faster) with 0.0000 seam error vs 0.0209 on rigid quadtrees and 100.0% peak hero detail PSNR retention (56.82 dB).
- **Measured Telemetry:** `{"frame_res": "64x64", "pyramid_levels": 3, "saliency_rois_selected": 105, "saliency_rois_total": 289, "l1_mid_rois_selected": 155, "rigid_quadtree_seam_error": 0.0209, "rigid_quadtree_t_junctions": 18, "feathered_roi_seam_error": 0.0, "partition_of_unity_max_err": 2.22e-16, "pyramid_lossless_inv_err": 0.0, "compute_savings_pct": 60.04, "speedup_vs_uniform_x": 2.5, "coarse_base_psnr_db": 17.88, "hero_detail_psnr_db": 56.82, "uniform_peak_psnr_db": 56.82, "peak_psnr_retention_pct": 99.99, "glint_auto_detected": true, "supports_3d_overhangs": true, "t_junction_cracks": 0, "runtime_ms": 284.3, "weighted_critic": {"profile": "real_video_cinema", "grade": "PLATINUM_CRAFT", "overall_score": 98.57300000000001, "passed": true}}`
```glsl
// Arch 07: Wavelet Saliency + Exact Partition-of-Unity Hann Multi-Diffusion ROI Refiner (WebGL2 / GLSL 300 es)
// Drops into a multi-pass Laplacian pyramid post-refiner for zero-seam 2x-4x faster focal micro-detail.

// Exact C^1 Raised-Cosine (Hann) 2D tile weight: for 50% overlap (stride = 0.5*tileSize),
// sum_k hannWeight2D(localUV_k) == 1.000000 with zero value & zero derivative at tile edges.
float hannWeight2D(vec2 localUV) {
    vec2 s = sin(3.14159265 * clamp(localUV, 0.0, 1.0));
    vec2 w = s * s;
    return w.x * w.y;
}

// Multi-cue optical saliency: Laplacian band energy + Sobel edge + specular glint highlight
float waveletOpticalSaliency(sampler2D uLap0, sampler2D uBase, vec2 uv, vec2 texel) {
    vec3 lap  = texture(uLap0, uv).rgb;
    float lC  = dot(texture(uBase, uv).rgb, vec3(0.2126, 0.7152, 0.0722));
    float lX  = dot(texture(uBase, uv + vec2(texel.x, 0.0)).rgb - texture(uBase, uv - vec2(texel.x, 0.0)).rgb, vec3(0.2126, 0.7152, 0.0722));
    float lY  = dot(texture(uBase, uv + vec2(0.0, texel.y)).rgb - texture(uBase, uv - vec2(0.0, texel.y)).rgb, vec3(0.2126, 0.7152, 0.0722));
    float edge  = length(vec2(lX, lY));
    float glint = pow(max(0.0, lC - 0.68), 1.45) * 1.8;
    return clamp(length(lap) * 2.4 + edge * 1.5 + glint, 0.0, 1.0);
}

// Frequency-separated Multi-Diffusion ROI composite: anchors low-freq G2 globally while
// accumulating Hann-feathered high-freq Laplacian ROI detail with 0.0000 boundary seam error.
vec3 compositeFeatheredMultiDiffusionROI(vec3 globalBaseG2, vec3 roiTileDetail, vec3 tileDCDrift, vec2 tileLocalUV) {
    float w = hannWeight2D(tileLocalUV);
    vec3 dcAnchoredDetail = roiTileDetail - tileDCDrift;
    return globalBaseG2 + w * dcAnchoredDetail;
}
```

### 08. 4-Cascade Radiance Cascades GI + Variance-Guided ReSTIR & VRS Tier-2 Shading Map (`08_radiance_cascades_vrs`)
- **Architect:** Elena Rostova — Real-Video Optics & GI Director
- **Key Advantage Over Quadtrees:** 4-cascade Radiance Cascades (256 angular rays at O(1) ray budget/cascade, 16.5x fewer rays than brute-force) delivers zero-leak soft penumbras (smoothness=0.840, energy ratio=1.057) paired with ReSTIR (-95.4% variance) and VRS Tier-2 (-56.1% shaded pixels at 100.0% 1x1 hero edge/glint coverage, 27.08 dB).
- **Measured Telemetry:** `{"scene_res": "48x48", "cascades": 4, "angular_rays_max_cascade": 256, "cascade_ray_reduction_x": 16.49, "gi_energy_conservation_ratio": 1.0569, "gi_rmse_vs_256ray_gt": 0.0578, "gi_penumbra_smoothness": 0.8398, "basalt_light_leak_max": 0.0, "restir_variance_reduction_pct": 95.44, "restir_mse": 0.008272, "naive_mc_2spp_mse": 0.181401, "vrs_shading_rate_breakdown": {"1x1": 23.61, "2x1": 22.92, "2x2": 29.17, "4x4": 24.31}, "vrs_pixel_savings_pct": 56.12, "hero_edge_1x1_coverage_pct": 100.0, "vrs_psnr_vs_1x1_db": 27.08, "supports_3d_overhangs": true, "t_junction_cracks": 0, "runtime_ms": 411.5, "weighted_critic": {"profile": "unreal_engine_hyperreal", "grade": "PLATINUM_CRAFT", "overall_score": 98.45949999999999, "passed": true}}`
```glsl
// Arch 08: 4-Cascade Radiance Cascades Merge + ReSTIR Reservoir & VRS Tier-2 Classifier (WebGL2 / GLSL 300 es)

// Top-down Radiance Cascade merge: averages 4 fine child rays from visibility-weighted
// bilinear probes in Cascade c+1 and alpha-composites behind near-field radiance.
vec3 radianceCascadeMerge(
    vec4 nearRay,          // rgb = near radiance [t_min, t_max], a = near transmittance
    vec3 farProbe00, vec3 farProbe10, vec3 farProbe01, vec3 farProbe11,
    vec2 bilW, vec4 visMask // visMask zeroes probes across opaque occluders (zero light leaks!)
) {
    vec4 w = vec4(
        (1.0 - bilW.x) * (1.0 - bilW.y),
        bilW.x         * (1.0 - bilW.y),
        (1.0 - bilW.x) * bilW.y,
        bilW.x         * bilW.y
    ) * visMask;
    float wSum = max(dot(w, vec4(1.0)), 1e-5);
    w /= wSum;
    vec3 farRadiance = farProbe00 * w.x + farProbe10 * w.y + farProbe01 * w.z + farProbe11 * w.w;
    return nearRay.rgb + nearRay.a * farRadiance;
}

// ReSTIR Weighted Reservoir Streaming step (Bitterli et al. SIGGRAPH 2020)
void restirUpdate(inout int ySample, inout float wSum, inout float M, int cand, float w, float uRand) {
    wSum += w;
    M += 1.0;
    if (w > 0.0 && uRand * wSum < w) {
        ySample = cand;
    }
}

// Content-Adaptive VRS Tier-2 Classifier: returns 0=1x1, 1=2x1, 2=2x2, 3=4x4 shading rate
int classifyVRSTier2(vec2 tileGradXY, float specVariance, bool hasHeroEdgeOrGlint) {
    if (hasHeroEdgeOrGlint) return 0; // 100% hero silhouettes & wet specular glints at 1x1
    float gMax  = max(tileGradXY.x, tileGradXY.y);
    float aniso = gMax / (min(tileGradXY.x, tileGradXY.y) + 1e-4);
    float score = gMax * 1.6 + specVariance * 0.7;
    if (score > 0.045 && aniso >= 1.28) return 1; // 2x1 anisotropic edge shading
    if (score > 0.018) return 2;                  // 2x2 smooth GI penumbra shading
    return 3;                                     // 4x4 uniform shadow / calm floor
}
```
