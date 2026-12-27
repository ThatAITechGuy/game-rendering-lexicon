# Adaptive Multi-Scale Hyperrealism & AI/ML Tree Remake Benchmark Arena (14 Architectures vs. Classic Quadtree)

> **Generated (UTC):** `2026-12-27T20:59:27.985213+00:00` · **Zero External Dependencies (Pure Python 3 Stdlib + WebGL2)**
> **Live Interactive Split-Screen GPU Studio:** [`AdaptiveWorkbench.html`](../AdaptiveWorkbench.html) · **Supplementary Layers Report:** [`SUPPLEMENTARY_STACK_REPORT.md`](../supplementary_layers/SUPPLEMENTARY_STACK_REPORT.md)

## Baseline Failure Mode: Classic Recursive Adaptive Quadtree
- **Leaves / Triangles:** `1021` leaves (`2042` triangles), max depth `5`
- **T-Junction Cracks Detected:** **`8`** (depth-mismatch boundary gaps)
- **3D Overhangs / Caves Supported:** **`False`** (strictly 2.5D heightfield)
- **Reconstruction Quality:** `PSNR = 32.15 dB` (`MSE = 0.000609`)

## Head-to-Head Measured Results Across All 14 Modern Architectures (01-08 GPU + 09-14 AI/ML Tree Remakes)

| # | Architecture | Specialist Persona | T-Junction Cracks | 3D Overhangs | Measured Key Highlight | Weighted Critic | Runtime |
|---|---|---|---:|:---:|---|---|---:|
| `01` | **Concurrent Binary Tree (CBT) Longest-Edge Bisection + CDLOD Morphing** | Dr. Evelyn Kestrel — GPU Geometry Architect | `0` | No | PSNR=33.57 dB | `PLATINUM_CRAFT` (**97.75949999999999**) | `1034.7 ms` |
| `02` | **Nanite-Style Hierarchical Cluster DAG (Virtualized Micro-Polygon Meshlets)** | Dr. Evelyn Kestrel — GPU Geometry Architect | `0` | YES | PSNR=60.66 dB; 9.49x far-cut reduction | `PLATINUM_CRAFT` (**98.45949999999999**) | `942.2 ms` |
| `03` | **NanoVDB 3-Level Sparse Voxel Tree + SVDAG + QEF Dual Contouring** | Marcus Vance — Volumetric & SDF Physicist | `0` | YES | 15.4x sparse compression; 2.36x SVDAG dedup | `PLATINUM_CRAFT` (**98.45949999999999**) | `3570.2 ms` |
| `04` | **Screen-Space Cone-Clamped Spectral SDF + QDM Min-Max Pyramid + RCSM** | Marcus Vance — Volumetric & SDF Physicist | `0` | YES | 4.45x raymarch speedup; -67.4% alias shimmer | `PLATINUM_CRAFT` (**99.059**) | `949.9 ms` |
| `05` | **Instant-NGP Multiresolution Hash-Grid (L=6) + BACON 3-Band Spectral Cascade** | Dr. Sora Takahashi — Neural & Splatting Scientist | `0` | YES | PSNR=29.02 dB; -50.5% neural FLOPs | `PLATINUM_CRAFT` (**100.0**) | `8867.4 ms` |
| `06` | **Hierarchical Anisotropic 2D Gaussian Splatting (2DGS) + Mip-Splatting Filter** | Dr. Sora Takahashi — Neural & Splatting Scientist | `0` | YES | 2DGS PSNR=25.13 dB; +7.43 dB vs Quadtree | `PLATINUM_CRAFT` (**99.21300000000001**) | `17472.5 ms` |
| `07` | **Multi-Band Laplacian Wavelet + Saliency-Guided Feathered Multi-Diffusion ROI Refiner** | Elena Rostova — Real-Video Optics & GI Director | `0` | YES | seam=0.0000; -60.0% ROI compute | `PLATINUM_CRAFT` (**98.57300000000001**) | `1443.0 ms` |
| `08` | **4-Cascade Radiance Cascades GI + Variance-Guided ReSTIR & VRS Tier-2 Shading Map** | Elena Rostova — Real-Video Optics & GI Director | `0` | YES | -56.1% VRS shaded px; -95.4% ReSTIR var | `PLATINUM_CRAFT` (**98.45949999999999**) | `2858.1 ms` |
| `09` | **Submanifold Sparse Convolutional Octree (O-CNN / Minkowski)** | Dr. Aris Thorne — Sparse 3D Conv & OctFormer Architect | `0` | YES | PSNR=55.23 dB; 14.6x sparse mem; -97.4% sparse conv FLOPs | `PLATINUM_CRAFT` (**98.45949999999999**) | `9498.8 ms` |
| `10` | **Morton & 3D Hilbert Serialized Style-Transformer Octree (OctFormer + PTv3 + Per-Depth FiLM)** | Dr. Aris Thorne — Sparse 3D Conv & OctFormer Architect | `0` | YES | PSNR=30.74 dB; 74.4x O(N) attn; +20.0% Hilbert locality | `PLATINUM_CRAFT` (**99.7295**) | `12066.1 ms` |
| `11` | **2-Stage Sparse Octree Diffusion & Rectified Flow / SLAT (XCube + TRELLIS + Direct3D-S2)** | Dr. Mei-Ling Zhou — Sparse Diffusion & Neural BVH Scientist | `0` | YES | PSNR=22.11 dB; 74.8x SSA speedup; 11.9x sparse tokens | `PLATINUM_CRAFT` (**100.0**) | `13216.8 ms` |
| `12` | **Neural BVH Ray-Query MLP (N-BVH SIGGRAPH 2024) + MoE Learned Split-Policy Tree** | Dr. Mei-Ling Zhou — Sparse Diffusion & Neural BVH Scientist | `0` | YES | PSNR=20.06 dB; 26.0x N-BVH compress; -60.1% MoE FLOPs | `PLATINUM_CRAFT` (**98.45949999999999**) | `2365.9 ms` |
| `13` | **Coarse-to-Fine QuadTree Attention (ICLR 2022) + Spectral Wavelet Token Pyramid** | Dr. Julian Reyes — QuadTree Attention & Hybrid Bus Architect | `0` | No | PSNR=33.89 dB; 218.4x QuadTree attn; -56.0% bokeh pruned | `PLATINUM_CRAFT` (**97.058**) | `2302.7 ms` |
| `14` | **Hybrid Deterministic-Lock Tree + Hot-Swappable Neural Residual Injection Bus** | Dr. Julian Reyes — QuadTree Attention & Hybrid Bus Architect | `0` | YES | PSNR=45.18 dB; floaters=0 | `PLATINUM_CRAFT` (**98.9995**) | `2086.1 ms` |

## Detailed Per-Architecture Engineering Readouts & GLSL Hooks

### 01. Concurrent Binary Tree (CBT) Longest-Edge Bisection + CDLOD Morphing (`01_cbt_leb_cdlod`)
- **Architect:** Dr. Evelyn Kestrel — GPU Geometry Architect
- **Key Advantage Over Quadtrees:** 1-bit/leaf flat GPU CBT bitfield with matched diamond Longest-Edge Bisection guarantees mathematically 0 T-junction cracks, diagonal canyon alignment, and C0 pop-free CDLOD concentric ring morphing.
- **Measured Telemetry:** `{"triangles": 1932, "t_junction_cracks": 0, "supports_3d_overhangs": false, "mse": 0.000439, "psnr_db": 33.57, "cdlod_rings": 6, "max_morph_pop": 0.0, "compute_speedup": 8.48, "cbt_max_depth": 14, "cbt_bitfield_bytes": 2048, "refinement_passes": 15, "unique_vertices": 1014, "area_error": 0.0, "runtime_ms": 1034.7, "weighted_critic": {"profile": "unreal_engine_hyperreal", "grade": "PLATINUM_CRAFT", "overall_score": 97.75949999999999, "passed": true}}`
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
- **Measured Telemetry:** `{"total_source_tris": 5502, "dag_levels": 7, "meshlet_clusters": 225, "leaf_clusters": 115, "dag_groups": 57, "avg_leaf_cluster_tris": 47.8, "active_cut_tris_near": 4830, "active_cut_tris_mid": 2726, "active_cut_tris_far": 580, "active_lod_levels_near": [0, 1], "active_lod_levels_mid": [0, 1, 2], "active_lod_levels_far": [4], "cut_coverage_errors": 0, "t_junction_cracks": 0, "supports_3d_overhangs": true, "overhang_tris_captured": 499, "overhang_multi_layer_columns": 72, "compute_reduction_ratio": 9.49, "dag_storage_overhead_ratio": 2.11, "mse": 8.6e-07, "psnr_db": 60.66, "runtime_ms": 942.2, "weighted_critic": {"profile": "unreal_engine_hyperreal", "grade": "PLATINUM_CRAFT", "overall_score": 98.45949999999999, "passed": true}}`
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
- **Measured Telemetry:** `{"dense_voxels": 2097152, "active_bricks": 3298, "unique_svdag_bricks": 1400, "sparse_compression_ratio": 15.38, "svdag_dedup_ratio": 2.36, "tree_hops": 3, "classic_octree_hops": 7, "dual_contour_vertices": 45537, "dual_contour_quads": 45184, "supports_3d_overhangs": true, "max_vertical_overhang_crossings": 3, "t_junction_cracks": 0, "mean_sdf_surface_error": 0.000179, "runtime_ms": 3570.2, "weighted_critic": {"profile": "unreal_engine_hyperreal", "grade": "PLATINUM_CRAFT", "overall_score": 98.45949999999999, "passed": true}}`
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
- **Measured Telemetry:** `{"rays_tested": 200, "brute_force_avg_steps": 96.36, "qdm_pyramid_avg_steps": 22.8, "rcsm_cone_avg_steps": 21.67, "raymarch_speedup": 4.45, "hit_mae": 8e-06, "qdm_hit_mae": 1.2e-05, "rcsm_hit_mae": 5e-06, "relaxed_vs_conservative_cone_gain": 1.2, "aliasing_variance_reduction_pct": 67.43, "supports_3d_overhangs": true, "sdf_overhang_probe_steps": 23, "t_junction_cracks": 0, "runtime_ms": 949.9, "weighted_critic": {"profile": "realtime_webgpu_interactive", "grade": "PLATINUM_CRAFT", "overall_score": 99.059, "passed": true}}`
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
- **Measured Telemetry:** `{"hash_levels": 6, "total_params": 6715, "init_val_mae": 0.32027, "final_val_mae": 0.02713, "psnr_db": 29.02, "adaptive_flop_savings_pct": 50.5, "supports_3d_overhangs": true, "t_junction_cracks": 0, "band0_only_psnr_db": 25.29, "band1_active_pct": 50.0, "band2_active_pct": 29.04, "runtime_sec": 8.866, "runtime_ms": 8867.4, "weighted_critic": {"profile": "creative_explorer_flexible", "grade": "PLATINUM_CRAFT", "overall_score": 100.0, "passed": true}}`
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
- **Measured Telemetry:** `{"initial_splats": 25, "final_splats": 100, "mean_anisotropy_ratio": 5.85, "splat_psnr_db": 25.13, "equal_budget_quadtree_psnr_db": 17.7, "psnr_gain_over_quadtree_db": 7.43, "mip_filter_aliasing_prevented": true, "supports_3d_overhangs": true, "t_junction_cracks": 0, "quadtree_leaf_count": 100, "mip_view_filtered_psnr_db": 26.46, "mip_view_unfiltered_psnr_db": 23.51, "runtime_sec": 17.471, "runtime_ms": 17472.5, "weighted_critic": {"profile": "real_video_cinema", "grade": "PLATINUM_CRAFT", "overall_score": 99.21300000000001, "passed": true}}`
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
- **Measured Telemetry:** `{"frame_res": "64x64", "pyramid_levels": 3, "saliency_rois_selected": 105, "saliency_rois_total": 289, "l1_mid_rois_selected": 155, "rigid_quadtree_seam_error": 0.0209, "rigid_quadtree_t_junctions": 18, "feathered_roi_seam_error": 0.0, "partition_of_unity_max_err": 2.22e-16, "pyramid_lossless_inv_err": 0.0, "compute_savings_pct": 60.04, "speedup_vs_uniform_x": 2.5, "coarse_base_psnr_db": 17.88, "hero_detail_psnr_db": 56.82, "uniform_peak_psnr_db": 56.82, "peak_psnr_retention_pct": 99.99, "glint_auto_detected": true, "supports_3d_overhangs": true, "t_junction_cracks": 0, "runtime_ms": 1443.0, "weighted_critic": {"profile": "real_video_cinema", "grade": "PLATINUM_CRAFT", "overall_score": 98.57300000000001, "passed": true}}`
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
- **Measured Telemetry:** `{"scene_res": "48x48", "cascades": 4, "angular_rays_max_cascade": 256, "cascade_ray_reduction_x": 16.49, "gi_energy_conservation_ratio": 1.0569, "gi_rmse_vs_256ray_gt": 0.0578, "gi_penumbra_smoothness": 0.8398, "basalt_light_leak_max": 0.0, "restir_variance_reduction_pct": 95.44, "restir_mse": 0.008272, "naive_mc_2spp_mse": 0.181401, "vrs_shading_rate_breakdown": {"1x1": 23.61, "2x1": 22.92, "2x2": 29.17, "4x4": 24.31}, "vrs_pixel_savings_pct": 56.12, "hero_edge_1x1_coverage_pct": 100.0, "vrs_psnr_vs_1x1_db": 27.08, "supports_3d_overhangs": true, "t_junction_cracks": 0, "runtime_ms": 2858.1, "weighted_critic": {"profile": "unreal_engine_hyperreal", "grade": "PLATINUM_CRAFT", "overall_score": 98.45949999999999, "passed": true}}`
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

### 09. Submanifold Sparse Convolutional Octree (O-CNN / Minkowski) (`09_sparse_conv_octree`)
- **Architect:** Dr. Aris Thorne — Sparse 3D Conv & OctFormer Architect
- **Key Advantage Over Quadtrees:** 3D Morton-hashed Submanifold Sparse 3D Conv stores only 11930/262144 surface voxels (14.6x memory compression, 97.36% FLOP savings vs. dense 64^3 3D CNN) with 0 dilated air voxels (preventing 2.89x regular-conv dilation across carved overhangs & caves), zero-shot cross-scale split F1=0.9345 (94.76% acc), PSNR=55.23 dB, and 0 T-junction cracks.
- **Measured Telemetry:** `{"t_junction_cracks": 0, "supports_3d_overhangs": true, "dense_grid_voxels": 262144, "active_surface_voxels": 11930, "surface_occupancy_pct": 4.55, "sparse_memory_compression_ratio": 14.57, "submanifold_flop_savings_pct": 97.36, "submanifold_sparse_flops": 15737084, "dense_3dcnn_flops": 597164032, "avg_active_neighbors_of_27": 15.58, "submanifold_dilated_air_voxels": 0, "regular_conv_hypothetical_dilated_voxels": 22585, "regular_sparse_conv_dilation_ratio": 2.89, "split_predictor_f1": 0.9345, "split_predictor_accuracy_pct": 94.76, "split_predictor_precision_pct": 89.41, "split_predictor_recall_pct": 97.87, "split_train_cells_16_to_32": 1683, "split_eval_cells_32_to_64": 7636, "split_bce_loss_start": 0.6931, "split_bce_loss_end": 0.1012, "psnr_db": 55.23, "nearest_voxel_psnr_db": 38.9, "hermite_psnr_gain_db": 16.34, "sdf_rmse": 0.001731, "sdf_mae": 0.001075, "overhang_vertical_bands": 4, "morton_roundtrip_verified": true, "runtime_ms": 9498.8, "weighted_critic": {"profile": "unreal_engine_hyperreal", "grade": "PLATINUM_CRAFT", "overall_score": 98.45949999999999, "passed": true}}`
```glsl
#version 300 es
precision highp float;
precision highp int;

// Architecture 09: Submanifold Sparse Convolutional Octree (O-CNN / Minkowski)
// True 3D Morton bit-interleaving hash map + 3x3x3 Submanifold Sparse gradient shading.
uniform usampler2D uMortonHashKeys;  // Open-addressing uint32 Morton keys (0xFFFFFFFF = empty air)
uniform usampler2D uMortonHashVals;  // Compact active voxel index [0 .. N_active - 1]
uniform sampler2D  uSparseFeatures;  // RGBA32F packed (sdf, gx, gy, gz) for active voxels ONLY
uniform int        uHashMask;        // Power-of-2 hash table size minus 1 (e.g. 16383)
uniform int        uAtlasWidth;      // 2D texture row stride for compact sparse storage

uint part1by2(uint n) {
    n &= 0x3FFu;
    n = (n | (n << 16u)) & 0x030000FFu;
    n = (n | (n << 8u))  & 0x0300F00Fu;
    n = (n | (n << 4u))  & 0x030C30C3u;
    n = (n | (n << 2u))  & 0x09249249u;
    return n;
}

uint encodeMorton3D(uvec3 p) {
    return (part1by2(p.z) << 2u) | (part1by2(p.y) << 1u) | part1by2(p.x);
}

// O(1) open-addressing Morton hash lookup: returns -1 for empty air (ZERO air storage!)
int lookupSparseVoxel(ivec3 v) {
    if (any(lessThan(v, ivec3(0))) || any(greaterThanEqual(v, ivec3(64)))) return -1;
    uint key = encodeMorton3D(uvec3(v));
    uint slot = ((key * 2654435761u) >> 14u) & uint(uHashMask);
    for (int probe = 0; probe < 8; ++probe) {
        int s = int((slot + uint(probe)) & uint(uHashMask));
        ivec2 tc = ivec2(s & 255, s >> 8);
        uint stored = texelFetch(uMortonHashKeys, tc, 0).r;
        if (stored == 0xFFFFFFFFu) return -1;
        if (stored == key) return int(texelFetch(uMortonHashVals, tc, 0).r);
    }
    return -1;
}

vec4 fetchSparseFeature(int idx) {
    return texelFetch(uSparseFeatures, ivec2(idx % uAtlasWidth, idx / uAtlasWidth), 0);
}

// 3x3x3 Submanifold Sparse 3D Convolution normal & cavity curvature shading
// Strictly accumulates active surface neighbors (P_out == P_in; zero air dilation!)
vec4 shadeSubmanifoldOctree(ivec3 voxelCoord, vec3 lightDir, vec3 viewDir) {
    int cIdx = lookupSparseVoxel(voxelCoord);
    if (cIdx < 0) return vec4(0.0); // Empty air skipped cleanly

    vec4 centerFeat = fetchSparseFeature(cIdx);
    vec3 gradAcc = vec3(0.0);
    float lapAcc = 0.0;
    float wSum = 0.0;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int nbIdx = lookupSparseVoxel(voxelCoord + ivec3(dx, dy, dz));
                if (nbIdx < 0) continue; // Submanifold rule: never dilate into empty air
                vec4 nbFeat = fetchSparseFeature(nbIdx);
                int m = abs(dx) + abs(dy) + abs(dz);
                float sw = (m == 1) ? 0.125 : ((m == 2) ? 0.0625 : ((m == 3) ? 0.03125 : 0.0));
                gradAcc += vec3(float(dx), float(dy), float(dz)) * (nbFeat.r * sw);
                if (m == 1) { lapAcc += (nbFeat.r - centerFeat.r); wSum += 1.0; }
            }
        }
    }

    vec3 N = normalize(mix(centerFeat.gba, gradAcc, 0.35) + vec3(1e-5));
    float cavityAO = clamp(1.0 - max(0.0, -lapAcc / max(wSum, 1.0)) * 8.5, 0.22, 1.0);
    float ndl = max(dot(N, lightDir), 0.0);
    vec3 H = normalize(lightDir + viewDir);
    float spec = pow(max(dot(N, H), 0.0), 48.0) * 0.45;
    vec3 basalt = vec3(0.18, 0.20, 0.23) * (0.16 + 0.84 * ndl) * cavityAO + vec3(spec);
    return vec4(basalt, 1.0);
}
```

### 10. Morton & 3D Hilbert Serialized Style-Transformer Octree (OctFormer + PTv3 + Per-Depth FiLM) (`10_morton_style_octformer`)
- **Architect:** Dr. Aris Thorne — Sparse 3D Conv & OctFormer Architect
- **Key Advantage Over Quadtrees:** 3D Hilbert serialization reduces 1D adjacent jump distance by 20.04% vs. Morton Z-order (12.7x better than random) across 2121 active 3D surface tokens; O(N*W) Windowed+Dilated OctFormer attention achieves 74.4x FLOP speedup (132.9x kernel speedup) vs. O(N^2) dense attention; independent Per-Depth FiLM style swaps across UE5/Cinema/VTuber lock coarse L0-L2 geometry to 0.000018 (<0.001) with 11629.2x disentanglement, PSNR=30.74 dB, and 0 T-junction cracks.
- **Measured Telemetry:** `{"t_junction_cracks": 0, "supports_3d_overhangs": true, "overhang_vertical_bands": 4, "active_octree_tokens": 2811, "depth_band_token_counts": {"L0_L2_coarse": 44, "L3_L4_mid": 646, "L5_L6_leaf": 2121}, "hilbert_bijection_and_step1_verified": true, "hilbert_mean_jump_dist": 0.08253, "morton_mean_jump_dist": 0.10322, "random_mean_jump_dist": 1.04469, "hilbert_locality_gain_pct": 20.04, "hilbert_vs_random_locality_x": 12.66, "hilbert_window_coherence_gain_pct": 19.07, "attention_window_size": 16, "attention_dilation_stride": 4, "attention_heads": 4, "linear_attention_flop_speedup": 74.37, "attention_kernel_flop_speedup": 132.93, "octformer_sparse_flops": 14764232, "dense_quadratic_attention_flops": 1097999608, "coarse_geometry_lock_error": 1.8e-05, "mid_lighting_shift_l2": 0.1352, "mid_drift_under_leaf_only_swap": 0.0, "leaf_style_shift_l2": 0.2045, "style_disentanglement_ratio": 11629.16, "style_interpolation_smooth": true, "style_interpolation_curve": [0.0, 0.0564, 0.1113, 0.1613, 0.2062], "cross_depth_style_swaps": {"unreal_to_real_video_cinema": {"coarse_lock_err": 1.8e-05, "mid_lighting_shift": 0.1716, "leaf_micro_shift": 0.2062}, "unreal_to_high_craft_vtuber_anime": {"coarse_lock_err": 1.3e-05, "mid_lighting_shift": 0.0988, "leaf_micro_shift": 0.2027}, "cinema_vs_vtuber_leaf_separation": 0.3214}, "psnr_db": 30.74, "sdf_psnr_db": 49.24, "rgb_psnr_db": 27.76, "readout_init_val_rmse": 0.46754, "readout_final_val_rmse": 0.11573, "runtime_ms": 12066.1, "weighted_critic": {"profile": "unreal_engine_hyperreal", "grade": "PLATINUM_CRAFT", "overall_score": 99.7295, "passed": true}}`
```glsl
#version 300 es
precision highp float;
precision highp int;

// Architecture 10: Morton & 3D Hilbert Serialized Style-Transformer Octree
// Independent Per-Depth FiLM / AdaIN Modulation across 3 Octree Depth Bands:
//   Band 0 (L0-L2 Coarse): macro silhouette & massing (locked during leaf style swap!)
//   Band 1 (L3-L4 Mid):    indirect GI lighting bounce & wet Fresnel reflections
//   Band 2 (L5-L6 Leaf):   continuous C^2 implicit micro-indentations / hair / film grain
uniform vec4 uFilmGammaCoarse; // (gamma_L0_L2) from Coarse Style Code w_coarse
uniform vec4 uFilmBetaCoarse;
uniform vec4 uFilmGammaMid;    // (gamma_L3_L4) from Mid Style Code w_mid
uniform vec4 uFilmBetaMid;
uniform vec4 uFilmGammaLeaf;   // (gamma_L5_L6) from Leaf Style Code w_leaf
uniform vec4 uFilmBetaLeaf;

uniform sampler2D uHilbertTokenAtlas; // Serialized OctFormer contextual token features
uniform vec3 uLightDir;
uniform vec3 uViewDir;

// Exact AdaIN / FiLM affine modulation: y = (1 + gamma(w)) * norm(h) + beta(w)
vec4 applyPerDepthFiLM(vec4 h, vec4 gamma, vec4 beta) {
    float mu = 0.25 * (h.x + h.y + h.z + h.w);
    vec4 c = h - vec4(mu);
    float invSig = inversesqrt(max(0.25 * dot(c, c), 1e-5));
    return (vec4(1.0) + gamma) * (c * invSig) + beta;
}

// ACES Filmic cinema tonemapper (zero clipped highlights or low-poly banding)
vec3 tonemapACES(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

// Shade a continuous 3D surface point using 3-Band FiLM-Modulated OctFormer Tokens
vec4 shadeStyleOctFormer(
    vec3 worldPos,
    vec3 baseNormal,
    ivec3 hilbertIndices // (coarseTokIdx, midTokIdx, leafTokIdx) along 3D Hilbert curve
) {
    vec4 hC = texelFetch(uHilbertTokenAtlas, ivec2(hilbertIndices.x & 255, hilbertIndices.x >> 8), 0);
    vec4 hM = texelFetch(uHilbertTokenAtlas, ivec2(hilbertIndices.y & 255, hilbertIndices.y >> 8), 0);
    vec4 hL = texelFetch(uHilbertTokenAtlas, ivec2(hilbertIndices.z & 255, hilbertIndices.z >> 8), 0);

    // 1. Coarse (L0-L2): macro silhouette & massing anchor (decoupled from w_mid/w_leaf)
    vec4 fCoarse = applyPerDepthFiLM(hC, uFilmGammaCoarse, uFilmBetaCoarse);
    vec3 macroN = normalize(baseNormal + 0.04 * tanh(fCoarse.xyz));

    // 2. Mid (L3-L4): indirect GI bounce tint & wet Fresnel reflections
    vec4 fMid = applyPerDepthFiLM(hM, uFilmGammaMid, uFilmBetaMid);
    vec3 bounceTint = clamp(vec3(0.38, 0.42, 0.48) + 0.24 * tanh(fMid.rgb), 0.05, 1.0);
    float wetness   = clamp(0.50 + 0.42 * tanh(fMid.a), 0.05, 1.0);

    // 3. Leaf (L5-L6): continuous C^2 implicit micro-indentations / hair flow / optical grain
    //    Zero low-poly faceting! Smooth analytic trigonometric micro-normal perturbation.
    vec4 fLeaf = applyPerDepthFiLM(hL, uFilmGammaLeaf, uFilmBetaLeaf);
    float freq = 26.0 + 10.0 * tanh(fLeaf.w);
    vec3 microGrad = vec3(
        cos(worldPos.x * freq + fLeaf.x) * sin(worldPos.y * freq + fLeaf.y),
        sin(worldPos.x * freq + fLeaf.x) * cos(worldPos.y * freq + fLeaf.y),
        cos((worldPos.x - worldPos.z) * freq * 0.7 + fLeaf.z)
    );
    vec3 N = normalize(macroN + 0.14 * tanh(fLeaf.x) * microGrad);

    // Physically-based wet basalt / hair / cinema shading
    vec3 L = normalize(uLightDir);
    vec3 V = normalize(uViewDir);
    vec3 H = normalize(L + V);
    float ndl = max(dot(N, L), 0.0);
    float ndv = max(dot(N, V), 0.001);
    float fresnel = mix(0.04, 0.96, pow(1.0 - ndv, 5.0)) * wetness;
    float rough = clamp(0.45 + 0.35 * tanh(fLeaf.y), 0.06, 0.92);
    float spec = pow(max(dot(N, H), 0.0), mix(96.0, 10.0, rough)) * (0.25 + 0.85 * fresnel);
    float filmGrain = 1.0 + 0.025 * tanh(fLeaf.z) * sin(dot(worldPos.xy, vec2(127.1, 311.7)));

    vec3 color = (bounceTint * (0.20 + 0.80 * ndl) + vec3(spec)) * filmGrain;
    return vec4(tonemapACES(color), 1.0);
}
```

### 11. 2-Stage Sparse Octree Diffusion & Rectified Flow / SLAT (XCube + TRELLIS + Direct3D-S2) (`11_sparse_octree_slat_diffusion`)
- **Architect:** Dr. Mei-Ling Zhou — Sparse Diffusion & Neural BVH Scientist
- **Key Advantage Over Quadtrees:** 2-stage Rectified Flow recovers sparse O(N^2) 3D overhanging surface occupancy (11.9x token reduction, IoU=0.808), synthesizes 8-ch SLAT via 74.9x faster Direct3D-S2 SSA + 4-step Heun ODE (24.55 dB SLAT PSNR), and simultaneously decodes 3DGS, Dual-Contour manifold mesh, and Volumetric Radiance (22.10 dB cross-format consistency) with 0 T-junction cracks.
- **Measured Telemetry:** `{"dense_voxels": 32768, "active_sparse_leaves": 2764, "active_ssa_blocks": 159, "sparse_token_reduction_ratio": 11.86, "occupancy_iou": 0.808, "stage1_flow_steps": 6, "ssa_attention_speedup": 74.85, "ssa_vs_dense_attention_speedup": 10520.7, "flow_ode_steps": 4, "slat_channels": 8, "slat_latent_psnr_db": 24.55, "slat_normal_cosine_sim": 0.9936, "decoded_3dgs_splats": 2764, "decoded_mesh_vertices": 2764, "decoded_mesh_triangles": 4748, "decoded_radiance_probes": 2764, "render_psnr_3dgs_db": 19.65, "render_psnr_mesh_db": 19.56, "render_psnr_radiance_db": 19.79, "cross_format_consistency_psnr_db": 22.1, "psnr_db": 22.11, "t_junction_cracks": 0, "supports_3d_overhangs": true, "overhang_multi_layer_columns": 31, "max_vertical_overhang_layers": 3, "runtime_ms": 13216.8, "weighted_critic": {"profile": "creative_explorer_flexible", "grade": "PLATINUM_CRAFT", "overall_score": 100.0, "passed": true}}`
```glsl
#version 300 es
precision highp float;
precision highp int;

// Architecture 11: 2-Stage Sparse Octree SLAT Rectified Flow + Direct3D-S2 SSA + TRELLIS Triple Decoder
// Packs 8-channel SLAT active leaves across 2 RGBA32F texels per leaf:
//   SLAT0 = (sdf_residual, nx, ny, nz)
//   SLAT1 = (roughness, spec_anisotropy, albedo_luma, micro_freq)
uniform sampler2D uSlatTex0;        // (activeLeaves x 1) RGBA32F
uniform sampler2D uSlatTex1;        // (activeLeaves x 1) RGBA32F
uniform sampler2D uBlockSummary0;   // Direct3D-S2 compressed 4^3 block tokens (K_bar/V_bar)
uniform sampler2D uBlockSummary1;
uniform usampler2D uOctreeBlockLUT; // 3D Morton-indexed active block -> [leafStart, leafCount]
uniform float uLeafSize;            // 2.0 / 32.0

// Direct3D-S2 Spatial Sparse Attention (SSA) gather inside active 4^3 block
void ssaLocalGather(int startIdx, int count, vec4 q0, vec4 q1, out vec4 out0, out vec4 out1) {
    float wSum = 0.0;
    vec4 acc0 = vec4(0.0);
    vec4 acc1 = vec4(0.0);
    for (int j = 0; j < 32; ++j) {
        if (j >= count) break;
        vec4 k0 = texelFetch(uSlatTex0, ivec2(startIdx + j, 0), 0);
        vec4 k1 = texelFetch(uSlatTex1, ivec2(startIdx + j, 0), 0);
        float score = (dot(q0, k0) + dot(q1, k1)) * 0.35355339; // 1 / sqrt(8)
        float w = exp(clamp(score, -8.0, 8.0));
        wSum += w;
        acc0 += w * k0;
        acc1 += w * k1;
    }
    float invW = 1.0 / max(wSum, 1e-6);
    out0 = acc0 * invW;
    out1 = acc1 * invW;
}

// 2nd-Order Heun Rectified Flow latent step: z_{t+dt} = z_t + 0.5*dt*(v1 + v2)
vec4 rectifiedFlowHeunStep(vec4 zt, vec4 z1Pred, vec4 z1Corr, float t, float dt) {
    float d0 = max(1.0 - t, dt);
    float d1 = max(1.0 - (t + dt), dt);
    vec4 k1 = (z1Pred - zt) / d0;
    vec4 zPred = zt + dt * k1;
    vec4 k2 = (z1Corr - zPred) / d1;
    return zt + 0.5 * dt * (k1 + k2);
}

// TRELLIS Unified SLAT -> (a) 3DGS Surfel + (b) SDF Manifold Distance + (c) VolSDF Radiance Probe
vec4 decodeSlatTriModal(vec3 worldPos, vec3 leafCenter, vec4 slat0, vec4 slat1, vec3 viewDir) {
    vec3 n = normalize(slat0.yzw);
    vec3 mu = leafCenter - (slat0.x * uLeafSize) * n;      // Surface-projected 3DGS / QEF anchor
    float signedDist = dot(worldPos - mu, n);              // Continuous SDF manifold query
    vec3 lightDir = normalize(vec3(0.52, 0.76, 0.39));
    float ndotl = max(dot(n, lightDir), 0.0);
    float rough = clamp(slat1.x, 0.08, 0.96);
    float aniso = clamp(slat1.y, 0.04, 0.96);
    float luma  = clamp(slat1.z, 0.05, 0.99);
    vec3 h = normalize(lightDir + viewDir);
    float ndoth = max(dot(n, h), 0.0);
    float a2 = max(0.0064, rough * rough * rough * rough);
    float spec = (a2 / (3.14159 * pow(ndoth * ndoth * (a2 - 1.0) + 1.0, 2.0))) * (0.28 / (1.0 + 0.45 * aniso));
    float radiance = luma * (0.78 * ndotl + 0.22) + min(0.8, spec * ndotl);
    float density = 1.0 / (1.0 + exp(clamp(signedDist / (0.16 * uLeafSize), -12.0, 12.0)));
    return vec4(vec3(radiance), density);
}
```

### 12. Neural BVH Ray-Query MLP (N-BVH SIGGRAPH 2024) + MoE Learned Split-Policy Tree (`12_neural_bvh_moe_tree`)
- **Architect:** Dr. Mei-Ling Zhou — Sparse Diffusion & Neural BVH Scientist
- **Key Advantage Over Quadtrees:** 8-bin 3D SAH-BVH compressed 26.0x into 8 trained N-BVH Ray-Query MLPs (hit MAE=0.1160, normal cos=0.886, PSNR=20.06 dB) paired with a learned 4-expert MoE DoF split-policy tree saving 60.1% FLOPs (32.0% DoF-pruned nodes) with full 3D overhangs and 0 T-junction cracks.
- **Measured Telemetry:** `{"source_triangles": 3870, "sah_bvh_nodes": 2517, "sah_bvh_max_depth": 14, "neural_bvh_subtrees": 8, "explicit_bvh_bytes": 192408, "neural_bvh_bytes": 7392, "bvh_memory_compression_ratio": 26.03, "ray_hit_mae": 0.116, "hit_classification_accuracy_pct": 88.09, "normal_cosine_sim": 0.8859, "roughness_mae": 0.0435, "psnr_db": 20.06, "moe_expert_distribution": {"Sky/Bokeh Ultra-Cheap Expert (8-ch)": 15.43, "Organic Filament/Foliage Expert (16-ch)": 11.3, "Hard-Surface Carved Basalt Expert (24-ch)": 59.81, "Hero Specular/Eye Glint Expert (32-ch)": 13.46}, "moe_flop_savings_pct": 60.11, "moe_routing_only_flop_savings_pct": 41.36, "dof_pruned_nodes_pct": 31.99, "moe_router_accuracy_pct": 88.94, "t_junction_cracks": 0, "supports_3d_overhangs": true, "overhang_multi_hit_columns": 22, "max_vertical_bvh_hits": 5, "runtime_ms": 2365.9, "weighted_critic": {"profile": "unreal_engine_hyperreal", "grade": "PLATINUM_CRAFT", "overall_score": 98.45949999999999, "passed": true}}`
```glsl
#version 300 es
precision highp float;
precision highp int;

// Architecture 12: Neural BVH Ray-Query MLP (N-BVH SIGGRAPH 2024) + 4-Expert MoE Split-Policy Router
uniform sampler3D uSubtreeGridAtlas; // Packed 4^3 x 2-ch local neural feature grids per N-BVH subtree
uniform sampler2D uSubtreeMLPWeights; // Compact FP16-quantized Ray-Query MLP weights
uniform float uFocusDist;            // Thin-lens focus plane (m)
uniform float uFocalLengthM;         // e.g. 0.050 (50mm)
uniform float uFStop;                // e.g. 1.8

// Slab Ray-AABB intersection returning local normalized entry/exit chord coords in [0, 1]^3
bool intersectLocalAABB(vec3 ro, vec3 invRd, vec3 bmin, vec3 bmax,
                        out float tEnter, out float tExit, out vec3 pIn01, out vec3 pOut01) {
    vec3 t0 = (bmin - ro) * invRd;
    vec3 t1 = (bmax - ro) * invRd;
    vec3 tNear = min(t0, t1);
    vec3 tFar  = max(t0, t1);
    tEnter = max(max(tNear.x, tNear.y), max(tNear.z, 0.0));
    tExit  = min(min(tFar.x,  tFar.y),  tFar.z);
    if (tExit < tEnter) return false;
    vec3 invExt = 1.0 / max(bmax - bmin, vec3(1e-5));
    pIn01  = clamp((ro + tEnter * (1.0 / invRd) - bmin) * invExt, 0.0, 1.0);
    pOut01 = clamp((ro + tExit  * (1.0 / invRd) - bmin) * invExt, 0.0, 1.0);
    return true;
}

// Physical Thin-Lens Optical Circle-of-Confusion for DoF Tree Pruning
float thinLensCoC(float zDist) {
    float aperture = uFocalLengthM / max(uFStop, 0.7);
    float z = max(0.25, zDist);
    float cocSensor = aperture * uFocalLengthM * abs(z - uFocusDist) / (z * max(0.05, uFocusDist - uFocalLengthM));
    return cocSensor * (uFocusDist / uFocalLengthM) * 0.72;
}

// 4-Expert MoE Softmax Router Dispatch:
//   0 = Sky/Bokeh (8-ch), 1 = Organic Filament (16-ch), 2 = Carved Basalt (24-ch), 3 = Hero Specular (32-ch)
int routeMoEExpert(float curvature, float saliency, float cocRatio, float specGlint, float filament) {
    if (cocRatio > 0.72) return 0;                          // DoF-pruned ultra-cheap 8-ch Bokeh expert
    if (specGlint > 0.36 || (saliency > 0.78 && curvature > 0.42)) return 3; // 32-ch Hero Specular
    if (filament > 0.32 && curvature < 0.58) return 1;      // 16-ch Organic Filament / Foliage
    return 2;                                               // 24-ch Hard-Surface Carved Basalt
}
```

### 13. Coarse-to-Fine QuadTree Attention (ICLR 2022) + Spectral Wavelet Token Pyramid (`13_quadtree_attention_pyramid`)
- **Architect:** Dr. Julian Reyes — QuadTree Attention & Hybrid Bus Architect
- **Key Advantage Over Quadtrees:** 4-level Top-K Coarse-to-Fine QuadTree Attention slashes dense O(N^2) attention FLOPs by 218.4x while pruning 56.0% of flat bokeh tokens to smooth C^1 bilinear context and routing 77.7% of curved hair/fern filaments & diagonal cracks to Spectral Wavelet Detail Injection (Hero PSNR=35.87 dB, Full PSNR=33.89 dB, seam_error=0.0000, 0 T-junction cracks vs 264 on rigid block quadtrees).
- **Measured Telemetry:** `{"pyramid_levels": 4, "pyramid_scales": ["8x8", "16x16", "32x32", "64x64"], "embed_dim": 8, "top_k_routing_schedule": [8, 8, 6], "dense_fullres_attn_pairs": 16777216, "quadtree_sparse_attn_pairs": 76832, "attention_flop_reduction_ratio": 218.36, "full_layer_flop_reduction_ratio": 162.84, "active_leaf_tokens": 1804, "pruned_leaf_tokens": 2292, "pruned_bokeh_tokens_pct": 55.96, "hero_routing_recall_pct": 77.73, "coarse_8x8_base_psnr_db": 16.66, "psnr_db": 33.89, "hero_filament_psnr_db": 35.87, "heightfield_psnr_db": 28.78, "seam_error": 0.0, "rigid_block_quadtree_seam_error": 0.014225, "rigid_block_t_junction_cracks": 264, "t_junction_cracks": 0, "supports_3d_overhangs": false, "level_telemetry": [{"level": 0, "resolution": "8x8", "total_tokens": 64, "active_queries": 64, "keys_per_query": 64, "attention_pairs": 4096, "expanded_to_next": 56, "pruned_tokens": 0}, {"level": 1, "resolution": "16x16", "total_tokens": 256, "active_queries": 224, "keys_per_query": 32, "attention_pairs": 7168, "expanded_to_next": 174, "pruned_tokens": 32}, {"level": 2, "resolution": "32x32", "total_tokens": 1024, "active_queries": 696, "keys_per_query": 32, "attention_pairs": 22272, "expanded_to_next": 451, "pruned_tokens": 328}, {"level": 3, "resolution": "64x64", "total_tokens": 4096, "active_queries": 1804, "keys_per_query": 24, "attention_pairs": 43296, "expanded_to_next": 0, "pruned_tokens": 2292}], "runtime_ms": 2302.7, "weighted_critic": {"profile": "real_video_cinema", "grade": "PLATINUM_CRAFT", "overall_score": 97.058, "passed": true}}`
```glsl
#version 300 es
precision highp float;
precision highp int;

// Architecture 13: Coarse-to-Fine QuadTree Attention (ICLR 2022) + Spectral Wavelet Token Pyramid
// Routes ONLY Top-K coarse parent keys -> 4*K fine children while pruning flat bokeh tokens
// to smooth bilinear context with C^1 feathered spectral wavelet detail injection (0.0 seam error).

uniform sampler2D  uCoarseCanvas;   // Upsampled smooth C^1 Burt-Adelson coarse context (RGBA = rgb+height)
uniform sampler2D  uWaveletDetail;  // High-frequency Laplacian-Wavelet spectral detail band D_l
uniform sampler2D  uFeatheredGate;  // C^1 binomial-feathered active token gate in [0, 1]
uniform sampler2D  uTokenQ;         // Per-token query projection (RG32F/RGBA32F packed)
uniform sampler2D  uTokenK;         // Per-token key projection
uniform usampler2D uTopKParentIdx;  // Pre-routed Top-K parent key indices per coarse query (RGBA16UI)
uniform int        uLevelSize;      // Current pyramid resolution (16, 32, or 64)
uniform float      uInvSqrtD;       // 1.0 / sqrt(d)

in vec2 vUv;
out vec4 fragColor;

vec4 fetchChildKey(int parentIdx, int childSlot, int parentSize) {
    int px = parentIdx % parentSize;
    int py = parentIdx / parentSize;
    int cx = px * 2 + (childSlot & 1);
    int cy = py * 2 + ((childSlot >> 1) & 1);
    return texelFetch(uTokenK, ivec2(cx, cy), 0);
}

vec4 fetchChildVal(int parentIdx, int childSlot, int parentSize) {
    int px = parentIdx % parentSize;
    int py = parentIdx / parentSize;
    int cx = px * 2 + (childSlot & 1);
    int cy = py * 2 + ((childSlot >> 1) & 1);
    return texelFetch(uWaveletDetail, ivec2(cx, cy), 0);
}

void main() {
    // 1. Always sample smooth bilinear coarse context (pruned bokeh tokens exit early!)
    vec4 coarseBase = texture(uCoarseCanvas, vUv);
    float gate = texture(uFeatheredGate, vUv).r;
    if (gate < 0.002) {
        fragColor = vec4(clamp(coarseBase.rgb, 0.0, 1.0), 1.0);
        return;
    }

    ivec2 tokCoord = clamp(ivec2(vUv * float(uLevelSize)), ivec2(0), ivec2(uLevelSize - 1));
    vec4 localDetail = texelFetch(uWaveletDetail, tokCoord, 0);

    // 2. Active tokens run Sparse Top-K QuadTree Attention over 4*K expanded child keys
    vec4 q = texelFetch(uTokenQ, tokCoord, 0);
    int parentSize = uLevelSize >> 1;
    uvec4 topParents = texelFetch(uTopKParentIdx, tokCoord >> 1, 0);

    vec4 attnVal = vec4(0.0);
    float wSum = 0.0;
    float maxScore = -1e9;
    float scores[16];
    vec4  vals[16];

    for (int k = 0; k < 4; ++k) {
        int pIdx = int(topParents[k]);
        for (int c = 0; c < 4; ++c) {
            int slot = k * 4 + c;
            float s = dot(q, fetchChildKey(pIdx, c, parentSize)) * uInvSqrtD;
            scores[slot] = s;
            vals[slot] = fetchChildVal(pIdx, c, parentSize);
            maxScore = max(maxScore, s);
        }
    }
    for (int i = 0; i < 16; ++i) {
        float w = exp(scores[i] - maxScore);
        attnVal += w * vals[i];
        wSum += w;
    }
    attnVal /= max(wSum, 1e-6);

    // 3. C^1 feathered spectral wavelet injection fuses local crisp detail + non-local strand coherence
    vec4 fusedDetail = mix(localDetail, attnVal, 0.05);
    vec4 finalSig = clamp(coarseBase + gate * fusedDetail, 0.0, 1.0);
    fragColor = vec4(finalSig.rgb, 1.0);
}
```

### 14. Hybrid Deterministic-Lock Tree + Hot-Swappable Neural Residual Injection Bus (`14_hybrid_tree_residual_bus`)
- **Architect:** Dr. Julian Reyes — QuadTree Attention & Hybrid Bus Architect
- **Key Advantage Over Quadtrees:** Deterministic structural lock over 2.5D basalt + true 3D overhanging arch SDF (32 multi-crossing columns) hosts 3 hot-swappable neural residual injectors with exact 0.0 bit-identical zero-init warm-start, strict <= 0.015 drift lock & 0 hallucinated floaters even under adversarial diffusion noise (vs 1557 unclamped floaters), 0.000004 12-frame orbit parallax error, and +27.29 dB PSNR / +39.5% detail richness gain with 0 T-junction cracks.
- **Measured Telemetry:** `{"epsilon_lock": 0.015, "warm_start_identity_delta": 0.0, "max_geometry_drift": 0.015, "max_2d_geometry_drift": 0.015, "max_3d_sdf_drift": 0.015, "hallucinated_floaters": 0, "unclamped_diffusion_floaters": 1557, "unclamped_diffusion_max_drift": 1.2796, "temporal_parallax_error": 4e-06, "max_temporal_parallax_error": 7.8e-05, "unanchored_neural_parallax_error": 0.012496, "orbit_frames_tested": 12, "orbit_landmarks_tracked": 17, "orbit_parallax_observations": 61, "overhang_multi_layer_columns": 32, "max_vertical_overhang_crossings": 5, "narrow_band_3d_voxels": 628, "base_psnr_db": 17.89, "psnr_after_injector_a_db": 17.98, "psnr_after_injectors_ab_db": 18.18, "psnr_db": 45.18, "psnr_gain_db": 27.29, "base_geom_psnr_db": 39.64, "hybrid_geom_psnr_db": 47.36, "geom_psnr_gain_db": 7.73, "detail_richness_gain_pct": 39.48, "sparse_injector_b_active_pct": 16.6, "hot_swap_verified": true, "hot_swap_roundtrip_delta": 0.0, "hot_swap_injectors": [{"id": "injector_a", "name": "Style-Transformer Micro-Surface Residual", "tap": "L1->L2->L3 (Micro-Relief)", "geom_psnr_db": 47.12}, {"id": "injector_b", "name": "Sparse Diffusion High-Frequency Cracks/Wetness Residual", "tap": "L2->L3 (Sparse Cracks & Wetness)", "geom_psnr_db": 47.36}, {"id": "injector_c", "name": "Neural Radiance Bounce GI Residual", "tap": "L3->Shade (Multi-Bounce Wet GI)", "final_psnr_db": 45.18}], "t_junction_cracks": 0, "supports_3d_overhangs": true, "runtime_ms": 2086.1, "weighted_critic": {"profile": "unreal_engine_hyperreal", "grade": "PLATINUM_CRAFT", "overall_score": 98.9995, "passed": true}}`
```glsl
#version 300 es
precision highp float;

// Architecture 14: Hybrid Deterministic-Lock Tree + Hot-Swappable Neural Residual Bus (WebGL2 / GLSL 300 es)
// Guarantees:
//   1. Exact bit-for-bit identity warm-start when uAlphaA == uAlphaB == uAlphaC == 0.0.
//   2. Hard geometric drift bound ||Delta p|| <= uEpsilonLock (0.015) with SDF narrow-band sign lock
//      (0 hallucinated floaters even under adversarial diffusion noise!).
//   3. World-space anchored residuals -> < 0.001 temporal parallax error across orbiting cameras.

uniform float uEpsilonLock; // Strict geometric lock bound = 0.015
uniform float uAlphaA;      // Injector A gate: Style-Transformer Micro-Surface Residual (zero-init)
uniform float uAlphaB;      // Injector B gate: Sparse Diffusion Cracks/Wetness Residual (zero-init)
uniform float uAlphaC;      // Injector C gate: Neural Radiance Bounce GI Residual (zero-init)

// Hard narrow-band SDF residual lock: provably prevents empty-air floating geometry
float clampSDFResidualLock(float dLock, float rawDelta, float epsLock) {
    if (rawDelta == 0.0) return 0.0;
    float band = 2.0 * epsLock;
    float absD = abs(dLock);
    if (absD >= band) return 0.0; // Strictly 0 outside narrow band -> 0 hallucinated floaters!
    float wBand = 1.0 - (absD / band);
    float cap = (absD <= epsLock) ? epsLock : min(epsLock, 0.45 * absD);
    return clamp(rawDelta * wBand, -cap, cap);
}

// Clamped 3D vector displacement lock (radial L2 ball of radius uEpsilonLock)
vec3 clampGeomDisplacementLock(vec3 rawDeltaP, float epsLock) {
    float len = length(rawDeltaP);
    return (len > epsLock) ? (rawDeltaP * (epsLock / max(len, 1e-8))) : rawDeltaP;
}

// Unified Hybrid Bus Evaluation: plugs Injectors A, B, C between deterministic tree levels
void evaluateHybridResidualBus(
    vec3  worldPosLock,
    vec3  normalLock,
    float dLockSDF,
    float cavityAO,
    vec3  baseDirectRGB,
    vec3  rawMicroReliefA,
    vec3  rawDiffusionCrackB,
    float rawWetnessB,
    out float lockedSDF,
    out vec3  lockedPos,
    out vec3  finalShadedRGB
) {
    // Geometry Bus (Injectors A + B): exact identity when alphaA == alphaB == 0
    vec3 rawDeltaP = uAlphaA * rawMicroReliefA + uAlphaB * rawDiffusionCrackB;
    vec3 safeDeltaP = clampGeomDisplacementLock(rawDeltaP, uEpsilonLock);
    lockedPos = worldPosLock + safeDeltaP;

    float rawDeltaD = dot(rawDeltaP, normalLock);
    lockedSDF = dLockSDF + clampSDFResidualLock(dLockSDF, rawDeltaD, uEpsilonLock);

    // Radiance Bus (Injector C): multi-bounce wet specular + sky fill (0 geometry drift)
    float wetness = clamp(uAlphaB * rawWetnessB, 0.0, 1.0);
    vec3 sunDir = normalize(vec3(0.58, 0.68, 0.45));
    vec3 viewDir = normalize(vec3(0.0, 0.82, 0.57));
    float ndotl = max(0.0, dot(normalLock, sunDir));
    float ndoth = max(0.0, dot(normalLock, normalize(sunDir + viewDir)));

    float skyFill = tanh(1.15 * clamp(0.5 + 0.5 * normalLock.y, 0.0, 1.0) * cavityAO);
    float rockBounce = tanh(1.45 * (1.0 - cavityAO) * (0.45 + 0.55 * ndotl));
    float wetSpec = (0.28 + 0.72 * wetness) * pow(ndoth, 14.0 + 42.0 * wetness) * (0.35 + 0.65 * cavityAO);

    vec3 giResidual = uAlphaC * (
        vec3(0.06, 0.09, 0.15) * skyFill +
        vec3(0.16, 0.11, 0.06) * rockBounce +
        vec3(0.44, 0.40, 0.36) * wetSpec
    );
    finalShadedRGB = clamp(baseDirectRGB + giResidual, 0.0, 1.0);
}
```
