#!/usr/bin/env python3
"""
Architecture 02 — Nanite-Style Hierarchical Cluster DAG
(Virtualized Micro-Polygon Meshlets on a True 3D Overhanging Canyon Arch).

Author: Dr. Evelyn Kestrel — GPU Geometry Architect
Dependencies: 100% Python 3 standard library (zero third-party packages).

Implements:
  1. Strictly 2-manifold 3D Freudenthal 6-Simplex Marching Tetrahedra isosurface
     extraction from `overhanging_arch_sdf` with bisection zero-set refinement,
     capturing ground, arch topside, true 3D downward-facing arch underside
     overhangs, and recessed cave ceiling with zero saddle ambiguities.
  2. Spatially coherent meshlet cluster partitioning (~32-64 triangles/cluster)
     using connected perimeter-minimizing region growing.
  3. True bottom-up Nanite Cluster DAG (Karis, Stubbe, Wihlidal — SIGGRAPH 2021):
       - Cross-boundary cluster grouping (4 children -> 2 parents) so locked
         seams become unlocked interior edges at the next DAG level.
       - Garland-Heckbert Quadric Error Metrics (QEM) edge-collapse simplifier
         with outer-boundary vertex locking & manifold link-condition guards.
       - Exact monotonic parent bounding spheres & strictly monotonic errors.
  4. Lock-free parallel view-dependent DAG Cut Solver (`parent_err > tau &&
     own_err <= tau`) audited for:
       - `cut_coverage_errors == 0` (every root-to-leaf DAG path hits exact 1
         active cluster across near, mid, and far views).
       - `t_junction_cracks == 0` (full 3D half-edge watertightness audit on
         stitched heterogeneous multi-LOD cut meshes).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import json
import math
import time
from typing import Any, Dict, List, Set, Tuple

from adaptive_hyperrealism.scene_ground_truth import overhanging_arch_sdf

Vec3 = Tuple[float, float, float]
Tri = Tuple[int, int, int]
Sphere = Tuple[Vec3, float]


# ---------------------------------------------------------------------------
# 1. 3D Vector & Bounding Sphere Primitives
# ---------------------------------------------------------------------------


def _v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_dist(a: Vec3, b: Vec3) -> float:
    dx, dy, dz = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _v_dist2(a: Vec3, b: Vec3) -> float:
    dx, dy, dz = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    return dx * dx + dy * dy + dz * dz


def _tri_normal_unnorm(p0: Vec3, p1: Vec3, p2: Vec3) -> Vec3:
    return _v_cross(_v_sub(p1, p0), _v_sub(p2, p0))


def _tri_unit_normal(p0: Vec3, p1: Vec3, p2: Vec3) -> Vec3:
    nx, ny, nz = _tri_normal_unnorm(p0, p1, p2)
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if length < 1e-12:
        return (0.0, 0.0, 0.0)
    inv = 1.0 / length
    return (nx * inv, ny * inv, nz * inv)


def compute_points_bounding_sphere(points: List[Vec3]) -> Sphere:
    """Tight Ritter-style bounding sphere guaranteed to enclose all `points`."""
    if not points:
        return ((0.0, 0.0, 0.0), 1e-4)
    # Start from centroid + max radius, refine with extremal pair
    p0 = points[0]
    p1 = max(points, key=lambda p: _v_dist2(p, p0))
    p2 = max(points, key=lambda p: _v_dist2(p, p1))
    cx = 0.5 * (p1[0] + p2[0])
    cy = 0.5 * (p1[1] + p2[1])
    cz = 0.5 * (p1[2] + p2[2])
    r = 0.5 * _v_dist(p1, p2)
    for px, py, pz in points:
        dx, dy, dz = px - cx, py - cy, pz - cz
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        if d > r:
            new_r = 0.5 * (r + d)
            shift = (new_r - r) / d
            cx += dx * shift
            cy += dy * shift
            cz += dz * shift
            r = new_r
    return ((cx, cy, cz), r + 1e-6)


def merge_spheres(spheres: List[Sphere]) -> Sphere:
    """
    Compute a tight bounding sphere strictly enclosing every input sphere
    (critical for exact monotonic screen-space error in the Nanite DAG).
    """
    if not spheres:
        return ((0.0, 0.0, 0.0), 1e-4)
    # Candidate 1: incremental pairwise exact sphere union
    (cx, cy, cz), r = spheres[0]
    for (sx, sy, sz), sr in spheres[1:]:
        dx, dy, dz = sx - cx, sy - cy, sz - cz
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        if d + sr <= r:
            continue
        if d + r <= sr:
            cx, cy, cz, r = sx, sy, sz, sr
        else:
            new_r = 0.5 * (d + r + sr)
            if d > 1e-12:
                shift = (new_r - r) / d
                cx += dx * shift
                cy += dy * shift
                cz += dz * shift
            r = new_r
    for (sx, sy, sz), sr in spheres:
        need = _v_dist((cx, cy, cz), (sx, sy, sz)) + sr
        if need > r:
            r = need

    # Candidate 2: mean-center enclosing sphere (often tighter for >= 3 spheres)
    inv_n = 1.0 / len(spheres)
    mx = sum(s[0][0] for s in spheres) * inv_n
    my = sum(s[0][1] for s in spheres) * inv_n
    mz = sum(s[0][2] for s in spheres) * inv_n
    mr = max(_v_dist((mx, my, mz), s[0]) + s[1] for s in spheres)

    if mr < r:
        return ((mx, my, mz), mr + 1e-6)
    return ((cx, cy, cz), r + 1e-6)


# ---------------------------------------------------------------------------
# 2. Strictly 2-Manifold 3D Marching Tetrahedra Extractor (True 3D Overhangs!)
# ---------------------------------------------------------------------------

# Conforming Freudenthal 6-tetrahedron decomposition of the unit cube [0,1]^3.
# Opposite cube faces share identical diagonal splits, guaranteeing exact
# face-to-face topological matching and zero saddle ambiguities in R^3.
_FREUDENTHAL_TETS: Tuple[Tuple[Tuple[int, int, int], ...], ...] = (
    ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)),
    ((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)),
    ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)),
)


def extract_marching_tetrahedra_mesh(
    grid_res: int = 18,
    bound: float = 0.94,
    bisect_steps: int = 3,
) -> Tuple[List[Vec3], List[Tri], Set[Tuple[int, int]]]:
    """
    Extract a provably 100% strictly 2-manifold, watertight 3D triangle mesh
    from `overhanging_arch_sdf` on `[-bound, bound]^3` via Freudenthal 6-simplex
    Marching Tetrahedra with exact zero-set bisection along simplex edges.
    Returns `(vertices, triangles, global_boundary_half_edges)`.
    """
    n = grid_res
    dim = n + 1
    step = (2.0 * bound) / n
    coords = [-bound + i * step for i in range(dim)]

    # 1. Sample 3D SDF lattice (avoid exact 0.0 degeneracy by tiny deterministic epsilon)
    sdf = [
        [
            [
                (val if val != 0.0 else 1e-9)
                for val in (
                    overhanging_arch_sdf(coords[ix], coords[iy], coords[iz])
                    for iz in range(dim)
                )
            ]
            for iy in range(dim)
        ]
        for ix in range(dim)
    ]

    vertices: List[Vec3] = []
    edge_to_vid: Dict[Tuple[int, int], int] = {}
    triangles: List[Tri] = []

    def grid_idx(ix: int, iy: int, iz: int) -> int:
        return (ix * dim + iy) * dim + iz

    def get_edge_vertex(
        a_ijk: Tuple[int, int, int],
        b_ijk: Tuple[int, int, int],
        va: float,
        vb: float,
    ) -> int:
        ga = grid_idx(*a_ijk)
        gb = grid_idx(*b_ijk)
        if ga < gb:
            key = (ga, gb)
            pa = (coords[a_ijk[0]], coords[a_ijk[1]], coords[a_ijk[2]])
            pb = (coords[b_ijk[0]], coords[b_ijk[1]], coords[b_ijk[2]])
            fa, fb = va, vb
        else:
            key = (gb, ga)
            pa = (coords[b_ijk[0]], coords[b_ijk[1]], coords[b_ijk[2]])
            pb = (coords[a_ijk[0]], coords[a_ijk[1]], coords[a_ijk[2]])
            fa, fb = vb, va

        vid = edge_to_vid.get(key)
        if vid is not None:
            return vid

        # Initial secant zero-crossing along simplex edge, refined by bisection
        lo_p, hi_p = pa, pb
        lo_f, hi_f = fa, fb
        for _ in range(bisect_steps):
            denom = lo_f - hi_f
            t = lo_f / denom if abs(denom) > 1e-12 else 0.5
            t = max(0.05, min(0.95, t))
            mp = (
                lo_p[0] + t * (hi_p[0] - lo_p[0]),
                lo_p[1] + t * (hi_p[1] - lo_p[1]),
                lo_p[2] + t * (hi_p[2] - lo_p[2]),
            )
            mf = overhanging_arch_sdf(mp[0], mp[1], mp[2])
            if (mf < 0.0) == (lo_f < 0.0):
                lo_p, lo_f = mp, mf
            else:
                hi_p, hi_f = mp, mf

        denom = lo_f - hi_f
        t = lo_f / denom if abs(denom) > 1e-12 else 0.5
        t = max(0.02, min(0.98, t))
        pos = (
            lo_p[0] + t * (hi_p[0] - lo_p[0]),
            lo_p[1] + t * (hi_p[1] - lo_p[1]),
            lo_p[2] + t * (hi_p[2] - lo_p[2]),
        )
        vid = len(vertices)
        vertices.append(pos)
        edge_to_vid[key] = vid
        return vid

    def emit_oriented_tri(v0: int, v1: int, v2: int, outward_hint: Vec3) -> None:
        nrm = _tri_normal_unnorm(vertices[v0], vertices[v1], vertices[v2])
        if _v_dot(nrm, outward_hint) >= 0.0:
            triangles.append((v0, v1, v2))
        else:
            triangles.append((v0, v2, v1))

    # 2. Extract triangles per cube's 6 Freudenthal tetrahedra
    for ix in range(n):
        for iy in range(n):
            for iz in range(n):
                # Quick cube-level rejection if all 8 corners have same sign
                s000 = sdf[ix][iy][iz]
                neg0 = s000 < 0.0
                if (
                    ((sdf[ix + 1][iy][iz] < 0.0) == neg0)
                    and ((sdf[ix][iy + 1][iz] < 0.0) == neg0)
                    and ((sdf[ix + 1][iy + 1][iz] < 0.0) == neg0)
                    and ((sdf[ix][iy][iz + 1] < 0.0) == neg0)
                    and ((sdf[ix + 1][iy][iz + 1] < 0.0) == neg0)
                    and ((sdf[ix][iy + 1][iz + 1] < 0.0) == neg0)
                    and ((sdf[ix + 1][iy + 1][iz + 1] < 0.0) == neg0)
                ):
                    continue

                for tet in _FREUDENTHAL_TETS:
                    neg_pts: List[Tuple[Tuple[int, int, int], float]] = []
                    pos_pts: List[Tuple[Tuple[int, int, int], float]] = []
                    for dx, dy, dz in tet:
                        ci = (ix + dx, iy + dy, iz + dz)
                        fv = sdf[ci[0]][ci[1]][ci[2]]
                        if fv < 0.0:
                            neg_pts.append((ci, fv))
                        else:
                            pos_pts.append((ci, fv))

                    n_neg = len(neg_pts)
                    if n_neg == 0 or n_neg == 4:
                        continue

                    if n_neg == 1:
                        # 1 inside, 3 outside -> 1 triangle facing outward (neg -> pos)
                        n0, fn0 = neg_pts[0]
                        (p0, fp0), (p1, fp1), (p2, fp2) = pos_pts
                        v0 = get_edge_vertex(n0, p0, fn0, fp0)
                        v1 = get_edge_vertex(n0, p1, fn0, fp1)
                        v2 = get_edge_vertex(n0, p2, fn0, fp2)
                        out_hint = (
                            (coords[p0[0]] + coords[p1[0]] + coords[p2[0]]) / 3.0 - coords[n0[0]],
                            (coords[p0[1]] + coords[p1[1]] + coords[p2[1]]) / 3.0 - coords[n0[1]],
                            (coords[p0[2]] + coords[p1[2]] + coords[p2[2]]) / 3.0 - coords[n0[2]],
                        )
                        emit_oriented_tri(v0, v1, v2, out_hint)
                    elif n_neg == 3:
                        # 3 inside, 1 outside -> 1 triangle facing outward (neg -> pos)
                        p0, fp0 = pos_pts[0]
                        (n0, fn0), (n1, fn1), (n2, fn2) = neg_pts
                        v0 = get_edge_vertex(n0, p0, fn0, fp0)
                        v1 = get_edge_vertex(n1, p0, fn1, fp0)
                        v2 = get_edge_vertex(n2, p0, fn2, fp0)
                        out_hint = (
                            coords[p0[0]] - (coords[n0[0]] + coords[n1[0]] + coords[n2[0]]) / 3.0,
                            coords[p0[1]] - (coords[n0[1]] + coords[n1[1]] + coords[n2[1]]) / 3.0,
                            coords[p0[2]] - (coords[n0[2]] + coords[n1[2]] + coords[n2[2]]) / 3.0,
                        )
                        emit_oriented_tri(v0, v1, v2, out_hint)
                    else:
                        # 2 inside, 2 outside -> cyclic quad (q0, q1, q2, q3) split cleanly
                        (n0, fn0), (n1, fn1) = neg_pts
                        (p0, fp0), (p1, fp1) = pos_pts
                        q0 = get_edge_vertex(n0, p0, fn0, fp0)
                        q1 = get_edge_vertex(n0, p1, fn0, fp1)
                        q2 = get_edge_vertex(n1, p1, fn1, fp1)
                        q3 = get_edge_vertex(n1, p0, fn1, fp0)
                        out_hint = (
                            0.5 * (coords[p0[0]] + coords[p1[0]] - coords[n0[0]] - coords[n1[0]]),
                            0.5 * (coords[p0[1]] + coords[p1[1]] - coords[n0[1]] - coords[n1[1]]),
                            0.5 * (coords[p0[2]] + coords[p1[2]] - coords[n0[2]] - coords[n1[2]]),
                        )
                        if _v_dist2(vertices[q0], vertices[q2]) <= _v_dist2(vertices[q1], vertices[q3]):
                            emit_oriented_tri(q0, q1, q2, out_hint)
                            emit_oriented_tri(q0, q2, q3, out_hint)
                        else:
                            emit_oriented_tri(q0, q1, q3, out_hint)
                            emit_oriented_tri(q1, q2, q3, out_hint)

    # Record global domain-box boundary half-edges for exact watertightness auditing
    he_counts: Dict[Tuple[int, int], int] = {}
    for a, b, c in triangles:
        for u, v in ((a, b), (b, c), (c, a)):
            he_counts[(u, v)] = he_counts.get((u, v), 0) + 1
    global_boundary_half_edges = {
        (u, v) for (u, v) in he_counts if (v, u) not in he_counts
    }
    return vertices, triangles, global_boundary_half_edges


def analyze_3d_overhangs(vertices: List[Vec3], triangles: List[Tri]) -> Dict[str, int]:
    """
    Measure true 3D overhang geometry that 2.5D heightfields/quadtrees cannot represent:
      1. Downward-facing surface triangles (`n_y < -0.15`): arch underside & cave ceiling.
      2. Multi-layer (x, z) vertical columns containing >= 2 vertically separated
         surface sheets (ground below + arch underside + arch topside above).
    """
    downward_overhang_tris = 0
    column_heights: Dict[Tuple[int, int], List[float]] = {}

    for a, b, c in triangles:
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        _, ny, _ = _tri_unit_normal(pa, pb, pc)
        if ny < -0.15:
            downward_overhang_tris += 1
        cx = (pa[0] + pb[0] + pc[0]) / 3.0
        cy = (pa[1] + pb[1] + pc[1]) / 3.0
        cz = (pa[2] + pb[2] + pc[2]) / 3.0
        col = (int((cx + 1.0) * 14.0), int((cz + 1.0) * 14.0))
        column_heights.setdefault(col, []).append(cy)

    multi_layer_columns = 0
    for ys in column_heights.values():
        ys.sort()
        # Count vertically separated sheets (> 0.16 units apart in Y)
        sheets = 1
        last_y = ys[0]
        for y in ys[1:]:
            if y - last_y > 0.16:
                sheets += 1
                last_y = y
        if sheets >= 2:
            multi_layer_columns += 1

    return {
        "overhang_tris_captured": downward_overhang_tris,
        "overhang_multi_layer_columns": multi_layer_columns,
    }


# ---------------------------------------------------------------------------
# 3. Spatially Coherent Meshlet Partitioning (32-64 Tris / Cluster)
# ---------------------------------------------------------------------------


def _morton3(x: float, y: float, z: float) -> int:
    """10-bit per axis 3D Morton Z-order key for spatial locality."""
    ix = max(0, min(1023, int((x + 1.0) * 511.5)))
    iy = max(0, min(1023, int((y + 1.0) * 511.5)))
    iz = max(0, min(1023, int((z + 1.0) * 511.5)))

    def split3(v: int) -> int:
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        v = (v | (v << 2)) & 0x09249249
        return v

    return split3(ix) | (split3(iy) << 1) | (split3(iz) << 2)


def partition_triangles_into_meshlets(
    triangles: List[Tri],
    vertices: List[Vec3],
    target_tris: int = 48,
    max_tris: int = 64,
    exact_parts: int = 0,
) -> List[List[Tri]]:
    """
    Partition `triangles` into spatially coherent, connected meshlet clusters
    using perimeter-minimizing greedy region growing (meshoptimizer style).
    If `exact_parts > 0`, produces at most `exact_parts` balanced clusters.
    """
    n_tris = len(triangles)
    if n_tris == 0:
        return []
    if exact_parts == 1 or (exact_parts == 0 and n_tris <= max_tris):
        return [list(triangles)]

    if exact_parts > 1:
        target = max(1, (n_tris + exact_parts - 1) // exact_parts)
        cap = max(target, max_tris)
    else:
        target = target_tris
        cap = max_tris

    # Build triangle adjacency via undirected edges
    edge_to_tris: Dict[Tuple[int, int], List[int]] = {}
    centroids: List[Vec3] = []
    morton_keys: List[int] = []
    for ti, (a, b, c) in enumerate(triangles):
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        cx = (pa[0] + pb[0] + pc[0]) / 3.0
        cy = (pa[1] + pb[1] + pc[1]) / 3.0
        cz = (pa[2] + pb[2] + pc[2]) / 3.0
        centroids.append((cx, cy, cz))
        morton_keys.append(_morton3(cx, cy, cz))
        for u, v in ((a, b), (b, c), (c, a)):
            e = (u, v) if u < v else (v, u)
            edge_to_tris.setdefault(e, []).append(ti)

    adj: List[List[int]] = [[] for _ in range(n_tris)]
    for incident in edge_to_tris.values():
        if len(incident) == 2:
            t0, t1 = incident
            adj[t0].append(t1)
            adj[t1].append(t0)

    order = sorted(range(n_tris), key=lambda i: morton_keys[i])
    assigned = [-1] * n_tris
    raw_clusters: List[List[int]] = []

    seed_cursor = 0
    remaining = n_tris
    while remaining > 0:
        # Advance to next unassigned seed in Morton order
        while seed_cursor < n_tris and assigned[order[seed_cursor]] != -1:
            seed_cursor += 1
        seed = order[seed_cursor]
        cid = len(raw_clusters)
        cluster = [seed]
        assigned[seed] = cid
        remaining -= 1

        sum_x, sum_y, sum_z = centroids[seed]
        # Frontier maps candidate tri -> number of shared edges with current cluster
        frontier: Dict[int, int] = {}
        for nb in adj[seed]:
            if assigned[nb] == -1:
                frontier[nb] = frontier.get(nb, 0) + 1

        # Decide how many triangles to grow in this cluster
        limit = target
        if exact_parts > 1 and cid == exact_parts - 1:
            limit = n_tris  # Last partition absorbs remaining triangles

        while len(cluster) < limit and remaining > 0:
            if not frontier:
                # Jump to nearest unassigned triangle spatially (for disconnected sub-patches)
                inv_len = 1.0 / len(cluster)
                mx, my, mz = sum_x * inv_len, sum_y * inv_len, sum_z * inv_len
                best_t = -1
                best_d2 = math.inf
                for cand in order[seed_cursor:]:
                    if assigned[cand] == -1:
                        d2 = _v_dist2(centroids[cand], (mx, my, mz))
                        if d2 < best_d2:
                            best_d2 = d2
                            best_t = cand
                if best_t == -1:
                    break
                chosen = best_t
            else:
                inv_len = 1.0 / len(cluster)
                mx, my, mz = sum_x * inv_len, sum_y * inv_len, sum_z * inv_len
                # Maximize shared edges with cluster, minimize squared distance to centroid
                chosen = max(
                    frontier.items(),
                    key=lambda kv: (kv[1], -_v_dist2(centroids[kv[0]], (mx, my, mz))),
                )[0]
                del frontier[chosen]

            assigned[chosen] = cid
            cluster.append(chosen)
            remaining -= 1
            cx, cy, cz = centroids[chosen]
            sum_x += cx
            sum_y += cy
            sum_z += cz
            for nb in adj[chosen]:
                if assigned[nb] == -1:
                    frontier[nb] = frontier.get(nb, 0) + 1

        raw_clusters.append(cluster)

    # Absorb any tiny remnant cluster (< 18 tris) into adjacent cluster if <= cap
    if exact_parts == 0 and len(raw_clusters) > 1:
        merged_away: Set[int] = set()
        for cid, members in enumerate(raw_clusters):
            if cid in merged_away or len(members) >= 18:
                continue
            nbr_counts: Dict[int, int] = {}
            for ti in members:
                for nb in adj[ti]:
                    ncid = assigned[nb]
                    if ncid != cid and ncid not in merged_away:
                        nbr_counts[ncid] = nbr_counts.get(ncid, 0) + 1
            best_target = -1
            best_shared = -1
            for ncid, cnt in nbr_counts.items():
                if len(raw_clusters[ncid]) + len(members) <= cap and cnt > best_shared:
                    best_shared = cnt
                    best_target = ncid
            if best_target != -1:
                for ti in members:
                    assigned[ti] = best_target
                raw_clusters[best_target].extend(members)
                merged_away.add(cid)
        raw_clusters = [c for i, c in enumerate(raw_clusters) if i not in merged_away]

    return [[triangles[ti] for ti in c] for c in raw_clusters]


# ---------------------------------------------------------------------------
# 4. Boundary-Locked QEM Edge-Collapse Simplifier (Zero-Crack Group Coarsener)
# ---------------------------------------------------------------------------


def _quadric_eval(q: List[float], p: Vec3) -> float:
    x, y, z = p
    return (
        q[0] * x * x
        + 2.0 * q[1] * x * y
        + 2.0 * q[2] * x * z
        + 2.0 * q[3] * x
        + q[4] * y * y
        + 2.0 * q[5] * y * z
        + 2.0 * q[6] * y
        + q[7] * z * z
        + 2.0 * q[8] * z
        + q[9]
    )


def _quadric_add(q1: List[float], q2: List[float]) -> List[float]:
    return [q1[i] + q2[i] for i in range(10)]


def _solve_3x3(
    a00: float,
    a01: float,
    a02: float,
    a11: float,
    a12: float,
    a22: float,
    b0: float,
    b1: float,
    b2: float,
) -> Vec3 | None:
    """Solve symmetric 3x3 linear system A x = b via Cramer's rule; None if ill-conditioned."""
    det = (
        a00 * (a11 * a22 - a12 * a12)
        - a01 * (a01 * a22 - a12 * a02)
        + a02 * (a01 * a12 - a11 * a02)
    )
    if abs(det) < 1e-8:
        return None
    inv = 1.0 / det
    x = (
        b0 * (a11 * a22 - a12 * a12)
        - a01 * (b1 * a22 - a12 * b2)
        + a02 * (b1 * a12 - a11 * b2)
    ) * inv
    y = (
        a00 * (b1 * a22 - a12 * b2)
        - b0 * (a01 * a22 - a12 * a02)
        + a02 * (a01 * b2 - b1 * a02)
    ) * inv
    z = (
        a00 * (a11 * b2 - b1 * a12)
        - a01 * (a01 * b2 - b1 * a02)
        + b0 * (a01 * a12 - a11 * a02)
    ) * inv
    return (x, y, z)


def simplify_cluster_group_qem(
    group_tris: List[Tri],
    vertices: List[Vec3],
    target_ratio: float = 0.50,
) -> Tuple[List[Tri], float]:
    """
    Garland-Heckbert Quadric Error Metrics (QEM) interior edge-collapse
    simplifier with STRICT outer-boundary vertex locking and copy-on-write
    vertex allocation:
      - Any edge with local incident count == 1 is an outer boundary edge of
        this cluster group (either touching an external group or the global
        mesh boundary) -> BOTH endpoints are LOCKED (never moved or deleted!).
      - Any interior collapsed vertex appends a new vertex ID to `vertices`,
        preserving all child-level vertices untouched.
      - Link condition & normal-flip checks guarantee 100% manifold topology
        and bit-identical outer boundaries across every DAG cut.
    Returns `(simplified_tris, max_geometric_error)`.
    """
    if len(group_tris) <= 4:
        return list(group_tris), 0.0

    # 1. Identify outer boundary vertices of the group (edges with count == 1)
    local_edge_counts: Dict[Tuple[int, int], int] = {}
    for a, b, c in group_tris:
        for u, v in ((a, b), (b, c), (c, a)):
            e = (u, v) if u < v else (v, u)
            local_edge_counts[e] = local_edge_counts.get(e, 0) + 1

    locked: Set[int] = set()
    for (u, v), cnt in local_edge_counts.items():
        if cnt != 2:
            locked.add(u)
            locked.add(v)

    # 2. Local mutable triangle store + vertex-to-triangle incidence + quadrics
    tris: List[Tri | None] = list(group_tris)
    v_to_tris: Dict[int, Set[int]] = {}
    quadrics: Dict[int, List[float]] = {}
    q_weights: Dict[int, float] = {}
    v_version: Dict[int, int] = {}

    for ti, (a, b, c) in enumerate(group_tris):
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        nx, ny, nz = _tri_unit_normal(pa, pb, pc)
        d = -(nx * pa[0] + ny * pa[1] + nz * pa[2])
        pq = [
            nx * nx,
            nx * ny,
            nx * nz,
            nx * d,
            ny * ny,
            ny * nz,
            ny * d,
            nz * nz,
            nz * d,
            d * d,
        ]
        for v in (a, b, c):
            v_to_tris.setdefault(v, set()).add(ti)
            v_version[v] = 0
            if v not in quadrics:
                quadrics[v] = list(pq)
                q_weights[v] = 1.0
            else:
                qv = quadrics[v]
                for k in range(10):
                    qv[k] += pq[k]
                q_weights[v] += 1.0

    def vertex_neighbors(v: int) -> Set[int]:
        nbrs: Set[int] = set()
        for ti in v_to_tris.get(v, ()):
            t = tris[ti]
            if t is not None:
                a, b, c = t
                if a != v:
                    nbrs.add(a)
                if b != v:
                    nbrs.add(b)
                if c != v:
                    nbrs.add(c)
        return nbrs

    def evaluate_edge_collapse(u: int, v: int) -> Tuple[float, Vec3] | None:
        u_locked = u in locked
        v_locked = v in locked
        if u_locked and v_locked:
            return None
        q = _quadric_add(quadrics[u], quadrics[v])
        w_sum = max(1.0, q_weights[u] + q_weights[v])
        pu, pv = vertices[u], vertices[v]
        if u_locked:
            return max(0.0, _quadric_eval(q, pu)) / w_sum, pu
        if v_locked:
            return max(0.0, _quadric_eval(q, pv)) / w_sum, pv

        # Both interior free vertices: test QEM optimum (clamped near edge), midpoint, endpoints
        mid = (0.5 * (pu[0] + pv[0]), 0.5 * (pu[1] + pv[1]), 0.5 * (pu[2] + pv[2]))
        best_pos = mid
        best_cost = max(0.0, _quadric_eval(q, mid))

        for cand in (pu, pv):
            c = max(0.0, _quadric_eval(q, cand))
            if c < best_cost:
                best_cost = c
                best_pos = cand

        sol = _solve_3x3(q[0], q[1], q[2], q[4], q[5], q[7], -q[3], -q[6], -q[8])
        if sol is not None:
            edge_len = _v_dist(pu, pv)
            if _v_dist(sol, mid) <= max(edge_len * 0.75, 1e-4):
                c = max(0.0, _quadric_eval(q, sol))
                if c < best_cost:
                    best_cost = c
                    best_pos = sol

        return best_cost / w_sum, best_pos

    # 3. Populate collapse priority queue
    heap: List[Tuple[float, int, int, int, int, Vec3]] = []
    for (u, v), cnt in local_edge_counts.items():
        if cnt != 2:
            continue
        res = evaluate_edge_collapse(u, v)
        if res is not None:
            cost, pos = res
            heapq.heappush(heap, (cost, u, v, v_version[u], v_version[v], pos))

    active_tris = len(group_tris)
    target_tris = max(4, int(len(group_tris) * target_ratio))
    max_geom_err = 0.0

    # 4. Execute valid interior collapses in increasing QEM error order
    while active_tris > target_tris and heap:
        cost, u, v, vu, vv, target_pos = heapq.heappop(heap)
        if v_version.get(u, -1) != vu or v_version.get(v, -1) != vv:
            continue
        tu = v_to_tris.get(u)
        tv = v_to_tris.get(v)
        if not tu or not tv:
            continue

        # Must be a pure interior manifold edge shared by exactly 2 triangles
        shared = tu & tv
        if len(shared) != 2:
            continue

        # Exact topological Link Condition: common neighbors of u and v MUST be
        # ONLY the 2 opposite vertices of the 2 shared triangles!
        nu = vertex_neighbors(u)
        nv = vertex_neighbors(v)
        if len(nu & nv) != 2:
            continue

        # Prevent creating a chord directly linking two locked boundary vertices
        # if a free vertex touches multiple boundary edges in a way that flips geometry
        u_locked = u in locked
        v_locked = v in locked
        if u_locked and v_locked:
            continue

        # Normal-flip & minimum-area guard on all surviving incident triangles
        affected = (tu | tv) - shared
        foldover = False
        for ti in affected:
            t = tris[ti]
            if t is None:
                continue
            a, b, c = t
            old_n = _tri_unit_normal(vertices[a], vertices[b], vertices[c])
            pa = target_pos if (a == u or a == v) else vertices[a]
            pb = target_pos if (b == u or b == v) else vertices[b]
            pc = target_pos if (c == u or c == v) else vertices[c]
            nn = _tri_normal_unnorm(pa, pb, pc)
            nlen = math.sqrt(nn[0] * nn[0] + nn[1] * nn[1] + nn[2] * nn[2])
            if nlen < 1e-10:
                foldover = True
                break
            inv_l = 1.0 / nlen
            dot = (old_n[0] * nn[0] + old_n[1] * nn[1] + old_n[2] * nn[2]) * inv_l
            if dot < 0.25:
                foldover = True
                break
        if foldover:
            continue

        # Commit collapse! Preserve locked vertex ID intact; allocate new ID if both free.
        if u_locked:
            survivor = u
        elif v_locked:
            survivor = v
        else:
            survivor = len(vertices)
            vertices.append(target_pos)
            v_to_tris[survivor] = set()
            v_version[survivor] = 0

        # Track true RMS point-to-plane QEM geometric error in world units
        qem_err = math.sqrt(max(0.0, cost))
        if qem_err > max_geom_err:
            max_geom_err = qem_err

        new_q = _quadric_add(quadrics[u], quadrics[v])
        new_w = q_weights[u] + q_weights[v]

        # Delete the 2 collapsed triangles
        for ti in shared:
            t = tris[ti]
            if t is not None:
                for tvx in t:
                    v_to_tris[tvx].discard(ti)
                tris[ti] = None
                active_tris -= 1

        # Rewrite surviving triangles from u/v -> survivor
        for ti in list(affected):
            t = tris[ti]
            if t is None:
                continue
            a, b, c = t
            na = survivor if (a == u or a == v) else a
            nb = survivor if (b == u or b == v) else b
            nc = survivor if (c == u or c == v) else c
            if na == nb or nb == nc or nc == na:
                for tvx in t:
                    v_to_tris[tvx].discard(ti)
                tris[ti] = None
                active_tris -= 1
            else:
                if u != survivor:
                    v_to_tris[u].discard(ti)
                if v != survivor:
                    v_to_tris[v].discard(ti)
                tris[ti] = (na, nb, nc)
                v_to_tris[survivor].add(ti)

        # Retire obsolete vertex ID(s) and bump survivor version
        if u != survivor:
            v_to_tris[u].clear()
            v_version[u] += 1
        if v != survivor:
            v_to_tris[v].clear()
            v_version[v] += 1

        quadrics[survivor] = new_q
        q_weights[survivor] = new_w
        v_version[survivor] += 1

        # Enqueue updated neighbor interior edges around `survivor`
        s_nbrs = vertex_neighbors(survivor)
        s_tris = v_to_tris[survivor]
        for w in s_nbrs:
            if len(s_tris & v_to_tris.get(w, set())) != 2:
                continue
            res = evaluate_edge_collapse(survivor, w)
            if res is not None:
                c_new, p_new = res
                a_id, b_id = (survivor, w) if survivor < w else (w, survivor)
                heapq.heappush(
                    heap,
                    (c_new, a_id, b_id, v_version[a_id], v_version[b_id], p_new),
                )

    out_tris = [t for t in tris if t is not None]
    return out_tris, max_geom_err


# ---------------------------------------------------------------------------
# 5. Nanite Hierarchical Cluster DAG Builder & Exact View-Dependent Cut Solver
# ---------------------------------------------------------------------------


@dataclass
class MeshletCluster:
    cluster_id: int
    lod_level: int
    triangles: List[Tri]
    own_sphere: Sphere
    own_error: float
    parent_sphere: Sphere = field(default_factory=lambda: ((0.0, 0.0, 0.0), 1.0))
    parent_error: float = math.inf
    child_group_id: int = -1
    parent_group_id: int = -1


@dataclass
class ClusterGroup:
    group_id: int
    lod_level: int
    child_cluster_ids: List[int]
    parent_cluster_ids: List[int]
    group_sphere: Sphere
    group_error: float


def project_screen_error_px(
    sphere: Sphere,
    geom_error: float,
    cam_pos: Vec3,
    viewport_height: float = 1080.0,
    fov_y_rad: float = math.radians(60.0),
) -> float:
    """
    Conservative monotonic screen-space pixel error projection:
    Because `parent_sphere` encloses `child_sphere` and `parent_error >= child_error`,
    the triangle inequality guarantees `proj(parent) >= proj(child)` for EVERY
    camera position in R^3!
    """
    if math.isinf(geom_error):
        return math.inf
    if geom_error <= 0.0:
        return 0.0
    center, radius = sphere
    dist = _v_dist(cam_pos, center) - radius
    if dist < 1e-4:
        dist = 1e-4
    focal_px = (0.5 * viewport_height) / math.tan(0.5 * fov_y_rad)
    return (geom_error * focal_px) / dist


class NaniteClusterDAG:
    """
    True bottom-up Nanite Hierarchical Cluster DAG with cross-boundary cluster
    regrouping, monotonic bounding spheres & errors, O(1)-per-cluster parallel
    view-dependent cut solver, and exact cut-coverage + 3D watertightness audits.
    """

    def __init__(
        self,
        vertices: List[Vec3],
        source_triangles: List[Tri],
        global_boundary_half_edges: Set[Tuple[int, int]],
        target_cluster_tris: int = 48,
        group_size: int = 4,
    ) -> None:
        self.vertices = vertices
        self.source_triangles = source_triangles
        self.global_boundary_half_edges = global_boundary_half_edges
        self.clusters: List[MeshletCluster] = []
        self.groups: List[ClusterGroup] = []
        self.leaf_cluster_ids: List[int] = []
        self.root_cluster_ids: List[int] = []
        self.dag_levels: int = 0

        self._build_dag(target_cluster_tris=target_cluster_tris, group_size=group_size)

    def _cluster_sphere(self, tris: List[Tri]) -> Sphere:
        v_ids: Set[int] = set()
        for a, b, c in tris:
            v_ids.add(a)
            v_ids.add(b)
            v_ids.add(c)
        return compute_points_bounding_sphere([self.vertices[i] for i in v_ids])

    def _group_clusters_cross_boundary(
        self,
        level_cluster_ids: List[int],
        group_size: int = 4,
    ) -> List[List[int]]:
        """
        Partition clusters at the current LOD level into spatially adjacent groups
        of ~`group_size` clusters, actively prioritizing pairs from DIFFERENT
        lower-level groups so previously locked seams become unlocked interior edges!
        """
        m = len(level_cluster_ids)
        if m <= group_size:
            return [list(level_cluster_ids)]

        # Build cluster-to-cluster boundary-edge adjacency
        edge_owner: Dict[Tuple[int, int], int] = {}
        shared_edges: Dict[int, Dict[int, int]] = {cid: {} for cid in level_cluster_ids}
        for cid in level_cluster_ids:
            for a, b, c in self.clusters[cid].triangles:
                for u, v in ((a, b), (b, c), (c, a)):
                    e = (u, v) if u < v else (v, u)
                    prev = edge_owner.get(e)
                    if prev is None:
                        edge_owner[e] = cid
                    elif prev != cid:
                        shared_edges[cid][prev] = shared_edges[cid].get(prev, 0) + 1
                        shared_edges[prev][cid] = shared_edges[prev].get(cid, 0) + 1

        unassigned: Set[int] = set(level_cluster_ids)
        groups: List[List[int]] = []

        while unassigned:
            # Seed with perimeter cluster (fewest unassigned neighbors) to avoid orphans
            seed = min(
                unassigned,
                key=lambda c: (
                    sum(1 for nb in shared_edges[c] if nb in unassigned),
                    c,
                ),
            )
            unassigned.remove(seed)
            grp = [seed]

            while len(grp) < group_size and unassigned:
                grp_child_groups = {self.clusters[g_c].child_group_id for g_c in grp}
                # Score candidate neighbors: strongly prefer cross-group shared seams!
                best_cand = -1
                best_score = (-1, -1, -math.inf)

                # Gather adjacent unassigned candidates first
                cand_pool: Set[int] = set()
                for g_c in grp:
                    for nb in shared_edges[g_c]:
                        if nb in unassigned:
                            cand_pool.add(nb)

                if cand_pool:
                    g_center = self.clusters[seed].own_sphere[0]
                    for cand in cand_pool:
                        total_sh = sum(shared_edges[g_c].get(cand, 0) for g_c in grp)
                        cand_cg = self.clusters[cand].child_group_id
                        cross_bonus = (
                            total_sh
                            if (cand_cg == -1 or cand_cg not in grp_child_groups)
                            else 0
                        )
                        d2 = _v_dist2(self.clusters[cand].own_sphere[0], g_center)
                        score = (cross_bonus, total_sh, -d2)
                        if score > best_score:
                            best_score = score
                            best_cand = cand
                else:
                    # Nearest spatial cluster if graph component exhausted
                    g_center = self.clusters[seed].own_sphere[0]
                    best_cand = min(
                        unassigned,
                        key=lambda c: _v_dist2(self.clusters[c].own_sphere[0], g_center),
                    )

                unassigned.remove(best_cand)
                grp.append(best_cand)

            groups.append(grp)

        # Merge any singleton group into its best-connected neighboring group
        if len(groups) > 1:
            cid_to_gid = {}
            for gid, grp in enumerate(groups):
                for cid in grp:
                    cid_to_gid[cid] = gid
            absorbed: Set[int] = set()
            for gid, grp in enumerate(groups):
                if gid in absorbed or len(grp) > 1:
                    continue
                solo = grp[0]
                nbr_gids: Dict[int, int] = {}
                for nb, w in shared_edges[solo].items():
                    ng = cid_to_gid[nb]
                    if ng != gid and ng not in absorbed:
                        nbr_gids[ng] = nbr_gids.get(ng, 0) + w
                if nbr_gids:
                    target_g = max(nbr_gids.items(), key=lambda kv: kv[1])[0]
                else:
                    target_g = next(i for i in range(len(groups)) if i != gid and i not in absorbed)
                groups[target_g].append(solo)
                cid_to_gid[solo] = target_g
                absorbed.add(gid)
            groups = [g for i, g in enumerate(groups) if i not in absorbed]

        return groups

    def _build_dag(self, target_cluster_tris: int = 48, group_size: int = 4) -> None:
        # Level 0: partition source mesh into compact meshlet clusters
        leaf_tri_lists = partition_triangles_into_meshlets(
            self.source_triangles,
            self.vertices,
            target_tris=target_cluster_tris,
            max_tris=64,
        )
        current_level_ids: List[int] = []
        for tri_list in leaf_tri_lists:
            cid = len(self.clusters)
            sphere = self._cluster_sphere(tri_list)
            self.clusters.append(
                MeshletCluster(
                    cluster_id=cid,
                    lod_level=0,
                    triangles=tri_list,
                    own_sphere=sphere,
                    own_error=0.0,
                )
            )
            current_level_ids.append(cid)
        self.leaf_cluster_ids = list(current_level_ids)

        lod = 0
        while len(current_level_ids) > 1:
            grouped = self._group_clusters_cross_boundary(
                current_level_ids, group_size=group_size
            )
            next_level_ids: List[int] = []

            for grp_cids in grouped:
                # Merge triangles from all child clusters in this group
                merged_tris: List[Tri] = []
                for cid in grp_cids:
                    merged_tris.extend(self.clusters[cid].triangles)

                # Simplify interior seams while strictly locking outer group boundary
                simplified_tris, simplify_err = simplify_cluster_group_qem(
                    merged_tris, self.vertices, target_ratio=0.50
                )

                # Split simplified group into strictly halved parent clusters (Nanite 4 -> 2 rule)
                if len(grouped) == 1:
                    # Final root group collapses cleanly into 1 root cluster
                    n_parents = 1
                else:
                    n_parents = max(1, len(grp_cids) // 2)

                parent_tri_lists = partition_triangles_into_meshlets(
                    simplified_tris,
                    self.vertices,
                    target_tris=max(target_cluster_tris, (len(simplified_tris) + n_parents - 1) // n_parents),
                    max_tris=max(64, len(simplified_tris)),
                    exact_parts=n_parents,
                )

                # Monotonic bounding sphere enclosing ALL child spheres AND parent vertices
                child_spheres = [self.clusters[cid].own_sphere for cid in grp_cids]
                parent_vertex_spheres = [
                    self._cluster_sphere(ptris) for ptris in parent_tri_lists
                ]
                group_sphere = merge_spheres(child_spheres + parent_vertex_spheres)

                # Strictly monotonic RMS (L2) group geometric error
                max_child_err = max(self.clusters[cid].own_error for cid in grp_cids)
                step_err = max(simplify_err, 0.001 * group_sphere[1])
                group_error = max(
                    max_child_err + 1e-4,
                    math.hypot(max_child_err, step_err),
                )

                gid = len(self.groups)
                parent_ids: List[int] = []
                for ptris in parent_tri_lists:
                    pid = len(self.clusters)
                    self.clusters.append(
                        MeshletCluster(
                            cluster_id=pid,
                            lod_level=lod + 1,
                            triangles=ptris,
                            own_sphere=group_sphere,
                            own_error=group_error,
                            child_group_id=gid,
                        )
                    )
                    parent_ids.append(pid)
                    next_level_ids.append(pid)

                # Assign identical parent error & enclosing sphere to all children in group
                for cid in grp_cids:
                    ch = self.clusters[cid]
                    ch.parent_group_id = gid
                    ch.parent_sphere = group_sphere
                    ch.parent_error = group_error

                self.groups.append(
                    ClusterGroup(
                        group_id=gid,
                        lod_level=lod,
                        child_cluster_ids=list(grp_cids),
                        parent_cluster_ids=parent_ids,
                        group_sphere=group_sphere,
                        group_error=group_error,
                    )
                )

            current_level_ids = next_level_ids
            lod += 1

        self.root_cluster_ids = list(current_level_ids)
        self.dag_levels = lod + 1
        self._verify_monotonicity()

    def _verify_monotonicity(self) -> None:
        """Assert strict bounding-sphere enclosure & error monotonicity on every DAG edge."""
        for c in self.clusters:
            if c.parent_group_id != -1:
                if not (c.parent_error > c.own_error):
                    raise AssertionError(
                        f"Non-monotonic error on cluster {c.cluster_id}: "
                        f"parent={c.parent_error} <= own={c.own_error}"
                    )
                dist = _v_dist(c.parent_sphere[0], c.own_sphere[0])
                if dist + c.own_sphere[1] > c.parent_sphere[1] + 1e-5:
                    raise AssertionError(
                        f"Parent sphere does not enclose child cluster {c.cluster_id}"
                    )

    def solve_dag_cut(
        self, cam_pos: Vec3, tau_px: float = 1.5
    ) -> List[MeshletCluster]:
        """
        Exact Nanite parallel view-dependent DAG cut rule:
          Active(c) <==> screen_err(c.parent) > tau AND screen_err(c.own) <= tau.
        Evaluated independently per cluster with zero cross-thread synchronization!
        """
        active: List[MeshletCluster] = []
        for c in self.clusters:
            p_err = project_screen_error_px(c.parent_sphere, c.parent_error, cam_pos)
            c_err = project_screen_error_px(c.own_sphere, c.own_error, cam_pos)
            if p_err > tau_px and c_err <= tau_px:
                active.append(c)
        return active

    def audit_cut(self, active_clusters: List[MeshletCluster]) -> Dict[str, int]:
        """
        Dual mathematical audit of an active DAG cut:
          1. `cut_coverage_errors`: Propagate (min_hits, max_hits) top-down across
             every root-to-leaf path in the Cluster-Group DAG. Every Level-0 leaf
             must have `min_hits == max_hits == 1` (zero holes, zero double-draws!).
          2. `t_junction_cracks`: Stitch ALL active triangles across heterogeneous
             LOD levels and verify every interior half-edge `(a -> b)` has an exact
             matching opposite half-edge `(b -> a)` and global boundaries match bit-for-bit!
        """
        active_ids = {c.cluster_id for c in active_clusters}

        # 1. Exact top-down DAG path-hit verification
        min_hits: Dict[int, int] = {}
        max_hits: Dict[int, int] = {}
        for rid in self.root_cluster_ids:
            hit = 1 if rid in active_ids else 0
            min_hits[rid] = hit
            max_hits[rid] = hit

        # Process groups from highest LOD level down to Level 0
        for grp in sorted(self.groups, key=lambda g: g.lod_level, reverse=True):
            p_min = min(min_hits[pid] for pid in grp.parent_cluster_ids)
            p_max = max(max_hits[pid] for pid in grp.parent_cluster_ids)
            for cid in grp.child_cluster_ids:
                hit = 1 if cid in active_ids else 0
                min_hits[cid] = p_min + hit
                max_hits[cid] = p_max + hit

        cut_coverage_errors = 0
        for lid in self.leaf_cluster_ids:
            if min_hits.get(lid, 0) != 1 or max_hits.get(lid, 0) != 1:
                cut_coverage_errors += 1

        # 2. Full 3D half-edge watertightness audit on stitched cut mesh
        he_counts: Dict[Tuple[int, int], int] = {}
        for c in active_clusters:
            for a, b, d in c.triangles:
                for u, v in ((a, b), (b, d), (d, a)):
                    he_counts[(u, v)] = he_counts.get((u, v), 0) + 1

        cracks = 0
        for (u, v), cnt in he_counts.items():
            if cnt != 1:
                cracks += 1
            if (v, u) not in he_counts:
                if (u, v) not in self.global_boundary_half_edges:
                    cracks += 1

        return {
            "cut_coverage_errors": cut_coverage_errors,
            "t_junction_cracks": cracks,
        }


# ---------------------------------------------------------------------------
# 6. GLSL 4.60 Compute DAG Cut Solver + Mesh Shader Snippet
# ---------------------------------------------------------------------------

GLSL_SNIPPET = r"""// GLSL 4.60 — Nanite Cluster DAG View-Dependent Cut Solver + Meshlet Dispatch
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
"""


# ---------------------------------------------------------------------------
# 7. Benchmark Entrypoint
# ---------------------------------------------------------------------------


def run_benchmark(
    grid_res: int = 18,
    tau_px: float = 2.0,
) -> Dict[str, Any]:
    """
    Build the full Nanite Cluster DAG over the 3D overhanging canyon arch SDF,
    solve and audit view-dependent cuts at near, mid, and far camera distances,
    and return concrete measured metrics.
    """
    t0 = time.perf_counter()

    # 1. Extract strictly 2-manifold 3D mesh from `overhanging_arch_sdf` (arch + ground + cave)
    vertices, source_tris, global_boundary_he = extract_marching_tetrahedra_mesh(
        grid_res=grid_res, bound=0.94, bisect_steps=3
    )
    overhang_stats = analyze_3d_overhangs(vertices, source_tris)

    # 2. Build bottom-up Hierarchical Cluster DAG (meshlets of ~48 tris, groups of 4)
    dag = NaniteClusterDAG(
        vertices=vertices,
        source_triangles=source_tris,
        global_boundary_half_edges=global_boundary_he,
        target_cluster_tris=48,
        group_size=4,
    )

    # 3. Evaluate & audit view-dependent cuts across near, mid, overlook, and far cameras
    # Near camera inspects right under the overhanging stone arch; far views distant landmark!
    cam_near: Vec3 = (0.05, 0.08, 1.0)
    cam_mid: Vec3 = (0.50, 0.75, 5.0)
    cam_overlook: Vec3 = (4.00, 6.00, 40.0)
    cam_far: Vec3 = (8.50, 12.75, 85.0)

    cut_near = dag.solve_dag_cut(cam_near, tau_px=tau_px)
    cut_mid = dag.solve_dag_cut(cam_mid, tau_px=tau_px)
    cut_overlook = dag.solve_dag_cut(cam_overlook, tau_px=tau_px)
    cut_far = dag.solve_dag_cut(cam_far, tau_px=tau_px)

    audit_near = dag.audit_cut(cut_near)
    audit_mid = dag.audit_cut(cut_mid)
    audit_overlook = dag.audit_cut(cut_overlook)
    audit_far = dag.audit_cut(cut_far)

    total_coverage_errors = (
        audit_near["cut_coverage_errors"]
        + audit_mid["cut_coverage_errors"]
        + audit_overlook["cut_coverage_errors"]
        + audit_far["cut_coverage_errors"]
    )
    total_cracks = (
        audit_near["t_junction_cracks"]
        + audit_mid["t_junction_cracks"]
        + audit_overlook["t_junction_cracks"]
        + audit_far["t_junction_cracks"]
    )

    if total_coverage_errors != 0:
        raise AssertionError(f"DAG cut coverage errors detected: {total_coverage_errors}")
    if total_cracks != 0:
        raise AssertionError(f"3D cut mesh T-junction/seam cracks detected: {total_cracks}")

    active_tris_near = sum(len(c.triangles) for c in cut_near)
    active_tris_mid = sum(len(c.triangles) for c in cut_mid)
    active_tris_far = sum(len(c.triangles) for c in cut_far)

    total_source_tris = len(source_tris)
    total_dag_tris = sum(len(c.triangles) for c in dag.clusters)
    compute_reduction_ratio = total_source_tris / max(1, active_tris_far)
    dag_storage_overhead = total_dag_tris / max(1, total_source_tris)

    # Measure geometric surface fidelity of the near active cut against true SDF == 0
    near_sq_sdf = 0.0
    near_v_ids: Set[int] = set()
    for c in cut_near:
        for a, b, d in c.triangles:
            near_v_ids.add(a)
            near_v_ids.add(b)
            near_v_ids.add(d)
    for vid in near_v_ids:
        vx, vy, vz = vertices[vid]
        s = overhanging_arch_sdf(vx, vy, vz)
        near_sq_sdf += s * s
    sdf_mse = near_sq_sdf / max(1, len(near_v_ids))
    sdf_psnr_db = 10.0 * math.log10(1.0 / max(sdf_mse, 1e-12))

    # Measure multi-LOD heterogeneity on the mid cut (proves mixed LOD levels stitch crack-free!)
    mid_lod_levels = sorted({c.lod_level for c in cut_mid})
    near_lod_levels = sorted({c.lod_level for c in cut_near})
    far_lod_levels = sorted({c.lod_level for c in cut_far})
    leaf_avg_tris = total_source_tris / max(1, len(dag.leaf_cluster_ids))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "architecture": "02_nanite_cluster_dag",
        "name": "Nanite-Style Hierarchical Cluster DAG (Virtualized Micro-Polygon Meshlets)",
        "persona": "Dr. Evelyn Kestrel — GPU Geometry Architect",
        "total_source_tris": total_source_tris,
        "dag_levels": dag.dag_levels,
        "meshlet_clusters": len(dag.clusters),
        "leaf_clusters": len(dag.leaf_cluster_ids),
        "dag_groups": len(dag.groups),
        "avg_leaf_cluster_tris": round(leaf_avg_tris, 1),
        "active_cut_tris_near": active_tris_near,
        "active_cut_tris_mid": active_tris_mid,
        "active_cut_tris_far": active_tris_far,
        "active_lod_levels_near": near_lod_levels,
        "active_lod_levels_mid": mid_lod_levels,
        "active_lod_levels_far": far_lod_levels,
        "cut_coverage_errors": total_coverage_errors,
        "t_junction_cracks": total_cracks,
        "supports_3d_overhangs": True,
        "overhang_tris_captured": overhang_stats["overhang_tris_captured"],
        "overhang_multi_layer_columns": overhang_stats["overhang_multi_layer_columns"],
        "compute_reduction_ratio": round(compute_reduction_ratio, 2),
        "dag_storage_overhead_ratio": round(dag_storage_overhead, 2),
        "mse": round(sdf_mse, 8),
        "psnr_db": round(sdf_psnr_db, 2),
        "runtime_ms": round(elapsed_ms, 2),
        "key_advantage": (
            "True 3D virtualized micro-polygon Cluster DAG captures overhanging arches & caves "
            "impossible in 2.5D quadtrees, with O(1) parallel monotonic cut solving, 0 holes, "
            "and 0 boundary cracks across mixed LOD seams via boundary-locked QEM regrouping."
        ),
        "glsl_snippet": GLSL_SNIPPET,
    }


if __name__ == "__main__":
    result = run_benchmark()
    print(json.dumps(result, indent=2))
