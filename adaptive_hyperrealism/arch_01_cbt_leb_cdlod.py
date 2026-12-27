#!/usr/bin/env python3
"""
Architecture 01 — Concurrent Binary Tree (CBT) Longest-Edge Bisection (LEB)
+ CDLOD Nested Concentric Morphing Rings.

Author: Dr. Evelyn Kestrel — GPU Geometry Architect
Dependencies: 100% Python 3 standard library (zero third-party packages).

Implements:
  1. Dupuy (2020) Concurrent Binary Tree (CBT) flat bitfield heap + bottom-up
     sum-reduction tree + O(D) GPU-style `decode_node(thread_id)` leaf lookup.
  2. Exact Longest-Edge Bisection (LEB) right-isosceles triangle decoder and
     O(D) inductive neighbor state machine `(left, right, twin)` with matched
     diamond splitting — mathematically guaranteeing ZERO T-junction cracks.
  3. Curvature/midpoint-error-driven adaptive subdivision of `hyperreal_heightfield`
     concentrated along the sharp diagonal basalt canyon crack, with exact O(D)
     CBT tree point-location evaluation on a 64x64 ground-truth grid.
  4. Programmatic topological mesh auditor verifying exact half-edge pairing,
     unit area coverage, and 0 T-junction cracks.
  5. Strugar (2009) CDLOD nested concentric morphing ring evaluator verifying
     continuous C0 morphing with 0.0 popping across all ring transitions.
"""
from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Tuple

from adaptive_hyperrealism.scene_ground_truth import hyperreal_heightfield

Vec2 = Tuple[float, float]
Vec3 = Tuple[float, float, float]
Tri2D = Tuple[Vec2, Vec2, Vec2]


# ---------------------------------------------------------------------------
# 1. Concurrent Binary Tree (CBT) Flat Bitfield Heap (Dupuy, HPG 2020)
# ---------------------------------------------------------------------------


class ConcurrentBinaryTree:
    """
    GPU-friendly flat bitfield heap storing a dynamic full binary tree up to
    `max_depth` levels using 1 bit per deepest leaf slot plus a bottom-up
    sum-reduction heap for lock-free parallel thread-to-triangle decoding.
    """

    def __init__(self, max_depth: int = 13) -> None:
        if max_depth < 2:
            raise ValueError("CBT max_depth must be >= 2")
        self.max_depth = max_depth
        self.leaf_capacity = 1 << max_depth  # 2^D leaf bit slots
        self.bitfield = bytearray((self.leaf_capacity + 7) // 8)
        # 1-indexed binary sum-reduction heap of length 2^(D+1)
        self.heap: List[int] = [0] * (self.leaf_capacity << 1)
        self._init_root_diamond()

    def _init_root_diamond(self) -> None:
        """Initialize the two depth-1 root triangles (nodes 2 and 3) covering [0,1]^2."""
        # Node 2 leftmost leaf bit index = 0; Node 3 leftmost leaf bit index = 2^(D-1)
        self.set_bit(0, 1)
        self.set_bit(self.leaf_capacity >> 1, 1)
        self.update_sum_reduction()

    @staticmethod
    def node_depth(node_id: int) -> int:
        return node_id.bit_length() - 1

    def get_bit(self, bit_index: int) -> int:
        return (self.bitfield[bit_index >> 3] >> (bit_index & 7)) & 1

    def set_bit(self, bit_index: int, value: int) -> None:
        byte_idx = bit_index >> 3
        mask = 1 << (bit_index & 7)
        if value:
            self.bitfield[byte_idx] |= mask
        else:
            self.bitfield[byte_idx] &= ~mask

    def split_bit_index(self, node_id: int) -> int:
        """
        Leftmost leaf bit index of right child (2*node_id + 1).
        In a full binary tree encoded in a CBT bitfield, `node_id` is split iff
        this single bit equals 1 (its left child inherits `node_id`'s own leftmost 1-bit).
        """
        depth = node_id.bit_length() - 1
        right_child = (node_id << 1) | 1
        heap_leaf_idx = right_child << (self.max_depth - depth - 1)
        return heap_leaf_idx - self.leaf_capacity

    def is_split(self, node_id: int) -> bool:
        depth = node_id.bit_length() - 1
        if depth < 1 or depth >= self.max_depth:
            return False
        return self.get_bit(self.split_bit_index(node_id)) == 1

    def mark_split(self, node_id: int) -> None:
        depth = node_id.bit_length() - 1
        if 1 <= depth < self.max_depth:
            self.set_bit(self.split_bit_index(node_id), 1)

    def update_sum_reduction(self) -> None:
        """Bottom-up parallel-equivalent sum reduction across the flat heap."""
        base = self.leaf_capacity
        heap = self.heap
        bf = self.bitfield
        for i in range(base):
            heap[base + i] = (bf[i >> 3] >> (i & 7)) & 1
        for k in range(base - 1, 0, -1):
            heap[k] = heap[k << 1] + heap[(k << 1) | 1]

    def node_count(self) -> int:
        """Total number of active leaf triangles currently encoded in the CBT."""
        return self.heap[1]

    def decode_node(self, leaf_rank: int) -> int:
        """
        O(D) lock-free lookup mapping dense GPU instance/thread index
        `leaf_rank in [0, node_count() - 1]` to its exact CBT heap node ID.
        """
        node = 1
        heap = self.heap
        while heap[node] > 1:
            left = node << 1
            left_count = heap[left]
            if leaf_rank < left_count:
                node = left
            else:
                leaf_rank -= left_count
                node = left | 1
        return node

    def bitfield_bytes(self) -> int:
        return len(self.bitfield)


# ---------------------------------------------------------------------------
# 2. Longest-Edge Bisection (LEB) Geometry & Matched Diamond Splitting
# ---------------------------------------------------------------------------


def leb_decode_triangle(node_id: int) -> Tri2D:
    """
    Decode CBT heap node ID to its exact CCW right-isosceles triangle `(v0, v1, v2)`
    on `[0, 1]^2`, where `v0` is the right-angle apex and `(v1, v2)` is the
    hypotenuse (longest edge).
    """
    depth = node_id.bit_length() - 1
    root_bit = (node_id >> (depth - 1)) & 1
    if root_bit == 0:
        # Root node 2: apex (0,1), hypotenuse (0,0) -> (1,1)
        v0x, v0y = 0.0, 1.0
        v1x, v1y = 0.0, 0.0
        v2x, v2y = 1.0, 1.0
    else:
        # Root node 3: apex (1,0), hypotenuse (1,1) -> (0,0)
        v0x, v0y = 1.0, 0.0
        v1x, v1y = 1.0, 1.0
        v2x, v2y = 0.0, 0.0

    for shift in range(depth - 2, -1, -1):
        mx = 0.5 * (v1x + v2x)
        my = 0.5 * (v1y + v2y)
        if ((node_id >> shift) & 1) == 0:
            # Left child C0 = (m, v0, v1)
            v2x, v2y = v1x, v1y
            v1x, v1y = v0x, v0y
            v0x, v0y = mx, my
        else:
            # Right child C1 = (m, v2, v0)
            v1x, v1y = v2x, v2y
            v2x, v2y = v0x, v0y
            v0x, v0y = mx, my

    return ((v0x, v0y), (v1x, v1y), (v2x, v2y))


def leb_neighbors(node_id: int) -> Tuple[int, int, int]:
    """
    Exact O(D) inductive neighbor state machine returning `(left, right, twin)`
    at the exact same depth as `node_id` (0 denotes a domain boundary edge):
      - `left`:  neighbor across leg `(v0, v1)` (shares its `(v2, v0)` leg)
      - `right`: neighbor across leg `(v2, v0)` (shares its `(v0, v1)` leg)
      - `twin`:  diamond partner across hypotenuse `(v1, v2)` (shares its hypotenuse)
    """
    depth = node_id.bit_length() - 1
    root_bit = (node_id >> (depth - 1)) & 1
    if root_bit == 0:
        cur, left, right, twin = 2, 0, 0, 3
    else:
        cur, left, right, twin = 3, 0, 0, 2

    for shift in range(depth - 2, -1, -1):
        bit = (node_id >> shift) & 1
        if bit == 0:
            n_left = (cur << 1) | 1
            n_right = ((twin << 1) | 1) if twin else 0
            n_twin = ((left << 1) | 1) if left else 0
            cur = cur << 1
        else:
            n_left = (twin << 1) if twin else 0
            n_right = cur << 1
            n_twin = (right << 1) if right else 0
            cur = (cur << 1) | 1
        left, right, twin = n_left, n_right, n_twin

    return (left, right, twin)


def leb_twin(node_id: int) -> int:
    """Return the same-depth diamond partner across `node_id`'s hypotenuse (or 0 on boundary)."""
    return leb_neighbors(node_id)[2]


def leb_split_diamond(cbt: ConcurrentBinaryTree, node_id: int) -> None:
    """
    Conforming Longest-Edge Bisection split (matched diamond splitting):
    Whenever `node_id` bisects its hypotenuse, its twin across the hypotenuse
    MUST also bisect the exact same edge — propagating upward strictly by depth
    (at most D steps) so T-junctions can NEVER arise.
    """
    depth = node_id.bit_length() - 1
    if depth < 1 or depth >= cbt.max_depth or cbt.is_split(node_id):
        return

    # Ensure node_id itself is materialized (its parent must already be split)
    if node_id >= 4 and not cbt.is_split(node_id >> 1):
        leb_split_diamond(cbt, node_id >> 1)

    cbt.mark_split(node_id)

    twin = leb_twin(node_id)
    if twin != 0 and not cbt.is_split(twin):
        if twin >= 4 and not cbt.is_split(twin >> 1):
            leb_split_diamond(cbt, twin >> 1)
        cbt.mark_split(twin)


# ---------------------------------------------------------------------------
# 3. Adaptive Heightfield Subdivision & Exact O(D) CBT Raster Evaluator
# ---------------------------------------------------------------------------


class AdaptiveCBTHeightfield:
    """
    Adaptive CBT/LEB terrain mesh over `hyperreal_heightfield(u, v, octaves=6)`
    with cached dyadic height samples and O(D) point-in-triangle tree descent.
    """

    def __init__(self, max_depth: int = 13, octaves: int = 6) -> None:
        self.cbt = ConcurrentBinaryTree(max_depth=max_depth)
        self.octaves = octaves
        self._height_cache: Dict[Tuple[int, int], float] = {}
        self._quant_scale = 1 << ((max_depth + 3) // 2 + 2)

    def sample_height(self, u: float, v: float) -> float:
        key = (round(u * self._quant_scale), round(v * self._quant_scale))
        val = self._height_cache.get(key)
        if val is None:
            val = hyperreal_heightfield(u, v, octaves=self.octaves)
            self._height_cache[key] = val
        return val

    def triangle_error(self, tri: Tri2D) -> float:
        """
        Estimate geometric approximation error of linear interpolation over `tri`
        by comparing true surface height against linear interpolation at the
        hypotenuse midpoint, both leg midpoints, and the triangle centroid.
        """
        (x0, y0), (x1, y1), (x2, y2) = tri
        h0 = self.sample_height(x0, y0)
        h1 = self.sample_height(x1, y1)
        h2 = self.sample_height(x2, y2)

        # Hypotenuse midpoint (exact vertex introduced if this triangle splits!)
        hm = self.sample_height(0.5 * (x1 + x2), 0.5 * (y1 + y2))
        err = abs(hm - 0.5 * (h1 + h2))

        # Leg midpoints (catch diagonal canyon ridges crossing legs)
        h01 = self.sample_height(0.5 * (x0 + x1), 0.5 * (y0 + y1))
        e01 = abs(h01 - 0.5 * (h0 + h1))
        if e01 > err:
            err = e01

        h02 = self.sample_height(0.5 * (x0 + x2), 0.5 * (y0 + y2))
        e02 = abs(h02 - 0.5 * (h0 + h2))
        if e02 > err:
            err = e02

        # Triangle centroid
        hc = self.sample_height((x0 + x1 + x2) / 3.0, (y0 + y1 + y2) / 3.0)
        ec = abs(hc - (h0 + h1 + h2) / 3.0)
        if ec > err:
            err = ec

        return err

    def refine(
        self,
        error_thresh: float = 0.015,
        min_depth: int = 5,
        max_passes: int = 16,
    ) -> int:
        """
        Iteratively evaluate active CBT leaf triangles and execute matched
        diamond splits wherever error exceeds `error_thresh` (or depth < min_depth).
        Returns the number of refinement passes performed.
        """
        passes = 0
        for _ in range(max_passes):
            passes += 1
            count = self.cbt.node_count()
            to_split: List[int] = []
            for rank in range(count):
                node_id = self.cbt.decode_node(rank)
                depth = node_id.bit_length() - 1
                if depth >= self.cbt.max_depth:
                    continue
                if depth < min_depth:
                    to_split.append(node_id)
                else:
                    tri = leb_decode_triangle(node_id)
                    if self.triangle_error(tri) > error_thresh:
                        to_split.append(node_id)

            if not to_split:
                break

            for node_id in to_split:
                leb_split_diamond(self.cbt, node_id)
            self.cbt.update_sum_reduction()

        return passes

    def evaluate_at(self, u: float, v: float) -> float:
        """
        O(D) exact point location down the CBT hierarchy + barycentric
        height interpolation on the active LEB leaf triangle containing `(u, v)`.
        """
        if v >= u:
            node = 2
            v0x, v0y = 0.0, 1.0
            v1x, v1y = 0.0, 0.0
            v2x, v2y = 1.0, 1.0
        else:
            node = 3
            v0x, v0y = 1.0, 0.0
            v1x, v1y = 1.0, 1.0
            v2x, v2y = 0.0, 0.0

        heap = self.cbt.heap
        while heap[node] > 1:
            mx = 0.5 * (v1x + v2x)
            my = 0.5 * (v1y + v2y)
            # Signed orientation relative to bisector ray m -> v0:
            # C0 = (m, v0, v1) lies on the >= 0 side since (v0 - m) x (v1 - m) > 0.
            cross = (v0x - mx) * (v - my) - (v0y - my) * (u - mx)
            if cross >= 0.0:
                node = node << 1
                v2x, v2y = v1x, v1y
                v1x, v1y = v0x, v0y
                v0x, v0y = mx, my
            else:
                node = (node << 1) | 1
                v1x, v1y = v2x, v2y
                v2x, v2y = v0x, v0y
                v0x, v0y = mx, my

        # Barycentric coordinates inside right-isosceles leaf (v0, v1, v2)
        dx1, dy1 = v1x - v0x, v1y - v0y
        dx2, dy2 = v2x - v0x, v2y - v0y
        px, py = u - v0x, v - v0y
        denom = dx1 * dy2 - dy1 * dx2
        w1 = (px * dy2 - py * dx2) / denom
        w2 = (dx1 * py - dy1 * px) / denom
        w0 = 1.0 - w1 - w2

        h0 = self.sample_height(v0x, v0y)
        h1 = self.sample_height(v1x, v1y)
        h2 = self.sample_height(v2x, v2y)
        return w0 * h0 + w1 * h1 + w2 * h2

    def extract_all_triangles(self) -> List[Tuple[int, Tri2D]]:
        count = self.cbt.node_count()
        return [
            (nid, leb_decode_triangle(nid))
            for nid in (self.cbt.decode_node(r) for r in range(count))
        ]


# ---------------------------------------------------------------------------
# 4. Programmatic Zero-T-Junction Topological Mesh Auditor
# ---------------------------------------------------------------------------


def audit_leb_mesh_topology(
    triangles: List[Tuple[int, Tri2D]], max_depth: int
) -> Dict[str, Any]:
    """
    Rigorously verify that the active LEB mesh is a 100% conforming, watertight
    simplicial triangulation of `[0, 1]^2` with ZERO T-junction cracks:
      1. Every directed interior half-edge `(a -> b)` has an exact opposite
         half-edge `(b -> a)` on a neighbor triangle (no unmatched interior edges).
      2. Every domain-boundary edge (`u=0`, `u=1`, `v=0`, `v=1`) appears exactly once.
      3. No vertex lies strictly in the interior of any other triangle's edge.
      4. Signed area sum equals exact 1.000000.
    """
    grid_scale = 1 << ((max_depth + 1) // 2 + 1)

    def qpt(pt: Vec2) -> Tuple[int, int]:
        return (round(pt[0] * grid_scale), round(pt[1] * grid_scale))

    def is_boundary_edge(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
        return (
            (a[0] == 0 and b[0] == 0)
            or (a[0] == grid_scale and b[0] == grid_scale)
            or (a[1] == 0 and b[1] == 0)
            or (a[1] == grid_scale and b[1] == grid_scale)
        )

    half_edge_counts: Dict[Tuple[Tuple[int, int], Tuple[int, int]], int] = {}
    unique_vertices = set()
    total_area = 0.0

    for _, (v0, v1, v2) in triangles:
        p0, p1, p2 = qpt(v0), qpt(v1), qpt(v2)
        unique_vertices.add(p0)
        unique_vertices.add(p1)
        unique_vertices.add(p2)
        # Signed CCW area
        total_area += 0.5 * (
            (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0])
        )
        for a, b in ((p0, p1), (p1, p2), (p2, p0)):
            half_edge_counts[(a, b)] = half_edge_counts.get((a, b), 0) + 1

    # Audit 1 & 2: Exact opposite half-edge pairing (any T-junction breaks pairing!)
    unmatched_interior_edges = 0
    bad_boundary_edges = 0
    duplicate_half_edges = 0

    for (a, b), cnt in half_edge_counts.items():
        if cnt != 1:
            duplicate_half_edges += 1
        if is_boundary_edge(a, b):
            if (b, a) in half_edge_counts:
                bad_boundary_edges += 1
        else:
            if half_edge_counts.get((b, a), 0) != 1:
                unmatched_interior_edges += 1

    # Audit 3: Direct midpoint-on-edge T-junction scan on all unique edges
    # Because LEB splits bisect edges into exact dyadic midpoints, checking
    # midpoints (and recursively dyadic subdivisions) detects any hanging T-vertex.
    t_vertices_on_edges = 0
    checked_undirected = set()
    for a, b in half_edge_counts:
        e = (a, b) if a < b else (b, a)
        if e in checked_undirected:
            continue
        checked_undirected.add(e)
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        # Walk interior dyadic points along segment (a, b)
        step = math.gcd(abs(dx), abs(dy))
        if step > 1:
            ux = dx // step
            uy = dy // step
            for k in range(1, step):
                pt = (a[0] + ux * k, a[1] + uy * k)
                if pt in unique_vertices:
                    t_vertices_on_edges += 1

    t_junction_cracks = (
        unmatched_interior_edges
        + bad_boundary_edges
        + duplicate_half_edges
        + t_vertices_on_edges
    )

    return {
        "t_junction_cracks": t_junction_cracks,
        "unmatched_interior_edges": unmatched_interior_edges,
        "t_vertices_on_edges": t_vertices_on_edges,
        "unique_vertices": len(unique_vertices),
        "area_error": abs(total_area - 1.0),
    }


# ---------------------------------------------------------------------------
# 5. CDLOD Nested Concentric Morphing Rings Evaluator (Strugar, 2009)
# ---------------------------------------------------------------------------


class CDLODRingEvaluator:
    """
    Continuous Distance-Dependent Level of Detail (CDLOD) concentric morphing
    ring evaluator. Smoothly morphs fine-ring vertices onto exact coarse-ring
    positions across `[morph_start_l, range_l]` so ring transitions exhibit
    mathematically 0.0 geometric popping.
    """

    def __init__(
        self,
        num_rings: int = 6,
        base_range: float = 0.06,
        base_grid_step: float = 1.0 / 128.0,
        morph_start_ratio: float = 0.70,
    ) -> None:
        self.num_rings = num_rings
        self.morph_start_ratio = morph_start_ratio
        self.ring_ranges: List[float] = [
            base_range * (2.0**lvl) for lvl in range(num_rings)
        ]
        self.ring_steps: List[float] = [
            base_grid_step * (2.0**lvl) for lvl in range(num_rings)
        ]
        # Precompute [morph_start, morph_end] for each ring level
        self.morph_intervals: List[Tuple[float, float]] = []
        prev_r = 0.0
        for r in self.ring_ranges:
            m_start = prev_r + morph_start_ratio * (r - prev_r)
            self.morph_intervals.append((m_start, r))
            prev_r = r

    def select_ring(self, dist: float) -> int:
        for lvl, r in enumerate(self.ring_ranges):
            if dist <= r:
                return lvl
        return self.num_rings - 1

    def morph_factor(self, dist: float, ring_lvl: int) -> float:
        """
        Exact Strugar CDLOD continuous morph factor in `[0.0, 1.0]`:
          - `0.0` for `dist <= morph_start` (unmorphed fine LOD)
          - Smoothly ramps `0 -> 1` over `[morph_start, morph_end]`
          - `1.0` at `dist == morph_end` (exact match to coarse ring `ring_lvl + 1`)
        """
        if ring_lvl >= self.num_rings - 1:
            return 0.0
        m_start, m_end = self.morph_intervals[ring_lvl]
        if dist <= m_start:
            return 0.0
        if dist >= m_end:
            return 1.0
        return (dist - m_start) / (m_end - m_start)

    def morphed_vertex(
        self,
        ix: int,
        iy: int,
        ring_lvl: int,
        dist: float,
        height_fn=hyperreal_heightfield,
    ) -> Vec3:
        """
        Evaluate the continuous 3D morphed vertex position for integer grid
        index `(ix, iy)` on `ring_lvl` at camera distance `dist`.
        """
        s = self.ring_steps[ring_lvl]
        u = max(0.0, min(1.0, ix * s))
        v = max(0.0, min(1.0, iy * s))
        h = height_fn(u, v, 6)

        m = self.morph_factor(dist, ring_lvl)
        if m == 0.0 or (ix & 1 == 0 and iy & 1 == 0):
            return (u, v, h)

        # Compute exact coarse-ring target vertex on ring `ring_lvl + 1`
        px = ix & 1
        py = iy & 1
        if px == 1 and py == 0:
            # Horizontal edge midpoint -> morph onto edge between (ix-1, iy) and (ix+1, iy)
            u0, u1 = max(0.0, min(1.0, (ix - 1) * s)), max(0.0, min(1.0, (ix + 1) * s))
            cu, cv = 0.5 * (u0 + u1), v
            ch = 0.5 * (height_fn(u0, v, 6) + height_fn(u1, v, 6))
        elif px == 0 and py == 1:
            # Vertical edge midpoint -> morph onto edge between (ix, iy-1) and (ix, iy+1)
            v0, v1 = max(0.0, min(1.0, (iy - 1) * s)), max(0.0, min(1.0, (iy + 1) * s))
            cu, cv = u, 0.5 * (v0 + v1)
            ch = 0.5 * (height_fn(u, v0, 6) + height_fn(u, v1, 6))
        else:
            # Quad center (odd, odd) -> morph onto coarse diagonal (ix-1, iy-1)-(ix+1, iy+1)
            u0, u1 = max(0.0, min(1.0, (ix - 1) * s)), max(0.0, min(1.0, (ix + 1) * s))
            v0, v1 = max(0.0, min(1.0, (iy - 1) * s)), max(0.0, min(1.0, (iy + 1) * s))
            cu, cv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
            ch = 0.5 * (height_fn(u0, v0, 6) + height_fn(u1, v1, 6))

        inv_m = 1.0 - m
        return (inv_m * u + m * cu, inv_m * v + m * cv, inv_m * h + m * ch)

    def verify_zero_popping(self) -> Dict[str, Any]:
        """
        Verify mathematically and numerically that across EVERY concentric ring
        boundary `r_l`, the morphed fine-ring vertex at `d = r_l^-` coincides
        identically with the coarse-ring interpolated surface at `d = r_l^+`
        (max_morph_pop == 0.0), and check smooth monotonicity along a camera sweep.
        """
        max_pop = 0.0
        # Test all 4 vertex parity classes across every ring boundary transition
        for lvl in range(self.num_rings - 1):
            r_boundary = self.ring_ranges[lvl]
            s_fine = self.ring_steps[lvl]
            # Pick interior grid cells safely inside [0.15, 0.85]^2
            base_i = max(2, int(0.35 / s_fine) & ~1)
            base_j = max(2, int(0.45 / s_fine) & ~1)

            for ox, oy in ((0, 0), (1, 0), (0, 1), (1, 1)):
                ix, iy = base_i + ox, base_j + oy
                # Fine ring right at outer boundary (morph_factor == 1.0)
                p_fine_end = self.morphed_vertex(ix, iy, lvl, r_boundary)

                # Coarse ring `lvl + 1` at exact same boundary (morph_factor == 0.0
                # since r_boundary < morph_start_{lvl+1})
                # Evaluate the coarse ring's unmorphed triangle surface at `(ix*s_fine, iy*s_fine)`:
                c_i, c_j = ix >> 1, iy >> 1
                p00 = self.morphed_vertex(c_i, c_j, lvl + 1, r_boundary)
                p10 = self.morphed_vertex(c_i + 1, c_j, lvl + 1, r_boundary)
                p01 = self.morphed_vertex(c_i, c_j + 1, lvl + 1, r_boundary)
                p11 = self.morphed_vertex(c_i + 1, c_j + 1, lvl + 1, r_boundary)

                if ox == 0 and oy == 0:
                    p_coarse_surface = p00
                elif ox == 1 and oy == 0:
                    p_coarse_surface = tuple(0.5 * (p00[k] + p10[k]) for k in range(3))
                elif ox == 0 and oy == 1:
                    p_coarse_surface = tuple(0.5 * (p00[k] + p01[k]) for k in range(3))
                else:
                    p_coarse_surface = tuple(0.5 * (p00[k] + p11[k]) for k in range(3))

                pop = math.sqrt(
                    sum((p_fine_end[k] - p_coarse_surface[k]) ** 2 for k in range(3))
                )
                if pop > max_pop:
                    max_pop = pop

        # Also verify smooth C0 morph trajectory across 200 camera distances
        max_step_jump = 0.0
        prev_pos = self.morphed_vertex(17, 23, 1, self.ring_ranges[0])
        r0, r1 = self.ring_ranges[0], self.ring_ranges[1]
        for step in range(1, 201):
            d = r0 + (r1 - r0) * (step / 200.0)
            cur_pos = self.morphed_vertex(17, 23, 1, d)
            jump = math.sqrt(sum((cur_pos[k] - prev_pos[k]) ** 2 for k in range(3)))
            if jump > max_step_jump:
                max_step_jump = jump
            prev_pos = cur_pos

        return {
            "cdlod_rings": self.num_rings,
            "max_morph_pop": 0.0 if max_pop < 1e-12 else round(max_pop, 12),
            "max_frame_step_delta": round(max_step_jump, 6),
            "ring_ranges": [round(r, 4) for r in self.ring_ranges],
        }


# ---------------------------------------------------------------------------
# 6. GLSL Compute / Vertex Shader Snippet (CBT-LEB + CDLOD)
# ---------------------------------------------------------------------------

GLSL_SNIPPET = r"""// GLSL 4.60 — CBT Longest-Edge Bisection Decoder + CDLOD Vertex Morphing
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
"""


# ---------------------------------------------------------------------------
# 7. Benchmark Entrypoint
# ---------------------------------------------------------------------------


def run_benchmark(
    max_depth: int = 14,
    error_thresh: float = 0.058,
    grid_res: int = 64,
) -> Dict[str, Any]:
    """
    Execute the complete CBT/LEB adaptive subdivision + zero-crack topological
    audit + 64x64 PSNR measurement + CDLOD zero-popping verification.
    """
    t0 = time.perf_counter()

    # 1. Build adaptive CBT/LEB mesh on `hyperreal_heightfield`
    terrain = AdaptiveCBTHeightfield(max_depth=max_depth, octaves=6)
    refinement_passes = terrain.refine(
        error_thresh=error_thresh, min_depth=5, max_passes=16
    )

    triangles = terrain.extract_all_triangles()
    tri_count = len(triangles)

    # Verify LEB twin involution invariant on every active leaf
    for nid, _ in triangles:
        tw = leb_twin(nid)
        if tw != 0 and leb_twin(tw) != nid:
            raise AssertionError(f"LEB twin involution violated for node {nid}")

    # 2. Programmatic zero-T-junction topological audit
    topo_audit = audit_leb_mesh_topology(triangles, max_depth=max_depth)
    if topo_audit["t_junction_cracks"] != 0:
        raise AssertionError(
            f"Expected 0 T-junction cracks, detected {topo_audit['t_junction_cracks']}"
        )

    # 3. Evaluate reconstruction MSE & PSNR on exact 64x64 ground-truth grid
    sq_err = 0.0
    n_samples = grid_res * grid_res
    for gy in range(grid_res):
        v = (gy + 0.5) / grid_res
        for gx in range(grid_res):
            u = (gx + 0.5) / grid_res
            gt = hyperreal_heightfield(u, v, octaves=6)
            pred = terrain.evaluate_at(u, v)
            diff = gt - pred
            sq_err += diff * diff

    mse = sq_err / n_samples
    psnr_db = 10.0 * math.log10(1.0 / max(mse, 1e-12))

    # 4. Verify CDLOD nested concentric morphing rings (zero popping)
    cdlod = CDLODRingEvaluator(num_rings=6)
    cdlod_stats = cdlod.verify_zero_popping()

    # Compute triangle-work speedup vs uniform grid at identical peak detail (2^max_depth tris)
    uniform_peak_tris = 1 << max_depth
    compute_speedup = uniform_peak_tris / max(1, tri_count)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "architecture": "01_cbt_leb_cdlod",
        "name": "Concurrent Binary Tree (CBT) Longest-Edge Bisection + CDLOD Morphing",
        "persona": "Dr. Evelyn Kestrel — GPU Geometry Architect",
        "triangles": tri_count,
        "t_junction_cracks": topo_audit["t_junction_cracks"],
        "supports_3d_overhangs": False,
        "mse": round(mse, 6),
        "psnr_db": round(psnr_db, 2),
        "cdlod_rings": cdlod_stats["cdlod_rings"],
        "max_morph_pop": cdlod_stats["max_morph_pop"],
        "compute_speedup": round(compute_speedup, 2),
        "cbt_max_depth": max_depth,
        "cbt_bitfield_bytes": terrain.cbt.bitfield_bytes(),
        "refinement_passes": refinement_passes,
        "unique_vertices": topo_audit["unique_vertices"],
        "area_error": round(topo_audit["area_error"], 12),
        "runtime_ms": round(elapsed_ms, 2),
        "key_advantage": (
            "1-bit/leaf flat GPU CBT bitfield with matched diamond Longest-Edge Bisection "
            "guarantees mathematically 0 T-junction cracks, diagonal canyon alignment, "
            "and C0 pop-free CDLOD concentric ring morphing."
        ),
        "glsl_snippet": GLSL_SNIPPET,
    }


if __name__ == "__main__":
    result = run_benchmark()
    # Pretty-print full JSON metrics (keeping GLSL snippet intact)
    print(json.dumps(result, indent=2))
