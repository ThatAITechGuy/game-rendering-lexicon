#!/usr/bin/env python3
"""
Shared Multi-Scale Hyperrealism Ground-Truth Test Scene & Classic Quadtree Baseline.

Provides a deterministic, zero-dependency continuous reference scene containing all the
features that break naive recursive quadtrees:
  1. High-frequency carved basalt cracks & sharp ridge creases (multi-octave ridged fBm)
  2. Anisotropic directional hair / fern-frond / wet-streak filaments
  3. True 3D overhanging canyon arch SDF (impossible in a pure 2.5D heightfield!)
  4. High-contrast point/area light emitters & shadow occluders (for Radiance Cascades & VRS)
  5. Classic Recursive Adaptive Quadtree baseline for apples-to-apples MSE/PSNR/crack comparisons.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple


def _hash2(ix: int, iy: int) -> float:
    n = (ix * 374761393 + iy * 668265263) ^ 0x5BF03635
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / float(0xFFFFFF)


def value_noise2(x: float, y: float) -> float:
    ix, iy = math.floor(x), math.floor(y)
    fx, fy = x - ix, y - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    a = _hash2(ix, iy)
    b = _hash2(ix + 1, iy)
    c = _hash2(ix, iy + 1)
    d = _hash2(ix + 1, iy + 1)
    return (a * (1.0 - ux) + b * ux) * (1.0 - uy) + (c * (1.0 - ux) + d * ux) * uy


def fbm2(x: float, y: float, octaves: int = 8) -> float:
    v, amp = 0.0, 0.5
    px, py = x, y
    for _ in range(octaves):
        v += amp * value_noise2(px, py)
        px, py = (0.8 * px + 0.6 * py) * 2.03 + 11.3, (-0.6 * px + 0.8 * py) * 2.03 + 5.7
        amp *= 0.5
    return v


def ridged_fbm2(x: float, y: float, octaves: int = 8) -> float:
    v, amp, w = 0.0, 0.55, 1.0
    px, py = x, y
    for _ in range(octaves):
        n = 1.0 - abs(value_noise2(px, py) * 2.0 - 1.0)
        n = n * n * w
        w = max(0.2, min(1.0, n * 1.65))
        v += n * amp
        px, py = (0.8 * px + 0.6 * py) * 2.07 + 4.1, (-0.6 * px + 0.8 * py) * 2.07 + 9.2
        amp *= 0.51
    return v


def hyperreal_heightfield(u: float, v: float, octaves: int = 8) -> float:
    """
    Continuous multi-scale carved basalt + diagonal ridge + fine micro-cracks in [0, 1]^2.
    """
    # Domain warp for organic basalt flow
    wx = fbm2(u * 2.5, v * 2.5, min(4, octaves)) * 0.22
    wy = fbm2(u * 2.5 + 5.2, v * 2.5 + 1.3, min(4, octaves)) * 0.22
    ru, rv = u + wx, v + wy
    macro = ridged_fbm2(ru * 3.0, rv * 3.0, octaves)
    # Sharp diagonal canyon crack (anisotropic high-frequency discontinuity!)
    diag = abs((u - 0.5) * 0.82 - (v - 0.5) * 0.57 + 0.06 * math.sin(u * 14.0))
    crack = 1.0 - math.exp(-((diag / 0.028) ** 2))
    # Fine anisotropic micro-grooves
    grooves = 0.06 * math.sin((u * 38.0 + v * 22.0) + macro * 5.0)
    return max(0.0, min(1.0, (macro * 0.78 + 0.12 + grooves) * (0.25 + 0.75 * crack)))


def hyperreal_anisotropic_signal(u: float, v: float) -> Tuple[float, float, float]:
    """
    RGB hyperreal micro-detail signal combining sharp diagonal wet streaks, thin hair/fern
    filaments, and soft bokeh background — stresses isotropic quadtrees vs. anisotropic splats/wavelets.
    """
    h = hyperreal_heightfield(u, v, octaves=6)
    # Thin curved anisotropic filaments (like hair strands / fern fronds)
    strand = 0.0
    for k in range(5):
        cy = 0.22 + 0.14 * k + 0.07 * math.sin(u * 9.0 + k * 1.1)
        d = abs(v - cy)
        strand = max(strand, math.exp(-((d / 0.011) ** 2)))
    # Glowing wet reflection spot
    gx, gy = u - 0.72, v - 0.30
    glint = math.exp(-(gx * gx + gy * gy) * 55.0)
    r = min(1.0, 0.14 + 0.55 * h + 0.45 * strand + 0.75 * glint)
    g = min(1.0, 0.18 + 0.48 * h + 0.52 * strand + 0.62 * glint)
    b = min(1.0, 0.26 + 0.42 * h + 0.65 * strand + 0.35 * glint)
    return (r, g, b)


def overhanging_arch_sdf(x: float, y: float, z: float) -> float:
    """
    True 3D overhanging canyon arch + carved cave SDF in [-1, 1]^3.
    Negative inside solid rock, positive in air. IMPOSSIBLE to represent with a 2.5D heightfield!
    """
    # Ground terrain base
    h = -0.35 + 0.22 * math.sin(x * 3.1) * math.cos(z * 2.7) + 0.08 * math.sin(x * 11.0 + z * 9.0)
    ground = y - h
    # True 3D stone arch bridging overhead with empty air underneath!
    ax, ay, az = x, y - 0.10, z
    ring_r = math.sqrt(ax * ax + ay * ay)
    torus = math.sqrt((ring_r - 0.52) ** 2 + (az * 1.35) ** 2) - 0.16
    # Carve rough basalt displacement onto the arch
    disp = 0.025 * math.sin(x * 18.0) * math.cos(y * 18.0) * math.sin(z * 16.0)
    arch = torus + disp
    # Smooth union of ground and arch
    k = 0.08
    h_s = max(0.0, min(1.0, 0.5 + 0.5 * (arch - ground) / k))
    solid = ground * h_s + arch * (1.0 - h_s) - k * h_s * (1.0 - h_s)
    # Carve a recessed cave hollow inside the cliff wall
    cave = math.sqrt((x + 0.42) ** 2 + (y + 0.18) ** 2 + (z - 0.12) ** 2) - 0.24
    return max(solid, -cave)


def baseline_recursive_quadtree(
    grid_res: int = 64,
    max_depth: int = 5,
    error_thresh: float = 0.022,
) -> Dict[str, Any]:
    """
    Classic Recursive Adaptive Quadtree baseline (with T-junction crack counting)
    used as the reference benchmark against all 8 modern architectures.
    """
    leaves: List[Tuple[float, float, float, int]] = []  # (x0, y0, size, depth)

    def subdivide(x0: float, y0: float, size: float, depth: int):
        # Sample 4 corners + center + 4 edge midpoints to estimate local error
        c = hyperreal_heightfield(x0 + size * 0.5, y0 + size * 0.5, octaves=6)
        corners = [
            hyperreal_heightfield(x0, y0, 6),
            hyperreal_heightfield(x0 + size, y0, 6),
            hyperreal_heightfield(x0, y0 + size, 6),
            hyperreal_heightfield(x0 + size, y0 + size, 6),
        ]
        bilin_center = sum(corners) * 0.25
        err = abs(c - bilin_center)
        for mx, my in ((0.5, 0.0), (0.5, 1.0), (0.0, 0.5), (1.0, 0.5)):
            mval = hyperreal_heightfield(x0 + size * mx, y0 + size * my, 6)
            err = max(err, abs(mval - bilin_center))
        if depth < max_depth and err > error_thresh:
            h = size * 0.5
            subdivide(x0, y0, h, depth + 1)
            subdivide(x0 + h, y0, h, depth + 1)
            subdivide(x0, y0 + h, h, depth + 1)
            subdivide(x0 + h, y0 + h, h, depth + 1)
        else:
            leaves.append((x0, y0, size, depth))

    subdivide(0.0, 0.0, 1.0, 0)

    # Count T-junction depth mismatches between adjacent leaves!
    t_junctions = 0
    for i, (x0, y0, s0, d0) in enumerate(leaves):
        for j in range(i + 1, len(leaves)):
            x1, y1, s1, d1 = leaves[j]
            if d0 == d1:
                continue
            # Check shared vertical or horizontal edge overlap
            touch_x = abs((x0 + s0) - x1) < 1e-6 or abs((x1 + s1) - x0) < 1e-6
            ov_y = min(y0 + s0, y1 + s1) - max(y0, y1) > 1e-6
            touch_y = abs((y0 + s0) - y1) < 1e-6 or abs((y1 + s1) - y0) < 1e-6
            ov_x = min(x0 + s0, x1 + s1) - max(x0, x1) > 1e-6
            if (touch_x and ov_y) or (touch_y and ov_x):
                t_junctions += 1

    # Evaluate bilinear reconstruction MSE & PSNR on a dense grid
    sq_err = 0.0
    n_samples = grid_res * grid_res
    for gy in range(grid_res):
        v = (gy + 0.5) / grid_res
        for gx in range(grid_res):
            u = (gx + 0.5) / grid_res
            gt = hyperreal_heightfield(u, v, octaves=6)
            # Find containing leaf
            pred = 0.0
            for x0, y0, s, _ in leaves:
                if x0 <= u <= x0 + s + 1e-9 and y0 <= v <= y0 + s + 1e-9:
                    lu = max(0.0, min(1.0, (u - x0) / s))
                    lv = max(0.0, min(1.0, (v - y0) / s))
                    h00 = hyperreal_heightfield(x0, y0, 6)
                    h10 = hyperreal_heightfield(x0 + s, y0, 6)
                    h01 = hyperreal_heightfield(x0, y0 + s, 6)
                    h11 = hyperreal_heightfield(x0 + s, y0 + s, 6)
                    pred = (h00 * (1 - lu) + h10 * lu) * (1 - lv) + (h01 * (1 - lu) + h11 * lu) * lv
                    break
            diff = gt - pred
            sq_err += diff * diff

    mse = sq_err / n_samples
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-12))
    return {
        "architecture": "00_baseline_recursive_quadtree",
        "name": "Classic Recursive Adaptive Quadtree (Baseline)",
        "leaf_nodes": len(leaves),
        "triangles": len(leaves) * 2,
        "t_junction_cracks": t_junctions,
        "supports_3d_overhangs": False,
        "mse": round(mse, 6),
        "psnr_db": round(psnr, 2),
        "max_depth": max(d for _, _, _, d in leaves),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(baseline_recursive_quadtree(), indent=2))
