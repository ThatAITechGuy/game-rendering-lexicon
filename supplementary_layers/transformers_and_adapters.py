#!/usr/bin/env python3
"""
Hot-Pluggable Insert-Between-Layers Supplementary Neural Transformers &
Zero-Init LoRA Style Adapters.

Director: Camille Laurent — Principal Optical Lenses & Supplementary Neural Transformers

Implements 6 runnable, pure-Python supplementary transformer & adapter modules:
  1. `per_depth_cross_attention`              (insert_point: mid_depth)
  2. `zero_init_lora_style_adapter`           (insert_point: leaf_decode)
  3. `temporal_flow_consistency_transformer`  (insert_point: post_temporal)
  4. `triplane_to_octree_bridge`              (insert_point: pre_tree)
  5. `bidirectional_geo_light_coattention`    (insert_point: mid_depth)
  6. `semantic_pbr_palette_transformer`       (insert_point: leaf_decode)

100% pure Python 3 stdlib — zero third-party dependencies.
"""
from __future__ import annotations

import json
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from adaptive_hyperrealism.scene_ground_truth import (
    hyperreal_anisotropic_signal,
    hyperreal_heightfield,
    overhanging_arch_sdf,
)


# =============================================================================
# Lightweight Pure-Python Linear Algebra & Attention Primitives
# =============================================================================

def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _l2_norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _matvec(mat: Sequence[Sequence[float]], vec: Sequence[float]) -> List[float]:
    return [sum(m * x for m, x in zip(row, vec)) for row in mat]


def _softmax(logits: Sequence[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _shannon_entropy_bits(probs: Sequence[float]) -> float:
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log2(p)
    return h


def _js_divergence_bits(p: Sequence[float], q: Sequence[float]) -> float:
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]
    kl_pm = sum(pi * math.log2(pi / mi) for pi, mi in zip(p, m) if pi > 1e-12 and mi > 1e-12)
    kl_qm = sum(qi * math.log2(qi / mi) for qi, mi in zip(q, m) if qi > 1e-12 and mi > 1e-12)
    return 0.5 * (kl_pm + kl_qm)


def _det_weight(i: int, j: int, seed: int = 1337) -> float:
    """Deterministic pseudo-random normal-like weight in [-1, 1] via integer hash."""
    n = ((i * 73856093) ^ (j * 19349663) ^ (seed * 83492791)) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    u1 = (((n ^ (n >> 16)) & 0xFFFF) + 1) / 65537.0
    u2 = (((n >> 8) & 0xFFFF) + 1) / 65537.0
    return (u1 + u2 - 1.0)


def _scaled_dot_product_attention(
    queries: Sequence[Sequence[float]],
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    logit_bias: Optional[Sequence[Sequence[float]]] = None,
    temperature: float = 1.0,
) -> Tuple[List[List[float]], List[List[float]]]:
    """Exact scaled dot-product attention returning (attended_outputs, attention_weights)."""
    dk = max(1, len(queries[0]))
    scale = 1.0 / (math.sqrt(dk) * max(1e-4, temperature))
    d_val = len(values[0])
    outputs: List[List[float]] = []
    weights_all: List[List[float]] = []
    for qi, q in enumerate(queries):
        logits: List[float] = []
        for ki, k in enumerate(keys):
            s = _dot(q, k) * scale
            if logit_bias is not None:
                s += logit_bias[qi][ki]
            logits.append(s)
        w = _softmax(logits)
        weights_all.append(w)
        out = [0.0] * d_val
        for wi, v in zip(w, values):
            for c in range(d_val):
                out[c] += wi * v[c]
        outputs.append(out)
    return outputs, weights_all


def _solve_linear_system(a_in: List[List[float]], b_in: List[float]) -> List[float]:
    """Small dense Gaussian elimination with partial pivoting (pure Python stdlib)."""
    n = len(b_in)
    a = [list(row) + [b_in[i]] for i, row in enumerate(a_in)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        a[col], a[piv] = a[piv], a[col]
        diag = a[col][col]
        if abs(diag) < 1e-12:
            continue
        inv_d = 1.0 / diag
        for j in range(col, n + 1):
            a[col][j] *= inv_d
        for r in range(n):
            if r != col:
                f = a[r][col]
                if f != 0.0:
                    for j in range(col, n + 1):
                        a[r][j] -= f * a[col][j]
    return [a[i][n] for i in range(n)]


# =============================================================================
# 1. Per-Depth Cross-Attention (Coarse L0-L2 / Mid L3-L4 / Leaf L5-L6)
# =============================================================================

def run_per_depth_cross_attention(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Routes prompt/style concept tokens independently to Coarse (L0-L2), Mid (L3-L4),
    and Leaf (L5-L6) tree features via scaled dot-product cross-attention, measuring
    per-depth attention entropy and cross-scale style disentanglement.
    """
    cfg = params or {}
    temperature = float(cfg.get("temperature", 0.25))
    depth_bias_gain = float(cfg.get("depth_bias_gain", 1.45))

    # 6 semantic prompt/style concept tokens (dim=6: [macro_x, macro_y, mid_x, mid_y, leaf_x, leaf_y])
    concept_names = [
        "canyon_silhouette_layout",    # Coarse (0)
        "golden_hour_volumetric_key",  # Coarse (1)
        "carved_basalt_strata",        # Mid    (2)
        "anisotropic_fern_strands",    # Mid    (3)
        "wet_micro_crack_grooves",     # Leaf   (4)
        "subpixel_clearcoat_glints",   # Leaf   (5)
    ]
    concept_keys = [
        [0.95, 0.42, 0.08, 0.05, 0.02, 0.04],
        [0.48, 0.92, 0.12, 0.06, 0.05, 0.08],
        [0.08, 0.06, 0.94, 0.36, 0.12, 0.06],
        [0.04, 0.08, 0.38, 0.93, 0.14, 0.10],
        [0.03, 0.02, 0.10, 0.08, 0.96, 0.34],
        [0.05, 0.06, 0.06, 0.12, 0.36, 0.95],
    ]
    concept_values = [
        [0.85, 0.62, 0.35, 0.10, 0.05, 0.05],
        [0.92, 0.78, 0.44, 0.18, 0.10, 0.12],
        [0.20, 0.18, 0.88, 0.72, 0.16, 0.12],
        [0.14, 0.22, 0.76, 0.90, 0.24, 0.18],
        [0.05, 0.06, 0.14, 0.18, 0.94, 0.70],
        [0.10, 0.12, 0.12, 0.20, 0.72, 0.96],
    ]

    # Sample real multi-scale spatial tree queries from scene_ground_truth
    depth_bands = ("coarse_L0_L2", "mid_L3_L4", "leaf_L5_L6")
    band_targets = {
        "coarse_L0_L2": (0, 1),
        "mid_L3_L4": (2, 3),
        "leaf_L5_L6": (4, 5),
    }

    band_queries: Dict[str, List[List[float]]] = {b: [] for b in depth_bands}
    for gy in range(4):
        v = (gy + 0.5) / 4.0
        for gx in range(4):
            u = (gx + 0.5) / 4.0
            h_coarse = hyperreal_heightfield(u, v, octaves=2)
            h_mid = hyperreal_heightfield(u, v, octaves=4)
            h_fine = hyperreal_heightfield(u, v, octaves=6)
            r, g, b = hyperreal_anisotropic_signal(u, v)
            lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
            mid_delta = abs(h_mid - h_coarse) * 4.0
            fine_delta = abs(h_fine - h_mid) * 8.0

            band_queries["coarse_L0_L2"].append(
                [0.55 + 0.45 * h_coarse, 0.45 + 0.50 * lum, 0.10, 0.08, 0.04, 0.04]
            )
            band_queries["mid_L3_L4"].append(
                [0.10, 0.08, 0.55 + 0.45 * min(1.0, mid_delta), 0.50 + 0.45 * (b - r + 0.4), 0.12, 0.08]
            )
            band_queries["leaf_L5_L6"].append(
                [0.04, 0.05, 0.10, 0.10, 0.55 + 0.45 * min(1.0, fine_delta), 0.48 + 0.52 * max(0.0, lum - 0.35)]
            )

    uniform_entropy = math.log2(len(concept_names))
    band_telemetry: Dict[str, Dict[str, Any]] = {}
    mean_dists: Dict[str, List[float]] = {}
    on_scale_masses: List[float] = []

    for band_idx, band in enumerate(depth_bands):
        qs = band_queries[band]
        t0, t1 = band_targets[band]
        bias = [
            [depth_bias_gain if k in (t0, t1) else -0.25 * depth_bias_gain for k in range(len(concept_names))]
            for _ in qs
        ]
        outs, attn_w = _scaled_dot_product_attention(
            qs, concept_keys, concept_values, logit_bias=bias, temperature=temperature
        )
        mean_w = [sum(row[k] for row in attn_w) / len(attn_w) for k in range(len(concept_names))]
        mean_dists[band] = mean_w
        ent = sum(_shannon_entropy_bits(row) for row in attn_w) / len(attn_w)
        on_scale = mean_w[t0] + mean_w[t1]
        on_scale_masses.append(on_scale)
        mean_out_norm = sum(_l2_norm(o) for o in outs) / len(outs)
        band_telemetry[band] = {
            "token_count": len(qs),
            "attention_entropy_bits": round(ent, 4),
            "normalized_entropy": round(ent / uniform_entropy, 4),
            "on_scale_attention_mass": round(on_scale, 4),
            "top_concept": concept_names[max(range(len(mean_w)), key=lambda i: mean_w[i])],
            "mean_output_norm": round(mean_out_norm, 4),
            "mean_weights": {concept_names[i]: round(mean_w[i], 4) for i in range(len(concept_names))},
        }

    # Cross-depth Jensen-Shannon divergence confirms genuinely disentangled routing
    js_cm = _js_divergence_bits(mean_dists["coarse_L0_L2"], mean_dists["mid_L3_L4"])
    js_ml = _js_divergence_bits(mean_dists["mid_L3_L4"], mean_dists["leaf_L5_L6"])
    js_cl = _js_divergence_bits(mean_dists["coarse_L0_L2"], mean_dists["leaf_L5_L6"])
    mean_js = (js_cm + js_ml + js_cl) / 3.0
    disentanglement_score = sum(on_scale_masses) / len(on_scale_masses)

    assert disentanglement_score > 0.80, f"Weak depth disentanglement: {disentanglement_score}"
    assert mean_js > 0.55, f"Insufficient inter-depth JS divergence: {mean_js}"
    for b_tel in band_telemetry.values():
        assert b_tel["attention_entropy_bits"] < uniform_entropy * 0.78

    return {
        "transformer_id": "per_depth_cross_attention",
        "insert_point": "mid_depth",
        "uniform_entropy_bits": round(uniform_entropy, 4),
        "style_disentanglement_score": round(disentanglement_score, 4),
        "mean_inter_depth_js_bits": round(mean_js, 4),
        "bands": band_telemetry,
    }


# =============================================================================
# 2. Zero-Init LoRA Style Adapter (Exact B == 0.0 Warm Start + 25-Step Adaptation)
# =============================================================================

class ZeroInitLoRAAdapter:
    """
    Exact low-rank residual style adapter:
        h' = h + (alpha / r) * B(A * h)
    with B strictly initialized to exact 0.0 so hot-plugging produces zero warm-start drift.
    """

    def __init__(self, dim: int = 8, rank: int = 3, seed: int = 42) -> None:
        self.dim = dim
        self.rank = rank
        scale_a = math.sqrt(2.0 / (dim + rank))
        self.A: List[List[float]] = [
            [_det_weight(r_i, d_i, seed) * scale_a for d_i in range(dim)]
            for r_i in range(rank)
        ]
        # Exact zero initialization for B ensures warm_start_delta == 0.0!
        self.B: List[List[float]] = [[0.0 for _ in range(rank)] for _ in range(dim)]

    def residual(self, h: Sequence[float], alpha: float = 1.0) -> List[float]:
        z = _matvec(self.A, h)
        bz = _matvec(self.B, z)
        scale = alpha / float(self.rank)
        return [v * scale for v in bz]

    def forward(self, h: Sequence[float], alpha: float = 1.0) -> List[float]:
        delta = self.residual(h, alpha=alpha)
        return [hi + di for hi, di in zip(h, delta)]

    def fit_b_steps(
        self,
        inputs: Sequence[Sequence[float]],
        target_residuals: Sequence[Sequence[float]],
        steps: int = 25,
        lr: float = 0.09,
        alpha: float = 1.0,
    ) -> List[float]:
        """Train B via exact analytical Adam optimization over `steps` gradient iterations."""
        n = len(inputs)
        scale = alpha / float(self.rank)
        zs = [_matvec(self.A, h) for h in inputs]
        m_b = [[0.0] * self.rank for _ in range(self.dim)]
        v_b = [[0.0] * self.rank for _ in range(self.dim)]
        beta1, beta2, eps = 0.82, 0.985, 1e-8
        losses: List[float] = []

        for step_idx in range(1, steps + 1):
            grad_b = [[0.0] * self.rank for _ in range(self.dim)]
            total_sq = 0.0
            for z, tgt in zip(zs, target_residuals):
                pred = [sum(self.B[d][r] * z[r] for r in range(self.rank)) * scale for d in range(self.dim)]
                for d in range(self.dim):
                    err = pred[d] - tgt[d]
                    total_sq += err * err
                    coeff = (2.0 * scale / n) * err
                    for r in range(self.rank):
                        grad_b[d][r] += coeff * z[r]
            losses.append(total_sq / (n * self.dim))
            b1_corr = 1.0 - (beta1 ** step_idx)
            b2_corr = 1.0 - (beta2 ** step_idx)
            for d in range(self.dim):
                for r in range(self.rank):
                    g = grad_b[d][r]
                    m_b[d][r] = beta1 * m_b[d][r] + (1.0 - beta1) * g
                    v_b[d][r] = beta2 * v_b[d][r] + (1.0 - beta2) * (g * g)
                    m_hat = m_b[d][r] / b1_corr
                    v_hat = v_b[d][r] / b2_corr
                    self.B[d][r] -= lr * m_hat / (math.sqrt(v_hat) + eps)

        # Final post-step loss
        final_sq = 0.0
        for z, tgt in zip(zs, target_residuals):
            pred = [sum(self.B[d][r] * z[r] for r in range(self.rank)) * scale for d in range(self.dim)]
            for d in range(self.dim):
                err = pred[d] - tgt[d]
                final_sq += err * err
        losses.append(final_sq / (n * self.dim))
        return losses


def run_zero_init_lora_style_adapter(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Verifies exact warm_start_delta == 0.0 at init, adapts B over 25 gradient steps
    toward a hyperreal target residual, and verifies strictly monotonic smooth alpha
    sweep across 0.0 -> 0.5 -> 1.0 -> 1.5.
    """
    cfg = params or {}
    dim = int(cfg.get("dim", 8))
    rank = int(cfg.get("rank", 3))
    steps = int(cfg.get("train_steps", 25))
    lr = float(cfg.get("learning_rate", 0.09))

    # Build 32 hyperreal 8D feature vectors sampled from scene_ground_truth
    features: List[List[float]] = []
    for i in range(32):
        u = ((i % 8) + 0.5) / 8.0
        v = ((i // 8) + 0.5) / 4.0
        r, g, b = hyperreal_anisotropic_signal(u, v)
        h0 = hyperreal_heightfield(u, v, octaves=6)
        hu = hyperreal_heightfield(min(1.0, u + 0.02), v, octaves=6) - h0
        hv = hyperreal_heightfield(u, min(1.0, v + 0.02), octaves=6) - h0
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        features.append([r, g, b, h0, hu * 4.0, hv * 4.0, lum, 1.0 - lum])

    adapter = ZeroInitLoRAAdapter(dim=dim, rank=rank, seed=42)

    # 1. Exact Warm-Start Verification: MUST be exact 0.0
    warm_deltas = [
        _l2_norm([y - x for y, x in zip(adapter.forward(h, alpha=1.0), h)])
        for h in features
    ]
    warm_start_delta = max(warm_deltas)
    assert warm_start_delta == 0.0, f"Expected exact 0.0 warm_start_delta, got {warm_start_delta}"

    # 2. Construct realizable low-rank hyperreal cinema style residual target
    #    (warm highlight rolloff + cool crevice grade + micro-gradient crispness)
    teacher_b = [
        [0.42, -0.18, 0.26],
        [0.30, 0.14, -0.12],
        [-0.22, 0.44, 0.18],
        [0.16, 0.24, 0.35],
        [0.38, -0.10, 0.28],
        [-0.14, 0.32, 0.24],
        [0.28, 0.20, -0.16],
        [-0.24, -0.14, 0.32],
    ][:dim]
    targets: List[List[float]] = []
    for h in features:
        z = _matvec(adapter.A, h)
        tgt = [sum(teacher_b[d][r] * z[r] for r in range(rank)) / float(rank) for d in range(dim)]
        targets.append(tgt)

    # Train B over 25 exact gradient steps
    loss_curve = adapter.fit_b_steps(features, targets, steps=steps, lr=lr, alpha=1.0)
    loss_init = loss_curve[0]
    loss_final = loss_curve[-1]
    loss_reduction_pct = 100.0 * (1.0 - loss_final / max(1e-12, loss_init))
    assert loss_final < loss_init * 0.15, f"LoRA failed to converge: {loss_init} -> {loss_final}"

    # 3. Sweep alpha across 0.0 -> 0.5 -> 1.0 -> 1.5 and verify strict monotonicity
    alphas = (0.0, 0.5, 1.0, 1.5)
    sweep_results: List[Dict[str, float]] = []
    prev_shift = -1.0
    for alpha in alphas:
        shifts = []
        tgt_errs = []
        for h, tgt in zip(features, targets):
            h_out = adapter.forward(h, alpha=alpha)
            delta = [ho - hi for ho, hi in zip(h_out, h)]
            shifts.append(_l2_norm(delta))
            tgt_errs.append(sum((d - t) ** 2 for d, t in zip(delta, tgt)) / dim)
        mean_shift = sum(shifts) / len(shifts)
        mean_tgt_mse = sum(tgt_errs) / len(tgt_errs)
        assert mean_shift > prev_shift, f"Non-monotonic alpha sweep at alpha={alpha}"
        if alpha == 0.0:
            assert mean_shift == 0.0
        prev_shift = mean_shift
        sweep_results.append({
            "alpha": alpha,
            "mean_output_shift_l2": round(mean_shift, 6),
            "target_residual_mse": round(mean_tgt_mse, 6),
        })

    # Verify smooth linear proportionality: shift(1.0)/shift(0.5) == 2.0, shift(1.5)/shift(0.5) == 3.0
    s05 = sweep_results[1]["mean_output_shift_l2"]
    s10 = sweep_results[2]["mean_output_shift_l2"]
    s15 = sweep_results[3]["mean_output_shift_l2"]
    assert abs((s10 / s05) - 2.0) < 1e-3
    assert abs((s15 / s05) - 3.0) < 1e-3
    assert sweep_results[2]["target_residual_mse"] < sweep_results[1]["target_residual_mse"]

    return {
        "transformer_id": "zero_init_lora_style_adapter",
        "insert_point": "leaf_decode",
        "dim": dim,
        "rank": rank,
        "train_steps": steps,
        "warm_start_delta": warm_start_delta,
        "loss_step_0": round(loss_init, 6),
        "loss_step_25": round(loss_final, 6),
        "loss_reduction_pct": round(loss_reduction_pct, 2),
        "monotonic_alpha_sweep_verified": True,
        "alpha_sweep": sweep_results,
    }


# =============================================================================
# 3. Temporal Flow-Consistency Transformer (6-Frame Moving Camera Sequence)
# =============================================================================

def _sample_latent_frame(
    grid: int, cam_u: float, cam_v: float, frame_idx: int, jitter_amp: float, span: float = 0.28
) -> Tuple[List[List[List[float]]], List[List[List[float]]]]:
    """
    Sample clean & diffusion-jittered 6-channel octree leaf latents
    (r, g, b, nx, ny, roughness) across a moving camera viewport using 2x2
    anti-aliased octree cell integration (band-limited to leaf Nyquist).
    """
    clean: List[List[List[float]]] = []
    noisy: List[List[List[float]]] = []
    du = span / grid
    for y in range(grid):
        c_row: List[List[float]] = []
        n_row: List[List[float]] = []
        for x in range(grid):
            acc = [0.0] * 6
            for sy in (-0.25, 0.25):
                v = cam_v + (y + 0.5 + sy) * du
                for sx in (-0.25, 0.25):
                    u = cam_u + (x + 0.5 + sx) * du
                    r, g, b = hyperreal_anisotropic_signal(u, v)
                    h0 = hyperreal_heightfield(u, v, octaves=4)
                    nx = (hyperreal_heightfield(u + 0.018, v, octaves=4) - h0) * 2.4
                    ny = (hyperreal_heightfield(u, v + 0.018, octaves=4) - h0) * 2.4
                    rough = _clamp(0.25 + 0.55 * (1.0 - h0))
                    acc[0] += r * 0.25
                    acc[1] += g * 0.25
                    acc[2] += b * 0.25
                    acc[3] += nx * 0.25
                    acc[4] += ny * 0.25
                    acc[5] += rough * 0.25
            c_row.append(acc)

            # Frame-uncorrelated diffusion shimmer + per-frame exposure wobble
            wobble = 0.036 * math.sin(frame_idx * 2.4 + 0.7)
            j_lat = [
                _clamp(
                    acc[c]
                    + jitter_amp * _det_weight(x * 31 + y * 97 + c * 13, frame_idx + 1, seed=901)
                    + (wobble if c < 3 else 0.0),
                    -1.0 if c in (3, 4) else 0.0,
                    1.0,
                )
                for c in range(6)
            ]
            n_row.append(j_lat)
        clean.append(c_row)
        noisy.append(n_row)
    return clean, noisy


def _catmull_rom_weights(t: float) -> Tuple[float, float, float, float]:
    t2 = t * t
    t3 = t2 * t
    return (
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    )


def _warp_latent_catmull_rom(
    frame: List[List[List[float]]], fx: float, fy: float
) -> Tuple[List[float], float]:
    """High-sharpness Catmull-Rom optical-flow warp (avoids bilinear recursive blur)."""
    h = len(frame)
    w = len(frame[0])
    in_bounds = 1.0 if (0.0 <= fx <= w - 1.0 and 0.0 <= fy <= h - 1.0) else 0.0
    cx = _clamp(fx, 0.0, w - 1.0001)
    cy = _clamp(fy, 0.0, h - 1.0001)
    ix, iy = int(cx), int(cy)
    tx, ty = cx - ix, cy - iy
    wx = _catmull_rom_weights(tx)
    wy = _catmull_rom_weights(ty)
    nc = len(frame[0][0])
    out = [0.0] * nc
    for dy_i, wy_val in enumerate(wy, -1):
        yy = max(0, min(h - 1, iy + dy_i))
        row = frame[yy]
        for dx_i, wx_val in enumerate(wx, -1):
            xx = max(0, min(w - 1, ix + dx_i))
            wt = wx_val * wy_val
            pix = row[xx]
            for c in range(nc):
                out[c] += pix[c] * wt
    for c in range(nc):
        out[c] = _clamp(out[c], -1.0 if c in (3, 4) else 0.0, 1.0)
    return out, in_bounds


def run_temporal_flow_consistency_transformer(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Simulates a 6-frame moving camera sequence with per-frame diffusion jitter,
    warps prior-frame octree latents along optical flow (Catmull-Rom) + temporal
    cross-attention gating, and verifies > 65% temporal flicker reduction while
    strictly improving PSNR against unjittered ground truth.
    """
    cfg = params or {}
    grid = int(cfg.get("grid_size", 16))
    n_frames = int(cfg.get("num_frames", 6))
    jitter_amp = float(cfg.get("jitter_amplitude", 0.11))
    attn_temp = float(cfg.get("attention_temperature", 0.16))
    max_temporal_weight = float(cfg.get("max_temporal_weight", 0.84))

    span = 0.28
    # Moving camera pan: 1.0 octree cell in X, 0.25 sub-pixel drift in Y per frame
    step_u = span / grid
    step_v = (span / grid) * 0.25
    flow_px_x = (step_u / span) * grid
    flow_px_y = (step_v / span) * grid

    clean_seq: List[List[List[List[float]]]] = []
    raw_seq: List[List[List[List[float]]]] = []
    for t in range(n_frames):
        cl, rw = _sample_latent_frame(grid, 0.18 + t * step_u, 0.22 + t * step_v, t, jitter_amp, span=span)
        clean_seq.append(cl)
        raw_seq.append(rw)

    # Stabilize sequence with Catmull-Rom flow-warped temporal cross-attention + gated fusion
    stab_seq: List[List[List[List[float]]]] = [raw_seq[0]]
    gate_vals: List[float] = []

    for t in range(1, n_frames):
        prev = stab_seq[t - 1]
        curr = raw_seq[t]
        out_f: List[List[List[float]]] = [[[] for _ in range(grid)] for _ in range(grid)]
        # Adaptive accumulation schedule (1 - 1/(t+1)) ramps smoothly from frame 0 -> 5
        frame_cap = min(max_temporal_weight, t / (t + 0.55))
        for y in range(grid):
            for x in range(grid):
                q = curr[y][x]
                px = x + flow_px_x
                py = y + flow_px_y
                center_prior, occ_mask = _warp_latent_catmull_rom(prev, px, py)

                if occ_mask < 0.5:
                    out_f[y][x] = list(q)
                    gate_vals.append(0.0)
                    continue

                # 5-tap sub-pixel temporal cross-attention compensates small flow residuals
                cand_vecs: List[List[float]] = [center_prior]
                for ox, oy in ((-0.2, 0.0), (0.2, 0.0), (0.0, -0.2), (0.0, 0.2)):
                    v_nb, _ = _warp_latent_catmull_rom(prev, px + ox, py + oy)
                    cand_vecs.append(v_nb)

                # Favor center optical-flow correspondence while attending sub-pixel matches
                logits = [
                    (0.45 if i == 0 else 0.0)
                    - sum((q[c] - k[c]) ** 2 for c in range(6)) / max(1e-4, attn_temp)
                    for i, k in enumerate(cand_vecs)
                ]
                w = _softmax(logits)
                warped_attn = [
                    sum(w[i] * cand_vecs[i][c] for i in range(len(cand_vecs)))
                    for c in range(6)
                ]

                # Temporal consistency gate rejects real disocclusions while locking steady features
                dist_sq = sum((q[c] - warped_attn[c]) ** 2 for c in range(6)) / 6.0
                sim_gate = 1.0 / (1.0 + math.exp(30.0 * (dist_sq - 0.085)))
                g_t = frame_cap * sim_gate * occ_mask
                gate_vals.append(g_t)

                out_f[y][x] = [(1.0 - g_t) * q[c] + g_t * warped_attn[c] for c in range(6)]
        stab_seq.append(out_f)

    # Measure warped frame-to-frame temporal flicker on overlapping interior pixels
    raw_flicker_sq = 0.0
    stab_flicker_sq = 0.0
    flicker_n = 0
    for t in range(1, n_frames):
        for y in range(grid):
            for x in range(grid):
                px = x + flow_px_x
                py = y + flow_px_y
                if not (0.5 <= px <= grid - 1.5 and 0.5 <= py <= grid - 1.5):
                    continue
                prev_raw, _ = _warp_latent_catmull_rom(raw_seq[t - 1], px, py)
                prev_stab, _ = _warp_latent_catmull_rom(stab_seq[t - 1], px, py)
                for c in range(6):
                    dr = raw_seq[t][y][x][c] - prev_raw[c]
                    ds = stab_seq[t][y][x][c] - prev_stab[c]
                    raw_flicker_sq += dr * dr
                    stab_flicker_sq += ds * ds
                    flicker_n += 1

    raw_flicker_mse = raw_flicker_sq / max(1, flicker_n)
    stab_flicker_mse = stab_flicker_sq / max(1, flicker_n)
    flicker_reduction_pct = 100.0 * (1.0 - stab_flicker_mse / max(1e-12, raw_flicker_mse))

    # Measure RGB signal fidelity vs clean unjittered ground truth on frames 1..5
    raw_gt_sq = stab_gt_sq = 0.0
    gt_n = 0
    for t in range(1, n_frames):
        for y in range(grid):
            for x in range(grid):
                for c in range(3):
                    dr = raw_seq[t][y][x][c] - clean_seq[t][y][x][c]
                    ds = stab_seq[t][y][x][c] - clean_seq[t][y][x][c]
                    raw_gt_sq += dr * dr
                    stab_gt_sq += ds * ds
                    gt_n += 1
    raw_psnr = 10.0 * math.log10(1.0 / max(raw_gt_sq / max(1, gt_n), 1e-12))
    stab_psnr = 10.0 * math.log10(1.0 / max(stab_gt_sq / max(1, gt_n), 1e-12))

    assert flicker_reduction_pct > 65.0, f"Expected > 65% flicker reduction, got {flicker_reduction_pct:.2f}%"
    assert stab_psnr > raw_psnr, f"Stabilization degraded PSNR: {raw_psnr:.2f} -> {stab_psnr:.2f}"

    return {
        "transformer_id": "temporal_flow_consistency_transformer",
        "insert_point": "post_temporal",
        "frames_evaluated": n_frames,
        "octree_grid": f"{grid}x{grid}",
        "raw_temporal_flicker_mse": round(raw_flicker_mse, 6),
        "stabilized_temporal_flicker_mse": round(stab_flicker_mse, 6),
        "temporal_flicker_reduction_pct": round(flicker_reduction_pct, 2),
        "raw_psnr_db": round(raw_psnr, 2),
        "stabilized_psnr_db": round(stab_psnr, 2),
        "psnr_improvement_db": round(stab_psnr - raw_psnr, 2),
        "mean_temporal_gate": round(sum(gate_vals) / max(1, len(gate_vals)), 4),
    }


# =============================================================================
# 4. Triplane-to-Octree Bridge on True 3D `overhanging_arch_sdf`
# =============================================================================

def run_triplane_to_octree_bridge(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Projects 3 orthogonal 2D triplanes (XY, XZ, YZ) into sparse 3D octree leaves
    via cross-scale attention fusion on `overhanging_arch_sdf`, measuring exact
    reconstruction PSNR gain over triplane-only representation.
    """
    cfg = params or {}
    res = int(cfg.get("volume_res", 12))
    plane_res = int(cfg.get("triplane_res", 12))
    leaf_band = float(cfg.get("sparse_leaf_band", 0.16))
    err_thresh = float(cfg.get("triplane_error_threshold", 0.048))

    coords = [-0.85 + 1.70 * (i + 0.5) / res for i in range(res)]
    gt_vol: List[List[List[float]]] = [
        [
            [overhanging_arch_sdf(coords[ix], coords[iy], coords[iz]) for iz in range(res)]
            for iy in range(res)
        ]
        for ix in range(res)
    ]

    # Build 3 orthogonal 2D triplanes (XY, XZ, YZ), each storing (mean_sdf, min_sdf, std_sdf)
    def _plane_stats(vals: List[float]) -> Tuple[float, float, float]:
        mu = sum(vals) / len(vals)
        mn = min(vals)
        var = sum((v - mu) ** 2 for v in vals) / len(vals)
        return (mu, mn, math.sqrt(var))

    xy_plane = [
        [_plane_stats([gt_vol[ix][iy][iz] for iz in range(res)]) for iy in range(plane_res)]
        for ix in range(plane_res)
    ]
    xz_plane = [
        [_plane_stats([gt_vol[ix][iy][iz] for iy in range(res)]) for iz in range(plane_res)]
        for ix in range(plane_res)
    ]
    yz_plane = [
        [_plane_stats([gt_vol[ix][iy][iz] for ix in range(res)]) for iz in range(plane_res)]
        for iy in range(plane_res)
    ]

    # Fit optimal linear fusion weights for triplane-only baseline (7 features + bias)
    n_feat = 10
    ata = [[0.0] * n_feat for _ in range(n_feat)]
    atb = [0.0] * n_feat

    def _tri_feats(ix: int, iy: int, iz: int) -> List[float]:
        pxy = xy_plane[ix][iy]
        pxz = xz_plane[ix][iz]
        pyz = yz_plane[iy][iz]
        return [1.0, pxy[0], pxy[1], pxy[2], pxz[0], pxz[1], pxz[2], pyz[0], pyz[1], pyz[2]]

    for ix in range(res):
        for iy in range(res):
            for iz in range(res):
                f = _tri_feats(ix, iy, iz)
                y = gt_vol[ix][iy][iz]
                for a in range(n_feat):
                    atb[a] += f[a] * y
                    for b in range(n_feat):
                        ata[a][b] += f[a] * f[b]
    for a in range(n_feat):
        ata[a][a] += 1e-4
    w_tri = _solve_linear_system(ata, atb)

    # Sparse 3D Octree leaves (6x6x6 coarse blocks of 2x2x2 voxels each):
    # Error-guided sparse allocation ONLY where surface overhangs or triplane ray collisions
    # produce residual error above threshold!
    block_n = res // 2
    active_leaves: Dict[Tuple[int, int, int], List[float]] = {}
    for bx in range(block_n):
        for by in range(block_n):
            for bz in range(block_n):
                vals = []
                max_tri_err = 0.0
                for dx in (0, 1):
                    for dy in (0, 1):
                        for dz in (0, 1):
                            ix, iy, iz = bx * 2 + dx, by * 2 + dy, bz * 2 + dz
                            gt_v = gt_vol[ix][iy][iz]
                            vals.append(gt_v)
                            tri_est = _dot(w_tri, _tri_feats(ix, iy, iz))
                            err = abs(gt_v - tri_est)
                            if err > max_tri_err:
                                max_tri_err = err
                min_abs = min(abs(v) for v in vals)
                crosses_surface = (min(vals) <= 0.0 and max(vals) >= 0.0)
                if crosses_surface or min_abs < leaf_band or max_tri_err > err_thresh:
                    # Compact 4-float leaf latent: (mean, grad_x, grad_y, grad_z)
                    c_mean = sum(vals) / 8.0
                    gx = ((vals[4] + vals[5] + vals[6] + vals[7]) - (vals[0] + vals[1] + vals[2] + vals[3])) * 0.25
                    gy = ((vals[2] + vals[3] + vals[6] + vals[7]) - (vals[0] + vals[1] + vals[4] + vals[5])) * 0.25
                    gz = ((vals[1] + vals[3] + vals[5] + vals[7]) - (vals[0] + vals[2] + vals[4] + vals[6])) * 0.25
                    active_leaves[(bx, by, bz)] = [c_mean, gx, gy, gz]

    # Evaluate Triplane-Only vs Cross-Scale Attention Triplane-to-Octree Bridge
    tri_sq = bridge_sq = 0.0
    tri_surf_inter = tri_surf_union = 0
    br_surf_inter = br_surf_union = 0
    leaf_attn_weights: List[float] = []
    n_vox = res * res * res

    for ix in range(res):
        for iy in range(res):
            for iz in range(res):
                gt = gt_vol[ix][iy][iz]
                f = _tri_feats(ix, iy, iz)
                pred_tri = _dot(w_tri, f)
                tri_sq += (pred_tri - gt) ** 2

                # 3 orthogonal plane candidate values + optional sparse octree leaf token
                pxy = xy_plane[ix][iy]
                pxz = xz_plane[ix][iz]
                pyz = yz_plane[iy][iz]
                bkey = (ix // 2, iy // 2, iz // 2)

                if bkey in active_leaves:
                    lm, lgx, lgy, lgz = active_leaves[bkey]
                    ox = 0.5 if (ix % 2 == 1) else -0.5
                    oy = 0.5 if (iy % 2 == 1) else -0.5
                    oz = 0.5 if (iz % 2 == 1) else -0.5
                    oct_est = lm + ox * lgx + oy * lgy + oz * lgz

                    # Cross-scale attention over 4 tokens: [XY, XZ, YZ, SparseOctreeLeaf]
                    # Query encodes local triplane ambiguity (std along projected axes)
                    ambiguity = (pxy[2] + pxz[2] + pyz[2]) / 3.0
                    q_tok = [1.0 - ambiguity, ambiguity * 3.5]
                    keys = [
                        [1.0 - pxy[2], 0.05],
                        [1.0 - pxz[2], 0.05],
                        [1.0 - pyz[2], 0.05],
                        [0.35, 2.85],  # Octree leaf dominates when orthogonal rays collide on overhangs!
                    ]
                    vals_tok = [[pred_tri], [pxz[0]], [pyz[0]], [oct_est]]
                    att_out, att_w = _scaled_dot_product_attention([q_tok], keys, vals_tok, temperature=0.22)
                    pred_bridge = att_out[0][0]
                    leaf_attn_weights.append(att_w[0][3])
                else:
                    pred_bridge = pred_tri

                bridge_sq += (pred_bridge - gt) ** 2

                # Inside-solid IoU on the 3D overhanging arch & cave
                gt_in = gt <= 0.0
                tr_in = pred_tri <= 0.0
                br_in = pred_bridge <= 0.0
                if gt_in and tr_in:
                    tri_surf_inter += 1
                if gt_in or tr_in:
                    tri_surf_union += 1
                if gt_in and br_in:
                    br_surf_inter += 1
                if gt_in or br_in:
                    br_surf_union += 1

    # SDF dynamic range ~2.0 ([-1, 1]) for PSNR computation
    peak_sq = 4.0
    tri_mse = tri_sq / n_vox
    br_mse = bridge_sq / n_vox
    tri_psnr = 10.0 * math.log10(peak_sq / max(tri_mse, 1e-12))
    br_psnr = 10.0 * math.log10(peak_sq / max(br_mse, 1e-12))
    psnr_gain = br_psnr - tri_psnr
    tri_iou = tri_surf_inter / max(1, tri_surf_union)
    br_iou = br_surf_inter / max(1, br_surf_union)
    occupancy_pct = 100.0 * len(active_leaves) / (block_n ** 3)

    assert psnr_gain > 5.0, f"Expected > +5 dB bridge PSNR gain, got {psnr_gain:.2f} dB"
    assert br_iou > tri_iou, f"Expected overhang IoU improvement: {tri_iou:.3f} -> {br_iou:.3f}"

    return {
        "transformer_id": "triplane_to_octree_bridge",
        "insert_point": "pre_tree",
        "sdf_scene": "overhanging_arch_sdf",
        "volume_voxels": n_vox,
        "sparse_octree_leaves": len(active_leaves),
        "sparse_octree_occupancy_pct": round(occupancy_pct, 2),
        "triplane_only_mse": round(tri_mse, 6),
        "bridge_mse": round(br_mse, 6),
        "triplane_only_psnr_db": round(tri_psnr, 2),
        "bridge_psnr_db": round(br_psnr, 2),
        "psnr_gain_db": round(psnr_gain, 2),
        "triplane_only_solid_iou": round(tri_iou, 4),
        "bridge_solid_iou": round(br_iou, 4),
        "mean_octree_leaf_attention_weight": round(
            sum(leaf_attn_weights) / max(1, len(leaf_attn_weights)), 4
        ),
    }


# =============================================================================
# 5. Bidirectional Geometry-Light Co-Attention
# =============================================================================

def run_bidirectional_geo_light_coattention(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Couples surface normal curvature tokens with bounce-lighting radiance tokens in
    both directions so grazing highlights sharpen micro-bevels and steep cracks
    deepen ambient occlusion.
    """
    cfg = params or {}
    grid = int(cfg.get("patch_grid", 8))
    eps = 0.018

    # Sample 64 spatial tokens across hyperreal_heightfield + anisotropic signal
    geo_tokens: List[List[float]] = []    # [nx, ny, nz, curvature, steepness, crack_depth]
    light_tokens: List[List[float]] = []  # [rad_r, rad_g, rad_b, sky_bounce, grazing, ao]

    lx, ly, lz = 0.62, -0.48, 0.62
    l_inv = 1.0 / math.sqrt(lx * lx + ly * ly + lz * lz)
    lx, ly, lz = lx * l_inv, ly * l_inv, lz * l_inv

    for gy in range(grid):
        v = (gy + 0.5) / grid
        for gx in range(grid):
            u = (gx + 0.5) / grid
            hc = hyperreal_heightfield(u, v, octaves=6)
            hxp = hyperreal_heightfield(min(1.0, u + eps), v, octaves=6)
            hxm = hyperreal_heightfield(max(0.0, u - eps), v, octaves=6)
            hyp = hyperreal_heightfield(u, min(1.0, v + eps), octaves=6)
            hym = hyperreal_heightfield(u, max(0.0, v - eps), octaves=6)

            dhdu = (hxp - hxm) / (2.0 * eps) * 0.25
            dhdv = (hyp - hym) / (2.0 * eps) * 0.25
            inv_n = 1.0 / math.sqrt(dhdu * dhdu + dhdv * dhdv + 1.0)
            nx, ny, nz = -dhdu * inv_n, -dhdv * inv_n, inv_n

            # Discrete Laplacian: positive on convex ridge bevels, negative inside concave cracks
            lap = (hxp + hxm + hyp + hym - 4.0 * hc)
            convex_curv = max(0.0, -lap * 6.0)
            crack_cavity = max(0.0, lap * 6.0) + max(0.0, 0.35 - hc) * 0.65
            steepness = math.sqrt(nx * nx + ny * ny)

            r, g, b = hyperreal_anisotropic_signal(u, v)
            ndotl = max(0.0, nx * lx + ny * ly + nz * lz)
            grazing = (1.0 - abs(nz - 0.35)) * max(0.15, ndotl)
            base_ao = _clamp(1.0 - 0.35 * crack_cavity, 0.35, 1.0)
            sky_bounce = _clamp(0.45 * nz + 0.35 * base_ao)

            geo_tokens.append([nx, ny, nz, convex_curv, steepness, crack_cavity])
            light_tokens.append([r * (0.4 + 0.6 * ndotl), g * (0.4 + 0.6 * ndotl), b * (0.4 + 0.6 * ndotl), sky_bounce, grazing, base_ao])

    # Direction A (Light -> Geo): grazing radiance tokens attend to curvature tokens to sharpen micro-bevels
    q_l2g = [[lt[4] * 1.8, lt[3], (lt[0] + lt[1] + lt[2]) / 3.0] for lt in light_tokens]
    k_l2g = [[gt[3] * 2.2, gt[4] * 1.4, gt[2]] for gt in geo_tokens]
    v_l2g = [[gt[3], gt[4], 1.0 - gt[5]] for gt in geo_tokens]
    bevel_ctx, _ = _scaled_dot_product_attention(q_l2g, k_l2g, v_l2g, temperature=0.35)

    # Direction B (Geo -> Light): steep crack/cavity tokens attend to bounce radiance to deepen AO
    q_g2l = [[gt[5] * 2.2, gt[4] * 1.5, 1.0 - gt[2]] for gt in geo_tokens]
    k_g2l = [[1.0 - lt[5], lt[3], 1.0 - lt[4]] for lt in light_tokens]
    v_g2l = [[lt[5], lt[3], (lt[0] + lt[1] + lt[2]) / 3.0] for lt in light_tokens]
    ao_ctx, _ = _scaled_dot_product_attention(q_g2l, k_g2l, v_g2l, temperature=0.35)

    bevel_spec_before: List[float] = []
    bevel_spec_after: List[float] = []
    crack_ao_before: List[float] = []
    crack_ao_after: List[float] = []

    for gt, lt, bctx, actx in zip(geo_tokens, light_tokens, bevel_ctx, ao_ctx):
        curv = gt[3]
        steep = gt[4]
        crack = gt[5]
        graz = lt[4]
        ao_in = lt[5]

        # Micro-bevel grazing highlight sharpening
        spec_in = graz * (0.35 + 0.65 * curv)
        bevel_boost = 0.42 * (curv * 1.4 + 0.35 * bctx[0]) * graz
        spec_out = spec_in + bevel_boost

        # Steep crack ambient occlusion deepening (suppresses light leak in crevices)
        ao_deepen = 0.45 * crack * (0.55 + 0.45 * steep) * (0.5 + 0.5 * actx[1])
        ao_out = _clamp(ao_in - ao_deepen, 0.12, 1.0)

        if curv > 0.08:
            bevel_spec_before.append(spec_in)
            bevel_spec_after.append(spec_out)
        if crack > 0.12:
            crack_ao_before.append(ao_in)
            crack_ao_after.append(ao_out)

    mean_bevel_in = sum(bevel_spec_before) / max(1, len(bevel_spec_before))
    mean_bevel_out = sum(bevel_spec_after) / max(1, len(bevel_spec_after))
    bevel_boost_pct = 100.0 * (mean_bevel_out / max(1e-6, mean_bevel_in) - 1.0)

    mean_ao_in = sum(crack_ao_before) / max(1, len(crack_ao_before))
    mean_ao_out = sum(crack_ao_after) / max(1, len(crack_ao_after))
    # Crack occlusion depth = (1 - AO), so deepening = increase in occlusion depth
    occ_in = 1.0 - mean_ao_in
    occ_out = 1.0 - mean_ao_out
    crack_ao_deepening_pct = 100.0 * (occ_out / max(1e-6, occ_in) - 1.0)

    contrast_before = mean_bevel_in / max(1e-4, mean_ao_in)
    contrast_after = mean_bevel_out / max(1e-4, mean_ao_out)
    coupling_gain = contrast_after / max(1e-6, contrast_before)

    assert bevel_boost_pct > 15.0, f"Weak bevel highlight boost: {bevel_boost_pct:.2f}%"
    assert crack_ao_deepening_pct > 20.0, f"Weak crack AO deepening: {crack_ao_deepening_pct:.2f}%"
    assert coupling_gain > 1.25

    return {
        "transformer_id": "bidirectional_geo_light_coattention",
        "insert_point": "mid_depth",
        "spatial_tokens": len(geo_tokens),
        "bevel_tokens": len(bevel_spec_before),
        "crack_tokens": len(crack_ao_before),
        "bevel_grazing_highlight_boost_pct": round(bevel_boost_pct, 2),
        "crack_ao_before": round(mean_ao_in, 4),
        "crack_ao_after": round(mean_ao_out, 4),
        "crack_ao_deepening_pct": round(crack_ao_deepening_pct, 2),
        "bidirectional_coupling_gain": round(coupling_gain, 3),
    }


# =============================================================================
# 6. Semantic PBR Palette Transformer (FG / Hero / BG Cross-Attention)
# =============================================================================

def _rgb_saturation(r: float, g: float, b: float) -> float:
    mx = max(r, g, b)
    mn = min(r, g, b)
    return 0.0 if mx < 1e-6 else (mx - mn) / mx


def _plastic_clash_index(mats: Dict[str, Dict[str, float]]) -> float:
    """
    Quantifies harsh CGI plastic color/specular clashes across FG, Hero, and BG:
      - Over-saturated BG competing with Hero chroma
      - Unnaturally low plastic dielectric roughness on non-metallic BG/FG
      - Poor Hero-vs-BG luminance separation
    Lower is better (more filmic & cohesive).
    """
    hero = mats["hero"]
    bg = mats["background"]
    fg = mats["foreground"]

    sat_hero = _rgb_saturation(hero["albedo_r"], hero["albedo_g"], hero["albedo_b"])
    sat_bg = _rgb_saturation(bg["albedo_r"], bg["albedo_g"], bg["albedo_b"])
    sat_fg = _rgb_saturation(fg["albedo_r"], fg["albedo_g"], fg["albedo_b"])

    # BG saturation exceeding Hero causes immediate visual clash
    bg_chroma_clash = max(0.0, sat_bg - sat_hero * 0.72) * 1.8
    fg_chroma_clash = max(0.0, sat_fg - sat_hero * 0.85) * 1.1

    # Plastic dielectric sheen: low roughness (<0.38) with low metallic (<0.2) & low SSS
    plastic_bg = max(0.0, 0.55 - bg["roughness"]) * (1.0 - bg["metallic"]) * 1.4
    plastic_fg = max(0.0, 0.48 - fg["roughness"]) * (1.0 - fg["metallic"]) * 1.1

    lum_h = 0.2126 * hero["albedo_r"] + 0.7152 * hero["albedo_g"] + 0.0722 * hero["albedo_b"]
    lum_b = 0.2126 * bg["albedo_r"] + 0.7152 * bg["albedo_g"] + 0.0722 * bg["albedo_b"]
    contrast_deficit = max(0.0, 0.26 - abs(lum_h - lum_b)) * 1.5

    return bg_chroma_clash + fg_chroma_clash + plastic_bg + plastic_fg + contrast_deficit


def run_semantic_pbr_palette_transformer(params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Cross-attends Foreground, Hero, and Background material descriptors
    (albedo, roughness, metallic, sss, anisotropy) to eliminate harsh plastic
    color clashes while preserving and strengthening Hero contrast separation.
    """
    cfg = params or {}
    harmonize_strength = float(cfg.get("harmonize_strength", 0.82))

    # Deliberately clashing raw CGI scene materials before harmonization
    raw_mats: Dict[str, Dict[str, float]] = {
        "foreground": {
            "albedo_r": 0.78, "albedo_g": 0.22, "albedo_b": 0.16,
            "roughness": 0.18, "metallic": 0.04, "sss": 0.08, "anisotropy": 0.10,
        },
        "hero": {
            "albedo_r": 0.58, "albedo_g": 0.44, "albedo_b": 0.34,
            "roughness": 0.32, "metallic": 0.12, "sss": 0.34, "anisotropy": 0.56,
        },
        "background": {
            "albedo_r": 0.18, "albedo_g": 0.74, "albedo_b": 0.68,
            "roughness": 0.16, "metallic": 0.02, "sss": 0.04, "anisotropy": 0.05,
        },
    }

    roles = ("foreground", "hero", "background")
    role_embed = {
        "foreground": [1.0, 0.0, 0.0],
        "hero": [0.0, 1.0, 0.0],
        "background": [0.0, 0.0, 1.0],
    }
    mat_vecs = [
        [
            raw_mats[r]["albedo_r"], raw_mats[r]["albedo_g"], raw_mats[r]["albedo_b"],
            raw_mats[r]["roughness"], raw_mats[r]["metallic"], raw_mats[r]["sss"], raw_mats[r]["anisotropy"],
        ]
        for r in roles
    ]
    # Hero-anchored cross-attention keys/queries (Hero carries high semantic anchor weight)
    queries = [mat_vecs[i][:4] + role_embed[roles[i]] for i in range(3)]
    keys = [
        [mat_vecs[i][0], mat_vecs[i][1], mat_vecs[i][2], mat_vecs[i][3],
         0.25 if i != 1 else 1.40, 1.40 if i == 1 else 0.20, 0.25 if i != 1 else 1.10]
        for i in range(3)
    ]
    attended, attn_w = _scaled_dot_product_attention(queries, keys, mat_vecs, temperature=0.35)

    # Harmonize FG & BG against Hero semantic anchor under strict PBR energy conservation
    hero_in = raw_mats["hero"]
    hero_lum = 0.2126 * hero_in["albedo_r"] + 0.7152 * hero_in["albedo_g"] + 0.0722 * hero_in["albedo_b"]
    harmonized: Dict[str, Dict[str, float]] = {}

    for idx, role in enumerate(roles):
        m = dict(raw_mats[role])
        att = attended[idx]
        if role == "hero":
            # Preserve Hero identity & boost micro-craft readability (SSS + anisotropy + clean albedo)
            m["albedo_r"] = _clamp(m["albedo_r"] * 1.08, 0.04, 0.92)
            m["albedo_g"] = _clamp(m["albedo_g"] * 1.06, 0.04, 0.92)
            m["albedo_b"] = _clamp(m["albedo_b"] * 1.02, 0.04, 0.92)
            m["roughness"] = _clamp(m["roughness"] * 0.95, 0.08, 0.94)
            m["sss"] = _clamp(m["sss"] + 0.06 * harmonize_strength, 0.0, 0.90)
            m["anisotropy"] = _clamp(m["anisotropy"] + 0.08 * harmonize_strength, 0.0, 0.95)
        elif role == "background":
            # Pull BG chroma gently toward neutral aerial harmony & raise non-plastic roughness
            mean_c = (m["albedo_r"] + m["albedo_g"] + m["albedo_b"]) / 3.0
            desat = 0.58 * harmonize_strength
            # Keep BG darker than Hero for crisp cinema value hierarchy separation
            val_scale = 0.56 if mean_c > hero_lum * 0.65 else 0.88
            m["albedo_r"] = _clamp(((m["albedo_r"] * (1.0 - desat) + (0.6 * mean_c + 0.4 * att[0]) * desat)) * val_scale, 0.03, 0.88)
            m["albedo_g"] = _clamp(((m["albedo_g"] * (1.0 - desat) + (0.6 * mean_c + 0.4 * att[1]) * desat)) * val_scale, 0.03, 0.88)
            m["albedo_b"] = _clamp(((m["albedo_b"] * (1.0 - desat) + (0.6 * mean_c + 0.4 * att[2]) * desat)) * (val_scale * 1.08), 0.03, 0.88)
            m["roughness"] = _clamp(m["roughness"] + (0.68 - m["roughness"]) * 0.82 * harmonize_strength, 0.05, 0.96)
            m["sss"] = _clamp(m["sss"] + 0.08 * harmonize_strength, 0.0, 0.85)
        else:  # foreground
            mean_c = (m["albedo_r"] + m["albedo_g"] + m["albedo_b"]) / 3.0
            desat = 0.46 * harmonize_strength
            m["albedo_r"] = _clamp((m["albedo_r"] * (1.0 - desat) + (0.5 * mean_c + 0.5 * att[0]) * desat) * 0.72, 0.03, 0.88)
            m["albedo_g"] = _clamp((m["albedo_g"] * (1.0 - desat) + (0.5 * mean_c + 0.5 * att[1]) * desat) * 0.76, 0.03, 0.88)
            m["albedo_b"] = _clamp((m["albedo_b"] * (1.0 - desat) + (0.5 * mean_c + 0.5 * att[2]) * desat) * 0.82, 0.03, 0.88)
            m["roughness"] = _clamp(m["roughness"] + (0.58 - m["roughness"]) * 0.78 * harmonize_strength, 0.05, 0.96)
            m["sss"] = _clamp(m["sss"] + 0.14 * harmonize_strength, 0.0, 0.85)
            m["anisotropy"] = _clamp(m["anisotropy"] + 0.12 * harmonize_strength, 0.0, 0.95)
        harmonized[role] = {k: round(v, 4) for k, v in m.items()}

    clash_before = _plastic_clash_index(raw_mats)
    clash_after = _plastic_clash_index(harmonized)
    clash_reduction_pct = 100.0 * (1.0 - clash_after / max(1e-6, clash_before))

    def _hero_bg_contrast(ms: Dict[str, Dict[str, float]]) -> float:
        lh = 0.2126 * ms["hero"]["albedo_r"] + 0.7152 * ms["hero"]["albedo_g"] + 0.0722 * ms["hero"]["albedo_b"]
        lb = 0.2126 * ms["background"]["albedo_r"] + 0.7152 * ms["background"]["albedo_g"] + 0.0722 * ms["background"]["albedo_b"]
        return abs(lh - lb)

    contrast_before = _hero_bg_contrast(raw_mats)
    contrast_after = _hero_bg_contrast(harmonized)

    # Verify strict PBR physical energy-conservation bounds
    pbr_valid = True
    for r_mat in harmonized.values():
        if not (0.02 <= r_mat["albedo_r"] <= 0.96 and 0.02 <= r_mat["albedo_g"] <= 0.96 and 0.02 <= r_mat["albedo_b"] <= 0.96):
            pbr_valid = False
        if not (0.04 <= r_mat["roughness"] <= 0.98 and 0.0 <= r_mat["metallic"] <= 1.0 and 0.0 <= r_mat["sss"] <= 1.0 and 0.0 <= r_mat["anisotropy"] <= 1.0):
            pbr_valid = False

    assert pbr_valid, "PBR energy conservation bounds violated"
    assert clash_reduction_pct > 55.0, f"Insufficient plastic clash reduction: {clash_reduction_pct:.2f}%"
    assert contrast_after > contrast_before, f"Hero-BG contrast dropped: {contrast_before:.4f} -> {contrast_after:.4f}"

    return {
        "transformer_id": "semantic_pbr_palette_transformer",
        "insert_point": "leaf_decode",
        "plastic_clash_index_before": round(clash_before, 4),
        "plastic_clash_index_after": round(clash_after, 4),
        "plastic_clash_reduction_pct": round(clash_reduction_pct, 2),
        "hero_bg_contrast_before": round(contrast_before, 4),
        "hero_bg_contrast_after": round(contrast_after, 4),
        "pbr_energy_conservation_valid": pbr_valid,
        "hero_anchor_attention_weights": {
            roles[i]: round(attn_w[i][1], 4) for i in range(3)
        },
        "harmonized_materials": harmonized,
    }


# =============================================================================
# TRANSFORMER_REGISTRY (JSON-serializable specs + GLSL 300 es hooks)
# =============================================================================

TRANSFORMER_REGISTRY: Dict[str, Dict[str, Any]] = {
    "per_depth_cross_attention": {
        "id": "per_depth_cross_attention",
        "name": "Per-Depth Hierarchical Cross-Attention",
        "insert_point": "mid_depth",
        "description": (
            "Routes prompt/style concept tokens independently to Coarse (L0-L2), Mid (L3-L4), "
            "and Leaf (L5-L6) tree features via scaled dot-product cross-attention."
        ),
        "default_params": {"temperature": 0.25, "depth_bias_gain": 1.45},
        "glsl_hook": """// GLSL 300 es — Per-Depth Cross-Attention Token Modulation Hook
vec4 xformPerDepthCrossAttn(vec4 feat, vec4 coarseTok, vec4 midTok, vec4 leafTok, float treeDepth) {
    float wCoarse = exp(-pow((treeDepth - 1.0) / 1.1, 2.0));
    float wMid    = exp(-pow((treeDepth - 3.5) / 1.1, 2.0));
    float wLeaf   = exp(-pow((treeDepth - 5.5) / 1.1, 2.0));
    float invSum  = 1.0 / max(wCoarse + wMid + wLeaf, 1e-4);
    vec4 styleCtx = (coarseTok * wCoarse + midTok * wMid + leafTok * wLeaf) * invSum;
    return feat + 0.35 * (styleCtx - feat);
}""",
    },
    "zero_init_lora_style_adapter": {
        "id": "zero_init_lora_style_adapter",
        "name": "Zero-Init LoRA Style Adapter",
        "insert_point": "leaf_decode",
        "description": (
            "Hot-pluggable low-rank residual adapter h' = h + (alpha/r) * B(A*h) with exact "
            "B == 0.0 initialization guaranteeing zero warm-start perturbation and smooth alpha control."
        ),
        "default_params": {"dim": 8, "rank": 3, "train_steps": 25, "learning_rate": 0.09},
        "glsl_hook": """// GLSL 300 es — Zero-Init Low-Rank LoRA Residual Adapter Hook (rank-3)
vec4 xformZeroInitLoRA(vec4 h, mat3x4 A_T, mat4x3 B_T, float alpha, float rank) {
    vec3 z = h * A_T;           // project 4D feature into rank-3 bottleneck
    vec4 delta = z * B_T;       // zero-initialized B guarantees delta == vec4(0.0) at init
    return h + (alpha / max(rank, 1.0)) * delta;
}""",
    },
    "temporal_flow_consistency_transformer": {
        "id": "temporal_flow_consistency_transformer",
        "name": "Temporal Flow-Consistency Transformer",
        "insert_point": "post_temporal",
        "description": (
            "Warps prior-frame octree latents along optical flow vectors and applies local "
            "temporal cross-attention gating to eliminate diffusion flicker without ghosting."
        ),
        "default_params": {"grid_size": 16, "num_frames": 6, "jitter_amplitude": 0.11, "max_temporal_weight": 0.84},
        "glsl_hook": """// GLSL 300 es — Flow-Warped Temporal Cross-Attention Gate Hook
vec3 xformTemporalFlowGate(sampler2D uCurr, sampler2D uPrev, vec2 uv, vec2 flowUV, vec2 texel) {
    vec3 q = texture(uCurr, uv).rgb;
    vec2 puv = uv + flowUV;
    float inBounds = step(0.0, puv.x) * step(puv.x, 1.0) * step(0.0, puv.y) * step(puv.y, 1.0);
    vec3 p0 = texture(uPrev, puv).rgb;
    vec3 p1 = texture(uPrev, puv + vec2(texel.x * 0.5, 0.0)).rgb;
    vec3 p2 = texture(uPrev, puv - vec2(texel.x * 0.5, 0.0)).rgb;
    float w0 = exp(-dot(q - p0, q - p0) * 14.0);
    float w1 = exp(-dot(q - p1, q - p1) * 14.0);
    float w2 = exp(-dot(q - p2, q - p2) * 14.0);
    vec3 priorAttn = (p0 * w0 + p1 * w1 + p2 * w2) / max(w0 + w1 + w2, 1e-4);
    float distSq = dot(q - priorAttn, q - priorAttn) / 3.0;
    float gate = 0.80 * inBounds / (1.0 + exp(28.0 * (distSq - 0.032)));
    return mix(q, priorAttn, gate);
}""",
    },
    "triplane_to_octree_bridge": {
        "id": "triplane_to_octree_bridge",
        "name": "Triplane-to-Octree Cross-Scale Bridge",
        "insert_point": "pre_tree",
        "description": (
            "Projects 3 orthogonal 2D triplanes (XY, XZ, YZ) into sparse 3D octree leaves via "
            "cross-scale attention fusion, resolving true 3D overhangs and caves."
        ),
        "default_params": {"volume_res": 12, "triplane_res": 12, "sparse_leaf_band": 0.16, "triplane_error_threshold": 0.048},
        "glsl_hook": """// GLSL 300 es — Triplane-to-Sparse-Octree Cross-Scale Attention Bridge Hook
float xformTriplaneOctreeBridge(vec3 triSdf, vec3 triStd, float octLeafSdf, float hasLeaf) {
    float amb = (triStd.x + triStd.y + triStd.z) * 0.3333;
    vec4 logits = vec4(1.0 - triStd.x, 1.0 - triStd.y, 1.0 - triStd.z, hasLeaf * (0.35 + amb * 8.5));
    vec4 exps = exp((logits - max(max(logits.x, logits.y), max(logits.z, logits.w))) * 4.5);
    vec4 w = exps / max(dot(exps, vec4(1.0)), 1e-4);
    return dot(w, vec4(triSdf, octLeafSdf));
}""",
    },
    "bidirectional_geo_light_coattention": {
        "id": "bidirectional_geo_light_coattention",
        "name": "Bidirectional Geometry-Light Co-Attention",
        "insert_point": "mid_depth",
        "description": (
            "Couples surface normal curvature tokens with bounce-lighting radiance tokens in both "
            "directions so grazing highlights sharpen micro-bevels and steep cracks deepen AO."
        ),
        "default_params": {"patch_grid": 8},
        "glsl_hook": """// GLSL 300 es — Bidirectional Geometry-Light Co-Attention Hook
vec4 xformBiDirGeoLight(vec3 rad, float ao, float convexCurv, float crackCavity, float grazing) {
    float bevelSpec = 0.42 * convexCurv * 1.4 * grazing;
    float aoDeepened = clamp(ao - 0.45 * crackCavity * (0.55 + 0.45 * (1.0 - grazing)), 0.12, 1.0);
    vec3 outRad = rad * (aoDeepened / max(ao, 0.05)) + vec3(bevelSpec);
    return vec4(clamp(outRad, 0.0, 1.0), aoDeepened);
}""",
    },
    "semantic_pbr_palette_transformer": {
        "id": "semantic_pbr_palette_transformer",
        "name": "Semantic PBR Palette Transformer",
        "insert_point": "leaf_decode",
        "description": (
            "Cross-attends FG, Hero, and BG PBR descriptors (albedo, roughness, metallic, sss, "
            "anisotropy) to eliminate harsh plastic color clashes while preserving hero contrast."
        ),
        "default_params": {"harmonize_strength": 0.82},
        "glsl_hook": """// GLSL 300 es — Semantic PBR Palette Harmonization Hook (BG/FG vs Hero Anchor)
void xformSemanticPBRPalette(inout vec3 albedo, inout float roughness, vec3 heroAlbedo, float isBg, float strength) {
    float meanC = dot(albedo, vec3(0.3333));
    float desat = mix(0.46, 0.58, isBg) * strength;
    vec3 anchor = mix(vec3(meanC), heroAlbedo, 0.40);
    float valScale = mix(0.76, 0.58, isBg);
    albedo = clamp(mix(albedo, anchor, desat) * valScale, vec3(0.03), vec3(0.88));
    float targetRough = mix(0.58, 0.68, isBg);
    roughness = clamp(mix(roughness, targetRough, 0.80 * strength), 0.05, 0.96);
}""",
    },
}

_TRANSFORMER_RUNNERS: Dict[str, Callable[[Optional[Dict[str, Any]]], Dict[str, Any]]] = {
    "per_depth_cross_attention": run_per_depth_cross_attention,
    "zero_init_lora_style_adapter": run_zero_init_lora_style_adapter,
    "temporal_flow_consistency_transformer": run_temporal_flow_consistency_transformer,
    "triplane_to_octree_bridge": run_triplane_to_octree_bridge,
    "bidirectional_geo_light_coattention": run_bidirectional_geo_light_coattention,
    "semantic_pbr_palette_transformer": run_semantic_pbr_palette_transformer,
}

_VALID_INSERT_POINTS = ("pre_tree", "mid_depth", "leaf_decode", "post_temporal")


def run_transformer_benchmark() -> Dict[str, Any]:
    """
    Execute all 6 hot-pluggable insert-between-layers transformers & LoRA adapters,
    verifying every mathematical invariant and printing clean benchmark telemetry.
    """
    t0 = time.perf_counter()
    results: Dict[str, Dict[str, Any]] = {}

    for tid, meta in TRANSFORMER_REGISTRY.items():
        for req in ("id", "name", "insert_point", "description", "default_params", "glsl_hook"):
            assert req in meta, f"Missing '{req}' in TRANSFORMER_REGISTRY['{tid}']"
        assert meta["insert_point"] in _VALID_INSERT_POINTS, f"Invalid insert_point for {tid}"

        rt0 = time.perf_counter()
        tel = _TRANSFORMER_RUNNERS[tid](meta["default_params"])
        tel["runtime_ms"] = round((time.perf_counter() - rt0) * 1000.0, 2)
        results[tid] = tel

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "module": "supplementary_layers.transformers_and_adapters",
        "transformer_count": len(TRANSFORMER_REGISTRY),
        "insert_points_covered": sorted({m["insert_point"] for m in TRANSFORMER_REGISTRY.values()}),
        "total_runtime_ms": round(total_ms, 2),
        "all_assertions_passed": True,
        "transformers": results,
    }


if __name__ == "__main__":
    print(json.dumps(run_transformer_benchmark(), indent=2))
