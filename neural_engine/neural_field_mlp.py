#!/usr/bin/env python3
"""
Trainable, Dynamic Multi-Layer SIREN / Fourier-Feature Neural Field MLP
with hot-swappable insertable sublayers, weight-space style blending,
WebGL2 GLSL fragment-shader export, and PyTorch/Colab GPU scale-up export.

Runs 100% natively in Python stdlib (zero mandatory external dependencies)
so it works immediately on any machine or CI runner.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


def _sin(x: float) -> float:
    return math.sin(x)


def _cos(x: float) -> float:
    return math.cos(x)


def _tanh(x: float) -> float:
    return math.tanh(x)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _act_forward(x: float, kind: str, omega: float) -> float:
    if kind == "siren":
        return math.sin(omega * x)
    if kind == "tanh":
        return math.tanh(x)
    if kind == "gelu":
        return 0.5 * x * (1.0 + math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
    if kind == "linear":
        return x
    return max(0.0, x)


def _act_deriv(pre: float, post: float, kind: str, omega: float) -> float:
    if kind == "siren":
        return omega * math.cos(omega * pre)
    if kind == "tanh":
        return 1.0 - post * post
    if kind == "gelu":
        # Smooth analytical approximation derivative
        s = _sigmoid(1.702 * pre)
        return s + 1.702 * pre * s * (1.0 - s)
    if kind == "linear":
        return 1.0
    return 1.0 if pre > 0.0 else 0.0


@dataclass
class DenseLayer:
    """Single neural layer supporting SIREN/tanh/GELU/linear and optional residual skip."""
    name: str
    in_dim: int
    out_dim: int
    activation: str = "siren"
    omega: float = 1.0
    residual: bool = False
    residual_scale: float = 1.0
    enabled: bool = True
    weights: List[List[float]] = field(default_factory=list)
    biases: List[float] = field(default_factory=list)
    # Adam optimizer state (not exported to GLSL)
    m_w: List[List[float]] = field(default_factory=list, repr=False)
    v_w: List[List[float]] = field(default_factory=list, repr=False)
    m_b: List[float] = field(default_factory=list, repr=False)
    v_b: List[float] = field(default_factory=list, repr=False)

    def init_params(self, rng: random.Random, is_first_siren: bool = False, zero_init: bool = False) -> None:
        if zero_init:
            self.weights = [[0.0] * self.in_dim for _ in range(self.out_dim)]
            self.biases = [0.0] * self.out_dim
        else:
            if self.activation == "siren":
                bound = (1.0 / self.in_dim) if is_first_siren else (math.sqrt(6.0 / self.in_dim) / max(self.omega, 1e-6))
            else:
                bound = math.sqrt(6.0 / (self.in_dim + self.out_dim))
            self.weights = [[rng.uniform(-bound, bound) for _ in range(self.in_dim)] for _ in range(self.out_dim)]
            self.biases = [rng.uniform(-bound * 0.1, bound * 0.1) for _ in range(self.out_dim)]
        self.reset_optimizer()

    def reset_optimizer(self) -> None:
        self.m_w = [[0.0] * self.in_dim for _ in range(self.out_dim)]
        self.v_w = [[0.0] * self.in_dim for _ in range(self.out_dim)]
        self.m_b = [0.0] * self.out_dim
        self.v_b = [0.0] * self.out_dim

    def param_count(self) -> int:
        return self.in_dim * self.out_dim + self.out_dim

    def forward(self, x: Sequence[float]) -> Tuple[List[float], List[float], List[float]]:
        if not self.enabled:
            if self.in_dim == self.out_dim:
                y = list(x)
                return y, y, y
            raise ValueError(f"Cannot disable non-square layer '{self.name}' ({self.in_dim}->{self.out_dim})")
        pre = [0.0] * self.out_dim
        post = [0.0] * self.out_dim
        out = [0.0] * self.out_dim
        for o in range(self.out_dim):
            row = self.weights[o]
            acc = self.biases[o]
            for i in range(self.in_dim):
                acc += row[i] * x[i]
            pre[o] = acc
            p = _act_forward(acc, self.activation, self.omega)
            post[o] = p
            out[o] = (x[o] + self.residual_scale * p) if (self.residual and self.in_dim == self.out_dim) else p
        return pre, post, out

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "in_dim": self.in_dim,
            "out_dim": self.out_dim,
            "activation": self.activation,
            "omega": self.omega,
            "residual": self.residual,
            "residual_scale": self.residual_scale,
            "enabled": self.enabled,
            "weights": [[round(v, 7) for v in row] for row in self.weights],
            "biases": [round(v, 7) for v in self.biases],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DenseLayer":
        layer = cls(
            name=d["name"],
            in_dim=d["in_dim"],
            out_dim=d["out_dim"],
            activation=d.get("activation", "siren"),
            omega=float(d.get("omega", 1.0)),
            residual=bool(d.get("residual", False)),
            residual_scale=float(d.get("residual_scale", 1.0)),
            enabled=bool(d.get("enabled", True)),
            weights=[[float(v) for v in row] for row in d["weights"]],
            biases=[float(v) for v in d["biases"]],
        )
        layer.reset_optimizer()
        return layer


class DynamicNeuralFieldMLP:
    """
    Radically flexible, multi-layer neural appearance / displacement / shading field.

    Features:
    - Multi-band Fourier positional encoding (prevents low-frequency spectral bias / low-fractal mush!)
    - Hot-swappable `insert_residual_sublayer(index, name, ...)` between ANY two hidden layers
    - Weight-space editing (`blend_weights`, `weight_delta`)
    - Exact analytical backprop + AdamW training in pure stdlib Python
    - Exports trained network directly to WebGL2 GLSL fragment shader code OR PyTorch Colab GPU script
    """

    def __init__(
        self,
        name: str,
        raw_in_dim: int,
        hidden_dims: Sequence[int],
        out_dim: int,
        fourier_bands: int = 3,
        first_omega: float = 8.0,
        hidden_omega: float = 2.0,
        seed: int = 42,
        output_channels: Optional[List[str]] = None,
    ) -> None:
        self.name = name
        self.raw_in_dim = raw_in_dim
        self.fourier_bands = fourier_bands
        self.out_dim = out_dim
        self.output_channels = output_channels or [f"ch_{i}" for i in range(out_dim)]
        self.encoded_in_dim = raw_in_dim * (1 + 2 * fourier_bands)
        self.step = 0
        self.rng = random.Random(seed)
        self.layers: List[DenseLayer] = []
        self.history: List[Dict[str, float]] = []

        dims = [self.encoded_in_dim] + list(hidden_dims) + [out_dim]
        for idx in range(len(dims) - 1):
            is_first = idx == 0
            is_last = idx == len(dims) - 2
            layer = DenseLayer(
                name=f"out_head" if is_last else f"core_{idx:02d}",
                in_dim=dims[idx],
                out_dim=dims[idx + 1],
                activation="linear" if is_last else "siren",
                omega=1.0 if is_last else (first_omega if is_first else hidden_omega),
                residual=False,
            )
            layer.init_params(self.rng, is_first_siren=is_first)
            self.layers.append(layer)

    def encode_input(self, raw_x: Sequence[float]) -> List[float]:
        """Multi-band sinusoidal Fourier encoding to capture high-frequency organic/fractal detail."""
        feats = list(raw_x)
        for b in range(self.fourier_bands):
            freq = (2.0 ** b) * math.pi
            for v in raw_x:
                feats.append(math.sin(freq * v))
                feats.append(math.cos(freq * v))
        return feats

    def insert_residual_sublayer(
        self,
        insert_after_index: int,
        name: str,
        activation: str = "tanh",
        omega: float = 1.5,
        residual_scale: float = 0.25,
        near_zero_init: bool = True,
    ) -> DenseLayer:
        """
        Insert a new trainable residual sublayer directly between existing layers without
        breaking existing output fidelity (identity-preserving warm start!).
        """
        if insert_after_index < 0 or insert_after_index >= len(self.layers) - 1:
            raise IndexError(f"insert_after_index must be in [0, {len(self.layers) - 2}]")
        width = self.layers[insert_after_index].out_dim
        sub = DenseLayer(
            name=name,
            in_dim=width,
            out_dim=width,
            activation=activation,
            omega=omega,
            residual=True,
            residual_scale=residual_scale,
        )
        if near_zero_init:
            # Tiny deterministic symmetry-breaking init so output starts near-identical yet trainable
            sub.weights = [[self.rng.uniform(-1e-3, 1e-3) for _ in range(width)] for _ in range(width)]
            sub.biases = [0.0] * width
            sub.reset_optimizer()
        else:
            sub.init_params(self.rng)
        self.layers.insert(insert_after_index + 1, sub)
        return sub

    def total_params(self) -> int:
        return sum(l.param_count() for l in self.layers)

    def forward(self, raw_x: Sequence[float]) -> List[float]:
        h = self.encode_input(raw_x)
        for layer in self.layers:
            _, _, h = layer.forward(h)
        return h

    def train_epoch(
        self,
        dataset: Sequence[Tuple[Sequence[float], Sequence[float]]],
        lr: float = 0.008,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        trainable_layers: Optional[Sequence[str]] = None,
    ) -> float:
        """Exact analytical backprop with AdamW over mini-batches. Returns mean MAE."""
        n = len(dataset)
        if n == 0:
            return 0.0
        indices = list(range(n))
        self.rng.shuffle(indices)
        allowed = set(trainable_layers) if trainable_layers is not None else None

        total_abs_err = 0.0
        total_elems = 0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for b_start in range(0, n, batch_size):
            batch_idx = indices[b_start : b_start + batch_size]
            bsz = len(batch_idx)
            # Accumulate gradients
            g_w = [[[0.0] * l.in_dim for _ in range(l.out_dim)] for l in self.layers]
            g_b = [[0.0] * l.out_dim for l in self.layers]

            for idx in batch_idx:
                raw_x, target = dataset[idx]
                acts_in: List[List[float]] = []
                pres: List[List[float]] = []
                posts: List[List[float]] = []
                h = self.encode_input(raw_x)
                for layer in self.layers:
                    acts_in.append(h)
                    pre, post, h = layer.forward(h)
                    pres.append(pre)
                    posts.append(post)

                # MSE loss gradient dL/dy = 2*(y - target)/out_dim
                grad = [0.0] * self.out_dim
                inv_out = 2.0 / self.out_dim
                for o in range(self.out_dim):
                    diff = h[o] - target[o]
                    total_abs_err += abs(diff)
                    total_elems += 1
                    grad[o] = inv_out * diff

                # Backprop through layers
                for li in range(len(self.layers) - 1, -1, -1):
                    layer = self.layers[li]
                    if not layer.enabled:
                        continue
                    x_in = acts_in[li]
                    pre = pres[li]
                    post = posts[li]
                    d_pre = [0.0] * layer.out_dim
                    scale = layer.residual_scale if (layer.residual and layer.in_dim == layer.out_dim) else 1.0
                    for o in range(layer.out_dim):
                        d_pre[o] = grad[o] * scale * _act_deriv(pre[o], post[o], layer.activation, layer.omega)

                    update_this = allowed is None or layer.name in allowed
                    if update_this:
                        lw = g_w[li]
                        lb = g_b[li]
                        for o in range(layer.out_dim):
                            dp = d_pre[o]
                            lb[o] += dp
                            row_g = lw[o]
                            for i in range(layer.in_dim):
                                row_g[i] += dp * x_in[i]

                    # Propagate gradient to previous layer
                    next_grad = list(grad) if (layer.residual and layer.in_dim == layer.out_dim) else [0.0] * layer.in_dim
                    for o in range(layer.out_dim):
                        dp = d_pre[o]
                        row_w = layer.weights[o]
                        for i in range(layer.in_dim):
                            next_grad[i] += dp * row_w[i]
                    grad = next_grad

            # AdamW parameter step
            self.step += 1
            bc1 = 1.0 - beta1 ** self.step
            bc2 = 1.0 - beta2 ** self.step
            inv_bsz = 1.0 / bsz
            for li, layer in enumerate(self.layers):
                if not layer.enabled:
                    continue
                if allowed is not None and layer.name not in allowed:
                    continue
                for o in range(layer.out_dim):
                    gb = g_b[li][o] * inv_bsz
                    layer.m_b[o] = beta1 * layer.m_b[o] + (1.0 - beta1) * gb
                    layer.v_b[o] = beta2 * layer.v_b[o] + (1.0 - beta2) * gb * gb
                    mb_hat = layer.m_b[o] / bc1
                    vb_hat = layer.v_b[o] / bc2
                    layer.biases[o] -= lr * mb_hat / (math.sqrt(vb_hat) + eps)

                    row_w = layer.weights[o]
                    row_gw = g_w[li][o]
                    row_mw = layer.m_w[o]
                    row_vw = layer.v_w[o]
                    for i in range(layer.in_dim):
                        gw = row_gw[i] * inv_bsz
                        row_mw[i] = beta1 * row_mw[i] + (1.0 - beta1) * gw
                        row_vw[i] = beta2 * row_vw[i] + (1.0 - beta2) * gw * gw
                        mw_hat = row_mw[i] / bc1
                        vw_hat = row_vw[i] / bc2
                        row_w[i] -= lr * (mw_hat / (math.sqrt(vw_hat) + eps) + weight_decay * row_w[i])

        mae = total_abs_err / max(total_elems, 1)
        self.history.append({"step": self.step, "mae": round(mae, 6)})
        return mae

    def evaluate_mae(self, dataset: Sequence[Tuple[Sequence[float], Sequence[float]]]) -> float:
        err = 0.0
        cnt = 0
        for raw_x, target in dataset:
            pred = self.forward(raw_x)
            for p, t in zip(pred, target):
                err += abs(p - t)
                cnt += 1
        return err / max(cnt, 1)

    @staticmethod
    def blend_weights(net_a: "DynamicNeuralFieldMLP", net_b: "DynamicNeuralFieldMLP", alpha: float) -> "DynamicNeuralFieldMLP":
        """Weight-space interpolation between two topologically matched neural appearance/shader nets."""
        if len(net_a.layers) != len(net_b.layers):
            raise ValueError("Cannot blend nets with differing layer counts")
        out = DynamicNeuralFieldMLP.from_dict(net_a.to_dict())
        out.name = f"{net_a.name}_blend_{net_b.name}_{alpha:.2f}"
        for la, lb, lo in zip(net_a.layers, net_b.layers, out.layers):
            if la.in_dim != lb.in_dim or la.out_dim != lb.out_dim:
                raise ValueError(f"Shape mismatch in layer {la.name}")
            for o in range(lo.out_dim):
                lo.biases[o] = (1.0 - alpha) * la.biases[o] + alpha * lb.biases[o]
                for i in range(lo.in_dim):
                    lo.weights[o][i] = (1.0 - alpha) * la.weights[o][i] + alpha * lb.weights[o][i]
        return out

    def export_glsl(self, fn_name: str = "evalNeuralField") -> str:
        """Export the trained multi-layer network directly to WebGL2 GLSL ES 3.00 code."""
        lines = [
            f"// Auto-generated from DynamicNeuralFieldMLP '{self.name}' ({self.total_params()} params)",
            f"// Output channels: {', '.join(self.output_channels)}",
            f"void {fn_name}(in float raw_x[{self.raw_in_dim}], out float y_out[{self.out_dim}]) {{",
            f"    float enc[{self.encoded_in_dim}];",
        ]
        idx = 0
        for i in range(self.raw_in_dim):
            lines.append(f"    enc[{idx}] = raw_x[{i}];")
            idx += 1
        for b in range(self.fourier_bands):
            freq = (2.0 ** b) * math.pi
            for i in range(self.raw_in_dim):
                lines.append(f"    enc[{idx}] = sin({freq:.6f} * raw_x[{i}]);")
                idx += 1
                lines.append(f"    enc[{idx}] = cos({freq:.6f} * raw_x[{i}]);")
                idx += 1

        prev_var = "enc"
        for li, layer in enumerate(self.layers):
            if not layer.enabled:
                continue
            cur_var = f"h_{li}"
            lines.append(f"    // Layer {li}: {layer.name} ({layer.in_dim}->{layer.out_dim}, act={layer.activation}, res={layer.residual})")
            lines.append(f"    float {cur_var}[{layer.out_dim}];")
            for o in range(layer.out_dim):
                terms = [f"{layer.biases[o]:.6f}"]
                for i, w in enumerate(layer.weights[o]):
                    if abs(w) > 1e-6:
                        terms.append(f"({w:.6f} * {prev_var}[{i}])")
                expr = " + ".join(terms)
                if layer.activation == "siren":
                    act_expr = f"sin({layer.omega:.4f} * ({expr}))"
                elif layer.activation == "tanh":
                    act_expr = f"tanh({expr})"
                elif layer.activation == "linear":
                    act_expr = expr
                else:
                    act_expr = f"max(0.0, {expr})"
                if layer.residual and layer.in_dim == layer.out_dim:
                    lines.append(f"    {cur_var}[{o}] = {prev_var}[{o}] + {layer.residual_scale:.4f} * ({act_expr});")
                else:
                    lines.append(f"    {cur_var}[{o}] = {act_expr};")
            prev_var = cur_var

        for o in range(self.out_dim):
            lines.append(f"    y_out[{o}] = {prev_var}[{o}];")
        lines.append("}")
        return "\n".join(lines)

    def export_pytorch_colab_script(self) -> str:
        """Emit a ready-to-run PyTorch CUDA / Google Colab scale-up script matching this exact layer graph."""
        layer_specs = [
            (l.name, l.in_dim, l.out_dim, l.activation, l.omega, l.residual, l.residual_scale)
            for l in self.layers
        ]
        return f'''#!/usr/bin/env python3
"""PyTorch GPU / Google Colab Scale-Up Trainer for '{self.name}' ({self.total_params()} CPU baseline params)."""
import math, torch, torch.nn as nn

class DynamicNeuralFieldTorch(nn.Module):
    def __init__(self, fourier_bands={self.fourier_bands}, layer_specs={layer_specs!r}):
        super().__init__()
        self.fourier_bands = fourier_bands
        self.specs = layer_specs
        self.linears = nn.ModuleList([nn.Linear(i, o) for _, i, o, *_ in layer_specs])

    def encode(self, x):
        parts = [x]
        for b in range(self.fourier_bands):
            f = (2.0 ** b) * math.pi
            parts.extend([torch.sin(f * x), torch.cos(f * x)])
        return torch.cat(parts, dim=-1)

    def forward(self, x):
        h = self.encode(x)
        for lin, (name, i, o, act, omega, res, rscale) in zip(self.linears, self.specs):
            z = lin(h)
            if act == "siren":
                p = torch.sin(omega * z)
            elif act == "tanh":
                p = torch.tanh(z)
            elif act == "gelu":
                p = torch.nn.functional.gelu(z)
            else:
                p = z
            h = (h + rscale * p) if (res and i == o) else p
        return h

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DynamicNeuralFieldTorch().to(device)
    x = torch.randn(1024, {self.raw_in_dim}, device=device)
    y = model(x)
    print(f"Loaded {self.name} on {{device}}: in={{tuple(x.shape)}} -> out={{tuple(y.shape)}}")
'''

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "raw_in_dim": self.raw_in_dim,
            "fourier_bands": self.fourier_bands,
            "out_dim": self.out_dim,
            "output_channels": self.output_channels,
            "step": self.step,
            "layers": [l.to_dict() for l in self.layers],
            "history": self.history[-20:],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "DynamicNeuralFieldMLP":
        obj = cls(
            name=d["name"],
            raw_in_dim=d["raw_in_dim"],
            hidden_dims=[],
            out_dim=d["out_dim"],
            fourier_bands=d.get("fourier_bands", 3),
            output_channels=d.get("output_channels"),
        )
        obj.step = int(d.get("step", 0))
        obj.layers = [DenseLayer.from_dict(ld) for ld in d["layers"]]
        obj.history = list(d.get("history", []))
        return obj


def demo_train_high_craft_material_and_vtuber_fields() -> Dict[str, dict]:
    """
    Demonstrate real training, hot-layer insertion, weight-space blending, and GLSL export
    on two representative high-craft targets:
      1) High-fractal sculpted wet basalt + micro-indentation PBR response
      2) High-craft VTuber / anime hair angel-ring + warm SSS skin response
    """
    rng = random.Random(20261227)

    # Target 1: High-fractal wet mineral PBR field (u, v, wetness, view_ndotv) -> (height, roughness, glint, clearcoat)
    ds_basalt = []
    for _ in range(360):
        u, v = rng.uniform(-1, 1), rng.uniform(-1, 1)
        wet = rng.uniform(0, 1)
        ndv = rng.uniform(0.05, 1.0)
        # Multi-octave ridged fractal height + anisotropic micro-indentations
        h = (
            0.55 * (1.0 - abs(math.sin(3.2 * u + 0.6 * math.cos(2.7 * v))))
            + 0.28 * (1.0 - abs(math.cos(7.1 * v - 0.5 * math.sin(6.3 * u))))
            + 0.17 * math.sin(13.5 * u + 11.2 * v)
        )
        rough = max(0.04, min(0.95, 0.72 - 0.52 * wet * (1.0 - 0.4 * h) - 0.12 * h))
        glint = max(0.0, min(1.0, (0.35 + 0.65 * wet) * ((1.0 - ndv) ** 3) * (0.5 + 0.5 * math.sin(15.0 * u * v))))
        coat = max(0.0, min(1.0, wet * (1.0 - h * 0.55)))
        ds_basalt.append(([u, v, wet, ndv], [h, rough, glint, coat]))

    train_b, val_b = ds_basalt[:280], ds_basalt[280:]
    net_b = DynamicNeuralFieldMLP(
        name="high_fractal_basalt_pbr",
        raw_in_dim=4,
        hidden_dims=[16, 16],
        out_dim=4,
        fourier_bands=2,
        first_omega=4.0,
        hidden_omega=1.5,
        seed=11,
        output_channels=["micro_height", "roughness", "micro_glint", "wet_clearcoat"],
    )
    init_mae = net_b.evaluate_mae(val_b)
    for _ in range(18):
        net_b.train_epoch(train_b, lr=0.012, batch_size=32)
    pre_insert_mae = net_b.evaluate_mae(val_b)

    # Hot-insert a brand new residual sublayer between core_00 and core_01!
    net_b.insert_residual_sublayer(0, "micro_indentation_adapter", activation="tanh", residual_scale=0.3)
    just_inserted_mae = net_b.evaluate_mae(val_b)
    for _ in range(12):
        net_b.train_epoch(train_b, lr=0.008, batch_size=32)
    post_insert_mae = net_b.evaluate_mae(val_b)

    # Target 2: High-Craft VTuber Anime Hair Angel-Ring + Warm Subsurface Skin (ndotl, ndotv, strand_u, curv) -> (diffuse_ramp, sss_warmth, angel_ring, rim_glow)
    ds_vtuber = []
    for _ in range(360):
        ndl = rng.uniform(-1, 1)
        ndv = rng.uniform(0.05, 1.0)
        su = rng.uniform(-1, 1)
        curv = rng.uniform(0, 1)
        # Soft high-craft anime terminator (NOT harsh flat cel!) + subsurface scatter band
        ramp = _sigmoid(5.5 * (ndl + 0.12))
        sss_warm = math.exp(-((ndl + 0.05) ** 2) / 0.14) * (0.45 + 0.55 * curv)
        # Kajiya-Kay / Marschner inspired shifted dual angel-ring band along hair strands
        shift = 0.18 * math.sin(6.5 * su) + 0.07 * math.cos(14.0 * su)
        ring = math.exp(-(((ndv - 0.62 - shift) ** 2) / 0.025)) * max(0.0, ndl + 0.35)
        rim = ((1.0 - ndv) ** 3.2) * (0.35 + 0.65 * max(0.0, ndl + 0.4))
        ds_vtuber.append(([ndl, ndv, su, curv], [ramp, sss_warm, min(1.0, ring), min(1.0, rim)]))

    train_v, val_v = ds_vtuber[:280], ds_vtuber[280:]
    net_v = DynamicNeuralFieldMLP(
        name="high_craft_vtuber_shader_field",
        raw_in_dim=4,
        hidden_dims=[16, 16],
        out_dim=4,
        fourier_bands=2,
        first_omega=3.5,
        hidden_omega=1.5,
        seed=22,
        output_channels=["soft_terminator_ramp", "sss_warm_scatter", "hair_angel_ring", "backlit_rim_glow"],
    )
    net_v.insert_residual_sublayer(0, "eyelash_iris_caustic_adapter", activation="tanh", residual_scale=0.3)
    v_init = net_v.evaluate_mae(val_v)
    for _ in range(25):
        net_v.train_epoch(train_v, lr=0.012, batch_size=32)
    v_final = net_v.evaluate_mae(val_v)

    # Demonstrate weight-space blending between two trained styles
    blended = DynamicNeuralFieldMLP.blend_weights(net_b, net_v, 0.5)

    return {
        "basalt": {
            "params": net_b.total_params(),
            "init_val_mae": round(init_mae, 4),
            "pre_insert_val_mae": round(pre_insert_mae, 4),
            "just_inserted_val_mae": round(just_inserted_mae, 4),
            "post_insert_val_mae": round(post_insert_mae, 4),
            "glsl_lines": len(net_b.export_glsl("evalBasaltField").splitlines()),
            "model": net_b.to_dict(),
        },
        "vtuber": {
            "params": net_v.total_params(),
            "init_val_mae": round(v_init, 4),
            "final_val_mae": round(v_final, 4),
            "glsl_lines": len(net_v.export_glsl("evalVTuberField").splitlines()),
            "model": net_v.to_dict(),
        },
        "blended_name": blended.name,
        "blended_params": blended.total_params(),
    }


if __name__ == "__main__":
    res = demo_train_high_craft_material_and_vtuber_fields()
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "model"}) for k, v in res.items()}, indent=2))
