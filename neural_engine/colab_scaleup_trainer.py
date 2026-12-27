#!/usr/bin/env python3
"""PyTorch GPU / Google Colab Scale-Up Trainer for 'high_craft_vtuber_shader_field' (948 CPU baseline params)."""
import math, torch, torch.nn as nn

class DynamicNeuralFieldTorch(nn.Module):
    def __init__(self, fourier_bands=2, layer_specs=[('core_00', 20, 16, 'siren', 3.5, False, 1.0), ('eyelash_iris_caustic_adapter', 16, 16, 'tanh', 1.5, True, 0.3), ('core_01', 16, 16, 'siren', 1.5, False, 1.0), ('out_head', 16, 4, 'linear', 1.0, False, 1.0)]):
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
    x = torch.randn(1024, 4, device=device)
    y = model(x)
    print(f"Loaded high_craft_vtuber_shader_field on {device}: in={tuple(x.shape)} -> out={tuple(y.shape)}")
