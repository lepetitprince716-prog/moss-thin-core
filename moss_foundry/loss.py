"""Anti-Airbrush Flow-Matching objective, multi-scale latent edge loss,
detail-band timestep sampling, and smooth g(sigma) composition-protection gating."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def compute_g_sigma(sigma: float, high_noise_floor: float = 0.30, ramp_lo: float = 0.65, ramp_hi: float = 0.78) -> float:
    if high_noise_floor >= 1.0 - 1e-6:
        return 1.0
    if sigma <= ramp_lo:
        return 1.0
    if sigma >= ramp_hi:
        return float(high_noise_floor)
    frac = (sigma - ramp_lo) / max(ramp_hi - ramp_lo, 1e-6)
    cos_w = 0.5 * (1.0 + math.cos(math.pi * frac))
    return float(high_noise_floor + (1.0 - high_noise_floor) * cos_w)


def sample_style_sigma(gen: torch.Generator, mode: str = "style_detail") -> float:
    u = torch.rand((), generator=gen).item()
    u = min(max(u, 1e-4), 1.0 - 1e-4)
    if mode == "shift5":
        s = 5.0
    elif mode == "style_detail":
        pick = torch.rand((), generator=gen).item()
        s = 1.5 if pick < 0.55 else 5.0
    elif mode == "shift2":
        s = 2.0
    else:
        raise ValueError(f"Unknown sigma_mode: {mode}")
    sigma = (s * u) / (1.0 + (s - 1.0) * u)
    return max(1, math.ceil(sigma * 1000)) / 1000.0


def latent_edge_loss(x0_pred: torch.Tensor, x0_gt: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    p = x0_pred.float()
    g = x0_gt.float()
    dx_p, dx_g = p[..., :, 1:] - p[..., :, :-1], g[..., :, 1:] - g[..., :, :-1]
    dy_p, dy_g = p[..., 1:, :] - p[..., :-1, :], g[..., 1:, :] - g[..., :-1, :]
    l_dx = torch.sqrt((dx_p - dx_g).pow(2) + eps).mean()
    l_dy = torch.sqrt((dy_p - dy_g).pow(2) + eps).mean()
    lap_p = p[..., 1:-1, 2:] + p[..., 1:-1, :-2] + p[..., 2:, 1:-1] + p[..., :-2, 1:-1] - 4.0 * p[..., 1:-1, 1:-1]
    lap_g = g[..., 1:-1, 2:] + g[..., 1:-1, :-2] + g[..., 2:, 1:-1] + g[..., :-2, 1:-1] - 4.0 * g[..., 1:-1, 1:-1]
    l_lap = torch.sqrt((lap_p - lap_g).pow(2) + eps).mean()
    return 0.4 * (l_dx + l_dy) + 0.2 * l_lap


def foundry_flow_loss(
    model,
    latent: torch.Tensor,
    text: torch.Tensor,
    sigma: float,
    noise: torch.Tensor,
    edge_weight: float = 0.25,
) -> tuple[torch.Tensor, float, float]:
    """Exact MOSS-Image-Base rectified flow convention (t = 1000 * sigma) +
    (1 - sigma)^2 weighted anti-airbrush latent spatial-gradient/Laplacian loss."""
    z = latent.to(torch.bfloat16)
    e = noise.to(torch.bfloat16)
    t_val = 1000.0 * sigma
    noisy = ((1.0 - sigma) * z.float() + sigma * e.float()).bfloat16()
    target = (e - z).float()
    pred = model(noisy, t_val, text).float()
    mse = F.mse_loss(pred, target)

    if edge_weight > 0.0:
        x0_pred = noisy.float() - sigma * pred
        w_detail = (1.0 - sigma) ** 2
        edge = latent_edge_loss(x0_pred, z.float())
        total = mse + (edge_weight * w_detail) * edge
        return total, float(mse.detach().item()), float(edge.detach().item())
    return mse, float(mse.detach().item()), 0.0
