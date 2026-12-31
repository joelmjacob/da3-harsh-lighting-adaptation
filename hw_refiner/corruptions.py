"""Synthetic harsh-lighting corruption generators (exact match to DA3.ipynb)."""

from __future__ import annotations

import math
import torch

_GRID_CACHE: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_grid(h: int, w: int, device: torch.device):
    key = (h, w, str(device))
    if key not in _GRID_CACHE:
        _GRID_CACHE[key] = torch.meshgrid(
            torch.linspace(0.0, 1.0, h, device=device),
            torch.linspace(0.0, 1.0, w, device=device),
            indexing="ij",
        )
    return _GRID_CACHE[key]


@torch.no_grad()
def apply_hard_oval_corruptions(rgb_01: torch.Tensor, seed: int, mode: str = "both"):
    """Legacy hard-oval glare/shadow dropouts matching DA3.ipynb Cell 25."""
    assert mode in ("clean", "glare_only", "shadow_only", "both")
    S, _, H, W = rgb_01.shape
    device = rgb_01.device
    glare_m = torch.zeros((S, 1, H, W), device=device)
    shadow_m = torch.zeros((S, 1, H, W), device=device)
    if mode == "clean":
        return rgb_01.clone(), glare_m, shadow_m

    yy, xx = _get_grid(H, W, device)
    g = torch.Generator(device=device).manual_seed(int(seed))
    urand = lambda lo, hi: lo + (hi - lo) * torch.rand(1, generator=g, device=device).item()
    out = rgb_01.clone()

    for i in range(S):
        for _ in range(2 + int(torch.randint(0, 2, (1,), generator=g, device=device).item())):
            cy, cx, ry, rx = urand(0.15, 0.85), urand(0.15, 0.85), urand(0.06, 0.14), urand(0.05, 0.13)
            theta, amp = urand(0.0, math.pi), urand(0.85, 1.45)
            if mode in ("both", "glare_only"):
                dy, dx = yy - cy, xx - cx
                xr = dx * math.cos(theta) + dy * math.sin(theta)
                yr = -dx * math.sin(theta) + dy * math.cos(theta)
                core = torch.clamp(amp * torch.exp(-1.8 * ((xr / rx) ** 2 + (yr / ry) ** 2)), 0.0, 1.5)
                out[i] = out[i] + core.unsqueeze(0)
                glare_m[i, 0] = torch.maximum(glare_m[i, 0], (core > 0.12).float())
        for _ in range(2 + int(torch.randint(0, 2, (1,), generator=g, device=device).item())):
            cy, cx, ry, rx = urand(0.15, 0.85), urand(0.15, 0.85), urand(0.08, 0.18), urand(0.07, 0.16)
            theta, shade = urand(0.0, math.pi), urand(0.03, 0.14)
            if mode in ("both", "shadow_only"):
                dy, dx = yy - cy, xx - cx
                xr = dx * math.cos(theta) + dy * math.sin(theta)
                yr = -dx * math.sin(theta) + dy * math.cos(theta)
                sm = torch.sigmoid(10.0 * (1.0 - ((xr / rx) ** 2 + (yr / ry) ** 2)))
                out[i] = out[i] * (1.0 - (1.0 - shade) * sm).unsqueeze(0)
                shadow_m[i, 0] = torch.maximum(shadow_m[i, 0], (sm > 0.25).float())
        out[i] = (out[i] + 0.015 * torch.randn(out[i].shape, generator=g, device=device)).clamp(0.0, 1.0)
    return out, glare_m, shadow_m


@torch.no_grad()
def apply_realistic_corruptions(rgb_01: torch.Tensor, seed: int, mode: str = "both"):
    """Realistic wavy cast shadows, dual-lobe bloom, flare streak & veiling haze (DA3.ipynb Cell 31)."""
    assert mode in ("clean", "glare_only", "shadow_only", "both")
    S, _, H, W = rgb_01.shape
    device = rgb_01.device
    glare_m = torch.zeros((S, 1, H, W), device=device)
    shadow_m = torch.zeros((S, 1, H, W), device=device)
    if mode == "clean":
        return rgb_01.clone(), glare_m, shadow_m

    yy, xx = _get_grid(H, W, device)
    g = torch.Generator(device=device).manual_seed(int(seed))
    urand = lambda lo, hi: lo + (hi - lo) * torch.rand(1, generator=g, device=device).item()
    out = rgb_01.clone()

    for i in range(S):
        img = out[i]
        is_color = float((img.max(dim=0).values - img.min(dim=0).values).mean()) > 0.02

        if mode in ("shadow_only", "both"):
            sh_map = torch.zeros((H, W), device=device)
            ang, offset = urand(0.0, 2.0 * math.pi), urand(-0.22, 0.22)
            nx, ny = math.cos(ang), math.sin(ang)
            d_perp = (xx - 0.5) * nx + (yy - 0.5) * ny - offset
            d_tang = -(xx - 0.5) * ny + (yy - 0.5) * nx
            wobble = (
                urand(0.015, 0.06) * torch.sin(urand(4.0, 12.0) * d_tang + urand(0.0, 6.28))
                + urand(0.008, 0.03) * torch.sin(urand(14.0, 26.0) * d_tang + urand(0.0, 6.28))
            )
            half_sh = torch.sigmoid(urand(10.0, 24.0) * (d_perp + wobble))
            sh_map = torch.maximum(sh_map, half_sh * urand(0.65, 1.0))

            if urand(0.0, 1.0) < 0.7:
                cy, cx = urand(0.15, 0.85), urand(0.15, 0.85)
                ry, rx, th = urand(0.12, 0.28), urand(0.10, 0.26), urand(0.0, math.pi)
                dy, dx = yy - cy, xx - cx
                xr = dx * math.cos(th) + dy * math.sin(th)
                yr = -dx * math.sin(th) + dy * math.cos(th)
                sh_map = torch.maximum(sh_map, torch.exp(-1.5 * ((xr / rx) ** 2 + (yr / ry) ** 2)) * urand(0.55, 0.95))

            shade = urand(0.18, 0.45)
            tint = torch.tensor([0.93, 0.98, 1.08] if is_color else [1.0, 1.0, 1.0], device=device).view(3, 1, 1)
            att = (1.0 - (1.0 - shade * tint) * sh_map.unsqueeze(0)).clamp(0.12, 1.0)
            img = img * att + urand(0.005, 0.02) * sh_map.unsqueeze(0)
            shadow_m[i, 0] = (sh_map > 0.25).float()

        if mode in ("glare_only", "both"):
            gl_total = torch.zeros((H, W), device=device)
            n_src = 1 + int(torch.randint(0, 2, (1,), generator=g, device=device).item())
            for _ in range(n_src):
                cy, cx = urand(0.12, 0.88), urand(0.12, 0.88)
                dy, dx = yy - cy, xx - cx
                r2 = dx * dx + dy * dy
                core_s, halo_s = urand(0.035, 0.08), urand(0.16, 0.34)
                bloom = (
                    urand(0.65, 1.15) * torch.exp(-r2 / (2.0 * core_s * core_s))
                    + urand(0.18, 0.38) * torch.exp(-r2 / (2.0 * halo_s * halo_s))
                )
                th = urand(0.0, math.pi)
                xr = dx * math.cos(th) + dy * math.sin(th)
                yr = -dx * math.sin(th) + dy * math.cos(th)
                streak = urand(0.18, 0.45) * torch.exp(-((xr / urand(0.22, 0.48)) ** 2 + (yr / urand(0.012, 0.03)) ** 2))
                gl_total = gl_total + bloom + streak

            vx, vy = (0.0 if urand(0, 1) < 0.5 else 1.0), (0.0 if urand(0, 1) < 0.5 else 1.0)
            veil = urand(0.08, 0.22) * torch.exp(-((xx - vx) ** 2 + (yy - vy) ** 2) / 0.55)
            gl_total = (gl_total + veil).clamp(0.0, 1.5)
            g_tint = torch.tensor([1.0, 0.98, 0.92] if is_color else [1.0, 1.0, 1.0], device=device).view(3, 1, 1)
            img = img + gl_total.unsqueeze(0) * g_tint
            glare_m[i, 0] = (gl_total > 0.14).float()

        gamma = urand(0.90, 1.12)
        img = img.clamp(1e-4, 1.0).pow(gamma)
        out[i] = (img + urand(0.008, 0.015) * torch.randn(img.shape, generator=g, device=device)).clamp(0.0, 1.0)

    return out, glare_m, shadow_m
