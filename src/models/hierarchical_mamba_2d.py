"""
Native 2D port of Cancer-Mamba's HierarchicalMamba3D (commit f0403a700062955cf5f3240049e8fa20d31c8902).

Pipeline for patch_size=8, window_size=2 on (B, 1, 224, 224):
  [B, 1, 224, 224] -> 28x28 patch grid (784 tokens, d_model=128)
  -> 196 local 2x2 windows of 4 tokens -> LocalWindowedMamba2D (2 layers)
  -> TokenReduction2D ('learned_proj') -> 196 regional tokens
  -> GlobalMamba (2 layers) -> LayerNorm -> [mean, max] pooling (B, 256)
  -> 2-layer MLP Classifier -> 5 logits (CrossEntropyLoss).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveScanFn(torch.autograd.Function):
    """Pure PyTorch S6 selective scan with FP32 accumulation and analytical backward (verbatim from Cancer-Mamba)."""

    @staticmethod
    def forward(ctx, u, delta, A, B, C, D=None):
        b, l, d_in = u.shape
        n = A.shape[1]
        u_f, delta_f, A_f, B_f, C_f = u.float(), delta.float(), A.float(), B.float(), C.float()

        delta_expanded = delta_f.unsqueeze(-1)
        A_expanded = A_f.view(1, 1, d_in, n)
        A_bar = torch.exp(delta_expanded * A_expanded)
        B_expanded = B_f.unsqueeze(2)
        u_expanded = u_f.unsqueeze(-1)
        Bu_bar = delta_expanded * B_expanded * u_expanded
        C_expanded = C_f.unsqueeze(2)

        h_all = torch.empty(b, l, d_in, n, device=u.device, dtype=torch.float32)
        y = torch.empty(b, l, d_in, device=u.device, dtype=torch.float32)
        h = torch.zeros(b, d_in, n, device=u.device, dtype=torch.float32)
        for t in range(l):
            h = A_bar[:, t] * h + Bu_bar[:, t]
            h_all[:, t] = h
            y[:, t] = (h * C_expanded[:, t]).sum(dim=-1)

        if D is not None:
            y = y + u_f * D.float().view(1, 1, d_in)
        y = y.clamp(min=-500.0, max=500.0)
        ctx.save_for_backward(u_f, delta_f, A_f, B_f, C_f, D, A_bar, h_all)
        ctx.has_D = D is not None
        return y.to(u.dtype)

    @staticmethod
    def backward(ctx, dy):
        u_f, delta_f, A_f, B_f, C_f, D, A_bar, h_all = ctx.saved_tensors
        b, l, d_in = dy.shape
        n = A_f.shape[1]
        dy_f = dy.float()

        C_expanded = C_f.unsqueeze(2)
        B_expanded = B_f.unsqueeze(2)
        u_expanded = u_f.unsqueeze(-1)
        delta_expanded = delta_f.unsqueeze(-1)
        A_expanded = A_f.view(1, 1, d_in, n)

        dh = torch.zeros(b, d_in, n, device=dy.device, dtype=torch.float32)
        du_f = torch.zeros_like(u_f)
        ddelta_f = torch.zeros_like(delta_f)
        dA_f = torch.zeros_like(A_f)
        dB_f = torch.zeros_like(B_f)
        dC_f = torch.zeros_like(C_f)
        dD = (dy_f * u_f).sum(dim=(0, 1)) if ctx.has_D else None
        if ctx.has_D:
            du_f = du_f + dy_f * D.float().view(1, 1, d_in)

        for t in reversed(range(l)):
            dh = dh + dy_f[:, t].unsqueeze(-1) * C_expanded[:, t]
            dC_f[:, t] = (dy_f[:, t].unsqueeze(-1) * h_all[:, t]).sum(dim=1)
            dBu_bar_t = dh
            du_f[:, t] = du_f[:, t] + (dBu_bar_t * delta_expanded[:, t] * B_expanded[:, t]).sum(dim=-1)
            dB_f[:, t] = dB_f[:, t] + (dBu_bar_t * delta_expanded[:, t] * u_expanded[:, t]).sum(dim=1)
            ddelta_Bu = (dBu_bar_t * B_expanded[:, t] * u_expanded[:, t]).sum(dim=-1)

            h_prev = h_all[:, t - 1] if t > 0 else torch.zeros(b, d_in, n, device=dy.device, dtype=torch.float32)
            dA_bar_t = dh * h_prev
            ddelta_A_term = dA_bar_t * A_bar[:, t]
            dA_f = dA_f + (ddelta_A_term * delta_expanded[:, t]).sum(dim=0)
            ddelta_A = (ddelta_A_term * A_expanded).sum(dim=-1)

            ddelta_f[:, t] = ddelta_f[:, t] + ddelta_Bu + ddelta_A
            dh = dh * A_bar[:, t]

        return (
            du_f.clamp(min=-500.0, max=500.0).to(ctx.saved_tensors[0].dtype),
            ddelta_f.clamp(min=-500.0, max=500.0).to(ctx.saved_tensors[1].dtype),
            dA_f.clamp(min=-500.0, max=500.0).to(ctx.saved_tensors[2].dtype),
            dB_f.clamp(min=-500.0, max=500.0).to(ctx.saved_tensors[3].dtype),
            dC_f.clamp(min=-500.0, max=500.0).to(ctx.saved_tensors[4].dtype),
            dD.clamp(min=-500.0, max=500.0) if dD is not None else None,
        )


def selective_scan_sequential(u, delta, A, B, C, D=None):
    return SelectiveScanFn.apply(u, delta, A, B, C, D)


class S6SelectiveSSM(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        d_state: int = 16,
        expand: float = 1.5,
        d_conv: int = 4,
        dt_rank: Union[int, str] = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.d_conv = d_conv
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else int(dt_rank)

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            bias=True,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

        A = torch.repeat_interleave(
            torch.arange(1, self.d_state + 1, dtype=torch.float32).unsqueeze(0),
            repeats=self.d_inner,
            dim=0,
        )
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, l, _ = x.shape
        xz = self.in_proj(x)
        x_proj, z = xz.chunk(2, dim=-1)
        x_conv = F.silu(self.conv1d(x_proj.transpose(1, 2))[:, :, :l].transpose(1, 2))
        x_dbl = self.x_proj(x_conv)
        delta, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(delta)).clamp(min=1e-4, max=0.5)
        A = -torch.exp(self.A_log.float())
        y = selective_scan_sequential(u=x_conv, delta=delta, A=A, B=B, C=C, D=self.D)
        y = (y.clamp(min=-500.0, max=500.0) * F.silu(z)).clamp(min=-500.0, max=500.0)
        return self.out_proj(y)


class MambaBlock(nn.Module):
    def __init__(self, d_model: int = 128, d_state: int = 16, expand: float = 1.5, d_conv: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = S6SelectiveSSM(d_model=d_model, d_state=d_state, expand=expand, d_conv=d_conv)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.ssm(self.norm(x)))


class PatchEmbedding2D(nn.Module):
    """2D Patch Embedding (Conv2d stride=8 -> 28x28 grid, y-major raster order + pos_embed + LayerNorm)."""

    def __init__(
        self,
        in_channels: int = 1,
        d_model: int = 128,
        patch_size: int = 8,
        image_shape: Tuple[int, int] = (224, 224),
        add_pos_embed: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(in_channels, d_model, kernel_size=self.patch_size, stride=self.patch_size)
        self.grid_size = (image_shape[0] // patch_size, image_shape[1] // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        if add_pos_embed:
            self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        else:
            self.pos_embed = None
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, return_grid: bool = False) -> torch.Tensor:
        b = x.shape[0]
        feat = self.proj(x).permute(0, 2, 3, 1)  # (B, Gy, Gx, d_model)
        tokens = feat.flatten(1, 2)              # (B, Gy*Gx, d_model)
        if self.pos_embed is not None:
            tokens = tokens + self.pos_embed
        tokens = self.norm(tokens)
        if return_grid:
            return tokens.view(b, self.grid_size[0], self.grid_size[1], self.d_model)
        return tokens


def window_partition2d(x: torch.Tensor, window_size: int = 2) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Partition (B, Gy, Gx, C) into (B * Sy * Sx, w^2, C) non-overlapping 2D windows."""
    b, gy, gx, c = x.shape
    w = window_size
    pad_y = (w - gy % w) % w
    pad_x = (w - gx % w) % w
    if pad_y > 0 or pad_x > 0:
        x = F.pad(x.permute(0, 3, 1, 2), (0, pad_x, 0, pad_y)).permute(0, 2, 3, 1).contiguous()
        gy, gx = x.shape[1], x.shape[2]
    sy, sx = gy // w, gx // w
    x = x.view(b, sy, w, sx, w, c).permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(b * sy * sx, w * w, c), (sy, sx)


def window_reverse2d(
    windows: torch.Tensor,
    window_size: int,
    grid_windows: Tuple[int, int],
    b: int,
    orig_shape: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    w = window_size
    sy, sx = grid_windows
    c = windows.shape[-1]
    x = windows.view(b, sy, sx, w, w, c).permute(0, 1, 3, 2, 4, 5).contiguous()
    gy, gx = sy * w, sx * w
    x = x.view(b, gy, gx, c)
    if orig_shape is not None and (orig_shape[0] != gy or orig_shape[1] != gx):
        x = x[:, : orig_shape[0], : orig_shape[1], :].contiguous()
    return x


class LocalWindowedMamba2D(nn.Module):
    def __init__(self, d_model: int = 128, window_size: int = 2, n_layers: int = 2, d_state: int = 16, expand: float = 1.5, d_conv: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.window_size = window_size
        self.layers = nn.ModuleList([
            MambaBlock(d_model=d_model, d_state=d_state, expand=expand, d_conv=d_conv, dropout=dropout)
            for _ in range(n_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, gy, gx, c = x.shape
        w = self.window_size
        if gy % w == 0 and gx % w == 0:
            windows, grid_w = window_partition2d(x, w)
            for layer in self.layers:
                windows = layer(windows)
            return window_reverse2d(windows, w, grid_w, b, orig_shape=(gy, gx))

        # Handle partial edge windows without padding tokens entering conv1d or selective scan.
        # Each rectangular sub-grid (interior, bottom edge, right edge, bottom-right corner)
        # has uniform valid window dimensions (wh, ww) and preserves exact raster order.
        y_full, y_rem = (gy // w) * w, gy % w
        x_full, x_rem = (gx // w) * w, gx % w
        y_ranges = ([(0, y_full, w)] if y_full > 0 else []) + ([(y_full, gy, y_rem)] if y_rem > 0 else [])
        x_ranges = ([(0, x_full, w)] if x_full > 0 else []) + ([(x_full, gx, x_rem)] if x_rem > 0 else [])

        out = torch.empty_like(x)
        for ys, ye, wh in y_ranges:
            nwy = (ye - ys) // wh
            for xs, xe, ww in x_ranges:
                nwx = (xe - xs) // ww
                sub = x[:, ys:ye, xs:xe, :]
                win = (
                    sub.view(b, nwy, wh, nwx, ww, c)
                    .permute(0, 1, 3, 2, 4, 5)
                    .contiguous()
                    .view(b * nwy * nwx, wh * ww, c)
                )
                for layer in self.layers:
                    win = layer(win)
                out[:, ys:ye, xs:xe, :] = (
                    win.view(b, nwy, nwx, wh, ww, c)
                    .permute(0, 1, 3, 2, 4, 5)
                    .contiguous()
                    .view(b, ye - ys, xe - xs, c)
                )
        return out


class TokenReduction2D(nn.Module):
    def __init__(self, d_model: int = 128, window_size: int = 2, method: str = "learned_proj") -> None:
        super().__init__()
        self.d_model = d_model
        self.window_size = window_size
        self.window_tokens = window_size ** 2
        self.method = method
        if method == "learned_proj":
            self.proj = nn.Sequential(
                nn.Linear(self.window_tokens * d_model, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
        else:
            self.proj = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, gy, gx, _ = x.shape
        w = self.window_size
        windows, grid_w = window_partition2d(x, w)
        nw = grid_w[0] * grid_w[1]
        windows = windows.view(b, nw, self.window_tokens, self.d_model)
        if self.method == "learned_proj":
            # window_partition2d pads with 0.0; invalid token slots are strictly zero and contribute 0.
            return self.proj(windows.reshape(b, nw, self.window_tokens * self.d_model))
        if gy % w == 0 and gx % w == 0:
            return self.proj(windows.mean(dim=2))
        valid_grid = torch.ones(1, gy, gx, 1, device=x.device, dtype=x.dtype)
        valid_win, _ = window_partition2d(valid_grid, w)
        counts = valid_win.view(1, nw, self.window_tokens, 1).sum(dim=2).clamp(min=1.0)
        return self.proj(windows.sum(dim=2) / counts)


class GlobalMamba(nn.Module):
    def __init__(self, d_model: int = 128, num_tokens: int = 196, n_layers: int = 2, d_state: int = 16, expand: float = 1.5, d_conv: int = 4, dropout: float = 0.2) -> None:
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.layers = nn.ModuleList([
            MambaBlock(d_model=d_model, d_state=d_state, expand=expand, d_conv=d_conv, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pos_embed
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class HierarchicalMamba2D(nn.Module):
    """Native 2D port of Cancer-Mamba's HierarchicalMamba3D."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 5,
        d_model: int = 128,
        patch_size: int = 8,
        image_shape: Tuple[int, int] = (224, 224),
        window_size: int = 2,
        local_layers: int = 2,
        global_layers: int = 2,
        token_reduction: str = "learned_proj",
        d_state: int = 16,
        expand: float = 1.5,
        d_conv: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.patch_embed = PatchEmbedding2D(in_channels=in_channels, d_model=d_model, patch_size=patch_size, image_shape=image_shape)
        gy, gx = self.patch_embed.grid_size
        self.num_windows = ((gy + (window_size - gy % window_size) % window_size) // window_size) * (
            (gx + (window_size - gx % window_size) % window_size) // window_size
        )
        self.local_stage = LocalWindowedMamba2D(d_model, window_size, local_layers, d_state, expand, d_conv, dropout)
        self.token_reduction = TokenReduction2D(d_model, window_size, token_reduction)
        self.global_stage = GlobalMamba(d_model, self.num_windows, global_layers, d_state, expand, d_conv, dropout)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        grid_tokens = self.patch_embed(x, return_grid=True)       # (B, 28, 28, 128)
        local_tokens = self.local_stage(grid_tokens)               # (B, 28, 28, 128)
        regional_tokens = self.token_reduction(local_tokens)       # (B, 196, 128)
        global_tokens = self.norm(self.global_stage(regional_tokens))  # (B, 196, 128)
        pooled = torch.cat([global_tokens.mean(dim=1), global_tokens.max(dim=1).values], dim=-1)
        return self.classifier(pooled)

