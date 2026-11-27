# MLLA-derived attention implementation; see licenses/MIT-MLLA.txt.
# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

try:
    # mmcv>=2
    from mmcv.cnn.bricks.drop import build_dropout
except Exception:
    build_dropout = None  # type: ignore


class RoPE2D(nn.Module):
    """
    2D Rotary Positional Embedding (RoPE) with caching.
    Input/Output: (B, H, W, C)
    Requirement: C % 4 == 0 (for 2D: half for complex, and split across H/W)
    """
    def __init__(self, base: int = 13000):
        super().__init__()
        self.base = base
        self._cache: Dict[Tuple[int, int, int, str, int, torch.dtype], torch.Tensor] = {}

    @torch.no_grad()
    def _get_rot(self, H: int, W: int, C: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        # cache key includes device + dtype
        key = (H, W, C, device.type, device.index if device.index is not None else -1, dtype)
        if key in self._cache:
            return self._cache[key]

        if C % 4 != 0:
            raise ValueError(f"RoPE2D requires C % 4 == 0, got C={C}")

        # Use float32 for numerical stability (AMP-safe)
        k_max = C // 4  # H uses k_max, W uses k_max => total C/2 angles
        theta = 1.0 / (self.base ** (torch.arange(k_max, device=device, dtype=torch.float32) / k_max))  # (k_max,)

        y = torch.arange(H, device=device, dtype=torch.float32)
        x = torch.arange(W, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(y, x, indexing="ij")  # (H, W)

        ang_y = yy[..., None] * theta[None, None, :]  # (H, W, k_max)
        ang_x = xx[..., None] * theta[None, None, :]  # (H, W, k_max)
        angles = torch.cat([ang_y, ang_x], dim=-1)    # (H, W, C/2)

        # complex rotation, prefer complex64 for fp16/bf16/fp32
        rot = torch.polar(torch.ones_like(angles), angles)  # complex64 by default
        target_complex = torch.complex128 if dtype == torch.float64 else torch.complex64
        rot = rot.to(dtype=target_complex)

        self._cache[key] = rot
        return rot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, W, C)
        B, H, W, C = x.shape
        if C % 4 != 0:
            raise ValueError(f"RoPE2D requires C % 4 == 0, got C={C}")

        rot = self._get_rot(H, W, C, x.device, x.dtype)  # (H, W, C/2) complex
        # convert to complex (float32 for stability), then rotate, then back
        x_float = x.float()
        x_complex = torch.view_as_complex(x_float.reshape(B, H, W, C // 2, 2))  # (B,H,W,C/2)
        out = rot[None, ...] * x_complex
        out = torch.view_as_real(out).reshape(B, H, W, C).to(dtype=x.dtype)
        return out


class MLLAttention(nn.Module):
    """
    MLLA attention block for MiT (SegFormer backbone).
    Input:  x (B, N, C), hw_shape (H, W)
    Output: (B, N, C) with residual inside (identity + DropPath(proj_drop(proj(attn))))
    """
    def __init__(
        self,
        embed_dims: int,
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        dropout_layer: Optional[dict] = None,
        rope_base: int = 13000,
        use_v_proj: bool = False,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        if embed_dims % num_heads != 0:
            raise ValueError(f"embed_dims must be divisible by num_heads, got {embed_dims} / {num_heads}")

        self.head_dim = embed_dims // num_heads
        self.eps = eps

        # q/k projection: C -> 2C
        self.qk = nn.Linear(embed_dims, embed_dims * 2, bias=qkv_bias)

        # optional v projection (for ablation); default off to minimize behavior change
        self.use_v_proj = use_v_proj
        self.v_proj = nn.Linear(embed_dims, embed_dims, bias=qkv_bias) if use_v_proj else None

        self.elu = nn.ELU()
        self.rope = RoPE2D(base=rope_base)

        # LePE: depthwise conv in image space
        self.lepe = nn.Conv2d(embed_dims, embed_dims, kernel_size=3, padding=1, groups=embed_dims)

        # output projection + drops
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(embed_dims, embed_dims)
        self.proj_drop = nn.Dropout(proj_drop)

        # DropPath (stochastic depth)
        if dropout_layer is not None and build_dropout is not None:
            self.drop_path = build_dropout(dropout_layer)
        else:
            self.drop_path = nn.Identity()

        # Taylor importance evaluation switch
        # 默认关闭，不影响正常训练和推理
        self.enable_taylor = False
        self.taylor_feature = None
        # Optional validation-only head mask. A value of 0 disables the
        # corresponding head without changing tensor shapes or FLOPs.
        self.head_mask = None

    def forward(self, x: torch.Tensor, hw_shape: Tuple[int, int], identity: Optional[torch.Tensor] = None) -> torch.Tensor:
        if identity is None:
            identity = x

        B, N, C = x.shape
        H, W = hw_shape
        if N != H * W:
            raise ValueError(f"N must equal H*W, got N={N}, H*W={H*W}")

        # q,k: (B, N, C)
        qk = self.qk(x).reshape(B, N, 2, C)
        q = qk[:, :, 0, :]
        k = qk[:, :, 1, :]

        # v: (B, N, C)
        v = self.v_proj(x) if self.use_v_proj and self.v_proj is not None else x

        # positive feature map (linear attention)
        q = self.elu(q) + 1.0
        k = self.elu(k) + 1.0

        # RoPE in 2D space
        q_rope = self.rope(q.reshape(B, H, W, C)).reshape(B, N, C)
        k_rope = self.rope(k.reshape(B, H, W, C)).reshape(B, N, C)

        # reshape to heads: (B, heads, N, head_dim)
        q = q.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        q_rope = q_rope.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k_rope = k_rope.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # linear attention normalization term z: (B, heads, N, 1)
        k_mean = k.mean(dim=-2, keepdim=True)  # (B, heads, 1, head_dim)
        z = 1.0 / (torch.matmul(q, k_mean.transpose(-2, -1)) + self.eps)

        # compute KV: (B, heads, head_dim, head_dim)
        # scale by sqrt(N) for numerical stability
        scale = N ** -0.5
        kv = torch.matmul(k_rope.transpose(-2, -1) * scale, v * scale)

        # output: (B, heads, N, head_dim) -> (B, N, C)
        # output before merging heads: (B, heads, N, head_dim)
        attn_out_heads = torch.matmul(q_rope, kv) * z

        if self.head_mask is not None:
            mask = torch.as_tensor(
                self.head_mask,
                device=attn_out_heads.device,
                dtype=attn_out_heads.dtype)
            if mask.ndim != 1 or mask.numel() != self.num_heads:
                raise ValueError(
                    'head_mask must be a 1D tensor with one value per head, '
                    f'got shape={tuple(mask.shape)}, '
                    f'num_heads={self.num_heads}')
            attn_out_heads = attn_out_heads * mask.view(1, -1, 1, 1)

        # Taylor importance feature cache
        # 保存多头合并前的注意力输出 A
        if getattr(self, "enable_taylor", False) and attn_out_heads.requires_grad:
            attn_out_heads.retain_grad()
            self.taylor_feature = attn_out_heads

        # merge heads: (B, heads, N, head_dim) -> (B, N, C)
        out = attn_out_heads.transpose(1, 2).reshape(B, N, C)

        # LePE branch: apply on v in image space (keeps local detail)
        v_img = v.transpose(1, 2).reshape(B, N, C).reshape(B, H, W, C).permute(0, 3, 1, 2)  # (B,C,H,W)
        lepe_out = self.lepe(v_img).permute(0, 2, 3, 1).reshape(B, N, C)
        out = out + lepe_out

        # drops + proj
        out = self.attn_drop(out)
        out = self.proj(out)
        out = self.proj_drop(out)

        # residual with DropPath
        return identity + self.drop_path(out)


if __name__ == "__main__":
    # Minimal sanity test
    torch.manual_seed(0)
    B, H, W, C = 2, 32, 32, 64
    N = H * W
    x = torch.randn(B, N, C)

    attn = MLLAttention(
        embed_dims=C,
        num_heads=1,
        qkv_bias=True,
        attn_drop=0.0,
        proj_drop=0.1,
        dropout_layer=dict(type="DropPath", drop_prob=0.1),
        rope_base=13000,
        use_v_proj=False,
    )
    y = attn(x, (H, W), identity=x)
    print("OK:", y.shape)
