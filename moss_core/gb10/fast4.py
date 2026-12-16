"""Blackwell GB10 (sm_121) fused fast4 LoKr (factor=8) forward/backward kernels for MOSS-Image-Base.

Stacks three optimizations over bit-exact fast3 for resident BF16 DiT training:
1. Fused `_axis_dw1_kernel` Triton pass: computes dH = W1^T @ dY and 8x8 FP32 dW1 partials in one
   kernel (eliminating intermediate pack traffic and legacy WMMA batched matmuls).
2. Fused base_dx + adapter_dx via in-place cuBLAS `addmm_` (beta=1.0), removing separate BF16
   residual add kernels across all block projections.
3. Native PyTorch FlashAttention backward (`SDPBackend.FLASH_ATTENTION`), while keeping bit-exact
   deterministic `fast3` separately available for strict parity checks.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # Allow CPU-only import/tests without Triton installed
    triton = None
    tl = None


if triton is not None:
    @triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
    def _axis_dw1_kernel(
        DY,
        W1,
        H,
        DH,
        PART,
        M,
        D: tl.constexpr,
        SDY: tl.constexpr,
        SDH: tl.constexpr,
        BN: tl.constexpr,
        CHUNK_PAIRS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_col_blocks = D // BN
        col_blk = pid % n_col_blocks
        row_blk = pid // n_col_blocks

        row = tl.arange(0, 16)
        sub = row % 8
        tok_off = row // 8
        j = col_blk * BN + tl.arange(0, BN)

        w = tl.load(
            W1 + sub[:, None] * 8 + sub[None, :],
            mask=(row[:, None] // 8) == (row[None, :] // 8),
            other=0.0,
        )
        w_t = tl.trans(w)

        acc = tl.zeros((16, 16), tl.float32)
        base_tok = row_blk * (CHUNK_PAIRS * 2)

        for step in range(0, CHUNK_PAIRS):
            tok = base_tok + step * 2 + tok_off
            mask = tok[:, None] < M
            dy_t = tl.load(DY + (tok * SDY + sub * D)[:, None] + j[None, :], mask=mask, other=0.0)
            dh_t = tl.dot(w_t, dy_t, out_dtype=tl.float32).to(tl.bfloat16)
            tl.store(DH + (tok * SDH + sub * D)[:, None] + j[None, :], dh_t, mask=mask)
            h_t = tl.load(H + ((sub * M + tok) * D)[:, None] + j[None, :], mask=mask, other=0.0)
            acc = tl.dot(dy_t, tl.trans(h_t), acc=acc, out_dtype=tl.float32)

        r16 = tl.arange(0, 16)
        tl.store(PART + pid * 256 + r16[:, None] * 16 + r16[None, :], acc)


def axis_dw1(dy: torch.Tensor, w1: torch.Tensor, h: torch.Tensor, chunk_pairs: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    if triton is None or not dy.is_cuda:
        raise RuntimeError("axis_dw1 requires CUDA + Triton")
    m, n = dy.shape[1:]
    d = n // 8
    bn = 128
    dh = dy.new_empty((1, m, n))
    n_row_blocks = triton.cdiv(m, chunk_pairs * 2)
    n_col_blocks = d // bn
    grid = n_row_blocks * n_col_blocks
    part = torch.empty((grid, 16, 16), device=dy.device, dtype=torch.float32)
    _axis_dw1_kernel[(grid,)](
        dy,
        w1,
        h,
        dh,
        part,
        m,
        d,
        dy.stride(1),
        dh.stride(1),
        bn,
        chunk_pairs,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
    )
    s = part.sum(0)
    dw1 = (s[:8, :8] + s[8:, 8:]).to(torch.bfloat16)
    return dh, dw1


def make_fast4_forward(model, *, use_flash: bool = True, fuse_dw1: bool = True, fuse_dx: bool = True, chunk_pairs: int = 16):
    """Build a fused fast4 LoKr forward/backward callable on top of moss_core.gb10."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from . import ops
    from .fast import joined_forward
    from .ffn_tile import tables
    from .kron import axis
    from .kron_joint import fused

    class _BranchFast4(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w1, w2, wbase):
            base = F.linear(x, wbase)
            y, pack, _ = fused(x, w1, w2, base)
            ctx.save_for_backward(x, w1, w2, pack, wbase)
            return y

        @staticmethod
        def backward(ctx, dy):
            x, w1, w2, h, wbase = ctx.saved_tensors
            m = x.size(1)
            if fuse_dw1:
                dh, dw1 = axis_dw1(dy, w1, h, chunk_pairs)
            else:
                dh, grad = axis(dy, w1)
                dw1 = torch.bmm(grad, h.transpose(1, 2)).view(8, 8)
            dh_2d = dh.view(-1, w2.size(0))
            dw2 = dh_2d.T @ x.view(-1, w2.size(1))
            dx = None
            if ctx.needs_input_grad[0]:
                if fuse_dx:
                    dx = (dh_2d @ w2).view(m, -1)
                    dx.addmm_(dy.contiguous().view(m, -1), wbase, beta=1.0, alpha=1.0)
                    dx = dx.view_as(x)
                else:
                    dx = (dh_2d @ w2).view_as(x) + torch.matmul(dy, wbase)
            return dx, dw1, dw2, None

    class _KronUpFast4(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w1, w2, wbase, tbl):
            base = F.linear(x, wbase)
            pre, pack, active = fused(x, w1, w2, base, tbl)
            ctx.save_for_backward(x, w1, w2, pack, pre, wbase)
            return active

        @staticmethod
        def backward(ctx, dactive):
            x, w1, w2, h, pre, wbase = ctx.saved_tensors
            m = x.size(1)
            dy = torch.empty_like(pre)
            ops.call("situ", [pre, dactive.contiguous(), dy], m)
            if fuse_dw1:
                dh, dw1 = axis_dw1(dy, w1, h, chunk_pairs)
            else:
                dh, grad = axis(dy, w1)
                dw1 = torch.bmm(grad, h.transpose(1, 2)).view(8, 8)
            dh_2d = dh.view(-1, w2.size(0))
            dw2 = dh_2d.T @ x.view(-1, w2.size(1))
            dx = None
            if ctx.needs_input_grad[0]:
                if fuse_dx:
                    dx = (dh_2d @ w2).view(m, -1)
                    dx.addmm_(dy.view(m, -1), wbase, beta=1.0, alpha=1.0)
                    dx = dx.view_as(x)
                else:
                    dx = (dh_2d @ w2).view_as(x) + torch.matmul(dy, wbase)
            return dx, dw1, dw2, None, None

    class _PackedKronFast4(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, wbase, *weights):
            base = F.linear(x, wbase)
            out = torch.empty_like(base)
            packs = []
            for i, (b, y) in enumerate(zip(base.chunk(3, -1), out.chunk(3, -1))):
                w1, w2 = weights[2 * i : 2 * i + 2]
                _, pack, _ = fused(x, w1, w2, b, out=y)
                packs.append(pack)
            ctx.save_for_backward(x, wbase, *weights, *packs)
            return out

        @staticmethod
        def backward(ctx, dy):
            x, wbase, *data = ctx.saved_tensors
            m = x.size(1)
            gs = dy.chunk(3, -1)
            x_2d = x.view(-1, 384)
            need_dx = ctx.needs_input_grad[0]
            dx = None
            dx_8 = None
            if need_dx and fuse_dx:
                dx = torch.mm(dy.contiguous().view(m, 9216), wbase)
                dx_8 = dx.view(m * 8, 384)
            weights = [None] * 6
            for i in (2, 1, 0):
                w1, w2 = data[2 * i : 2 * i + 2]
                if fuse_dw1:
                    dh_i, da = axis_dw1(gs[i], w1, data[6 + i], chunk_pairs)
                else:
                    dh_i, grad = axis(gs[i], w1)
                    da = torch.bmm(grad, data[6 + i].transpose(1, 2)).view(8, 8)
                dh_2d = dh_i.view(-1, 384)
                db = dh_2d.T @ x_2d
                weights[2 * i : 2 * i + 2] = da, db
                if need_dx:
                    if fuse_dx:
                        dx_8.addmm_(dh_2d, w2, beta=1.0, alpha=1.0)
                    else:
                        part = (dh_2d @ w2).view_as(x)
                        dx = part if dx is None else dx + part
            if need_dx:
                dx = dx.view_as(x) if fuse_dx else dx + torch.matmul(dy, wbase)
            return dx, None, *weights

    table = tables()

    def proj(x, layer):
        assert x.is_contiguous() and x.dtype == torch.bfloat16 and layer.factor == 8
        if len(layer.names) == 1:
            return _BranchFast4.apply(x, layer.w1_list[0].bfloat16(), layer.w2_list[0].bfloat16(), layer.base.weight)
        weights = [t.bfloat16() for pair in zip(layer.w1_list, layer.w2_list) for t in pair]
        return _PackedKronFast4.apply(x, layer.base.weight, *weights)

    def ffn(y, p):
        u, d = p["ffn_up_gate"], p["ffn_down"]
        active = _KronUpFast4.apply(y, u.w1_list[0].bfloat16(), u.w2_list[0].bfloat16(), u.base.weight, table)
        return proj(active, d)

    def forward(z, t, text):
        if use_flash:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                return joined_forward(model, proj, ffn, True, z, t, text)
        return joined_forward(model, proj, ffn, False, z, t, text)

    return forward
