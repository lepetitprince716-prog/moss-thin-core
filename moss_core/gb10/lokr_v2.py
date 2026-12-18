"""BF16 factor-eight LoKr projections without a saved W2 activation.

Inputs are [M, width] or [1, M, width]. The reverse passes can write dH
directly into a packed weight GEMM operand: dW2 = dH.T @ X.view(-1, K).
"""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    from .fast5 import _situ_grad

    @triton.jit
    def _block(w1):
        r = tl.arange(0, 16)
        return tl.load(w1 + (r % 8)[:, None] * 8 + (r % 8)[None, :],
                       r[:, None] // 8 == r[None, :] // 8, 0.)

    @triton.jit
    def _pairs(a, R: tl.constexpr, C: tl.constexpr):
        # Each column belongs to one token pair, never two halves of one token.
        tiles = tl.reshape(a, (R // 16, 16, C))
        return tl.reshape(tl.permute(tiles, (1, 0, 2)), (16, R // 16 * C))

    @triton.jit
    def _rows(a, R: tl.constexpr, C: tl.constexpr):
        tiles = tl.reshape(a, (16, R // 16, C))
        return tl.reshape(tl.permute(tiles, (1, 0, 2)), (R, C))

    @triton.jit
    def _epilogue(acc, w1, base, out, i, j, m, N: tl.constexpr, SB: tl.constexpr,
                  SO: tl.constexpr, R: tl.constexpr, C: tl.constexpr, pre_scale=None, base_scale=None):
        h = _pairs(acc.to(tl.bfloat16), R, C)
        delta = _rows(tl.dot(_block(w1), h).to(tl.bfloat16), R, C)
        col = (i % 8 * N)[:, None] + j[None, :]
        b = tl.load(base + (i // 8 * SB)[:, None] + col, i[:, None] < m * 8, 0.)
        if base_scale is not None:
            b = (b.to(tl.float32) * tl.load(base_scale)).to(tl.bfloat16)
        y = (b.to(tl.float32) + delta.to(tl.float32)).to(tl.bfloat16)
        if out is not None:
            ptr = out + (i // 8 * SO)[:, None] + col
            if pre_scale is not None:
                # The SiTU reverse owns the identical 8-token x 128-column
                # slab, including both halves. Forward still consumes BF16.
                f = y.to(tl.float32)
                scale = tl.div_rn(tl.maximum(tl.max(tl.abs(f)), 1e-12), 448.)
                tl.store(pre_scale + tl.program_id(0), scale)
                tl.store(ptr, f / scale, i[:, None] < m * 8)
            else:
                tl.store(ptr, y, i[:, None] < m * 8)
        return y

    @triton.jit
    def _publish_peak(y, mask, peak):
        # Mask incomplete token pairs before reducing the BF16 operand.
        f = y.to(tl.float32)
        bits = tl.abs(f).to(tl.int32, bitcast=True)
        tl.atomic_max(peak.to(tl.pointer_type(tl.int32)), tl.max(tl.where(mask, bits, 0)), sem="relaxed")

    @triton.jit
    def _qkv_h(x0, x1, x2, wb, j, K: tl.constexpr, D: tl.constexpr):
        p = j[:, None] * K + tl.arange(0, D)[None, :]
        h = tl.dot(x0, tl.trans(tl.load(wb + p)))
        h = tl.dot(x1, tl.trans(tl.load(wb + p + D)), h)
        return tl.dot(x2, tl.trans(tl.load(wb + p + 2 * D)), h)

    @triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
    def _joint_kernel(X, A, B, AK, BK, AV, BV, BASE, OUT, ACTIVE, T0, T1,
                      PRE_SCALE, PEAK, BASE_SCALE, M,
                      K: tl.constexpr, N: tl.constexpr, SB: tl.constexpr,
                      R: tl.constexpr, C: tl.constexpr, D: tl.constexpr,
                      QKV: tl.constexpr, SITU: tl.constexpr):
        pid = tl.program_id(0)
        if QKV:
            # Keep the whole input slab live across all nine output tiles.
            i = pid * R + tl.arange(0, R)
            off = i[:, None] * K + tl.arange(0, D)[None, :]
            x0 = tl.load(X + off, i[:, None] < M * 8, 0.)
            x1 = tl.load(X + off + D, i[:, None] < M * 8, 0.)
            x2 = tl.load(X + off + 2 * D, i[:, None] < M * 8, 0.)
            for tile in range(0, 3 * (N // C)):
                branch = tile // (N // C)
                wa = tl.where(branch == 0, A, tl.where(branch == 1, AK, AV))
                wb = tl.where(branch == 0, B, tl.where(branch == 1, BK, BV))
                j = tile % (N // C) * C + tl.arange(0, C)
                h = _qkv_h(x0, x1, x2, wb, j, K, D)
                col = branch * 8 * N
                _epilogue(h, wa, BASE + col, OUT + col, i, j, M, N, SB, 24 * N, R, C, None, BASE_SCALE)
        else:
            start = pid // (N // C) * R
            i = start + tl.arange(0, R)
            j = pid % (N // C) * C + tl.arange(0, C)
            q = tl.zeros((R, C), tl.float32)
            for offset in range(0, K, D):
                k = offset + tl.arange(0, D)
                x = tl.load(X + i[:, None] * K + k[None, :], i[:, None] < M * 8, 0.)
                pos = j[:, None] * K + k[None, :]
                q = tl.dot(x, tl.trans(tl.load(B + pos)), q)
            y = _epilogue(q, A, BASE, OUT, i, j, M, N, SB, 8 * N, R, C, PRE_SCALE, BASE_SCALE)
            if SITU:
                up, gate = tl.split(tl.permute(tl.reshape(y, (R // 8, 2, 4, C)), (0, 2, 3, 1)))
                left = tl.reshape(up, (R // 2, C)).to(tl.uint16, bitcast=True).to(tl.int32)
                right = tl.reshape(gate, (R // 2, C)).to(tl.uint16, bitcast=True).to(tl.int32)
                act = tl.load(T0 + left).to(tl.float32) * tl.load(T1 + right).to(tl.float32)
                row = start // 2 + tl.arange(0, R // 2)
                pos = row[:, None] * N + j[None, :]
                act_bf = act.to(tl.bfloat16)
                tl.store(ACTIVE + pos, act_bf, row[:, None] < M * 4)
                if PEAK is not None:
                    _publish_peak(act_bf, row[:, None] < M * 4, PEAK)

    @triton.jit
    def _axis(h, dy, wt, acc, R: tl.constexpr, C: tl.constexpr):
        g = _pairs(dy, R, C)
        dh = _rows(tl.dot(wt, g).to(tl.bfloat16), R, C)
        # Batch independent pairs instead of replicating a long K operand per warp.
        dg = tl.reshape(dy, (R // 16, 16, C))
        ht = tl.permute(tl.reshape(h.to(tl.bfloat16), (R // 16, 16, C)), (0, 2, 1))
        acc = tl.dot(dg, ht, acc)
        return dh, acc

    @triton.jit
    def _store_diagonal(part, pid, acc):
        r = tl.arange(0, 16)
        # Off-diagonal 8x8 blocks are cross-token products.
        tl.store(part + pid * 128 + r[:, None] * 8 + r[None, :] % 8, tl.sum(acc, 0),
                 r[:, None] // 8 == r[None, :] // 8)

    @triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
    def _remat_kernel(X, DY, W1, W2, DH, PART, PRE, DA, PRE_SCALE, PEAK,
                      M, K: tl.constexpr, N: tl.constexpr,
                      SY: tl.constexpr, SH: tl.constexpr, R: tl.constexpr, C: tl.constexpr, D: tl.constexpr):
        pid = tl.program_id(0)
        start = pid // (N // C) * R
        i = start + tl.arange(0, R)
        j = pid % (N // C) * C + tl.arange(0, C)
        ok = i[:, None] < M * 8
        h = tl.zeros((R, C), tl.float32)
        for offset in range(0, K, D):
            k = offset + tl.arange(0, D)
            x = tl.load(X + i[:, None] * K + k[None, :], ok, 0.)
            w = tl.load(W2 + j[:, None] * K + k[None, :])
            h = tl.dot(x, tl.trans(w), h)
        pos = (i // 8 * SY + i % 8 * N)[:, None] + j[None, :]
        if PRE is not None:
            # One token spans four up and four gate rows. Emit dY for the
            # frozen GEMM and consume the same rounded tile for both factors.
            u = start // 2 + tl.arange(0, R // 2)
            mask = u[:, None] < M * 4
            off = ((u // 4 * 8 + u % 4) * N)[:, None] + j[None, :]
            up = tl.load(PRE + off, mask, 0.).to(tl.float32)
            gate = tl.load(PRE + off + 4 * N, mask, 0.).to(tl.float32)
            if PRE_SCALE is not None:
                scale = tl.load(PRE_SCALE + pid)
                up = (up * scale).to(tl.bfloat16).to(tl.float32)
                gate = (gate * scale).to(tl.bfloat16).to(tl.float32)
            da = tl.load(DA + u[:, None] * N + j[None, :], mask, 0.).to(tl.float32)
            left, right = _situ_grad(up, gate, da)
            halves = tl.reshape(tl.join(left, right), (R // 8, 4, C, 2))
            dy = tl.reshape(tl.permute(halves, (0, 3, 1, 2)), (R, C))
            tl.store(DY + pos, dy, ok)
            if PEAK is not None:
                _publish_peak(dy, ok, PEAK)
        else:
            dy = tl.load(DY + pos, ok, 0.)
        partial = tl.zeros((R // 16, 16, 16), tl.float32)
        dh, acc = _axis(h, dy, tl.trans(_block(W1)), partial, R, C)
        tl.store(DH + i[:, None] * SH + j[None, :], dh, ok)
        _store_diagonal(PART, pid, acc)


def _check(x, w1, w2, y, count=1):
    if triton is None or not x.is_cuda:
        raise RuntimeError("LoKr v2 requires CUDA and Triton")
    n, k = w2.shape
    if (k, n) not in ((384, 384), (384, 2048), (1024, 384)) or w1.shape != (8, 8):
        raise ValueError("Expected factor-eight MOSS weights")
    if (x.ndim not in (2, 3) or x.shape[:-2] not in ((), (1,)) or x.size(-2) == 0
            or x.size(-1) != 8 * k or y.shape != (*x.shape[:-1], count * 8 * n)):
        raise ValueError("Incompatible projection shapes")
    if not all(t.is_contiguous() for t in (x, w1, w2)) or y.stride(-1) != 1:
        raise ValueError("Only the token stride of the output-side input may be non-contiguous")
    if any(t.device != x.device or t.dtype != torch.bfloat16 for t in (x, w1, w2, y)):
        raise ValueError("Expected BF16 tensors on one device")
    return x.size(-2), n, k


def kron_joint_v2(x, w1, w2, base, tbl=None, *, inplace=False, save_pre=True,
                  save_pre_fp8=False, active_quant=None, base_scale=None):
    """Return (base + adapter, pre_scale, active) without saving H.

    Pass three W1 and three W2 tensors in Q,K,V order for a packed projection.
    Supply the two BF16 SiTU tables for a fused up/gate activation. When
    replaying, save_pre=False returns only the activation and skips the
    preactivation store. With save_pre_fp8 the first two outputs are E4M3
    codes and tile scales. A scalar base_scale rescales the frozen projection
    before BF16 addition. Use inplace only with a disposable base GEMM result.
    """
    packed = isinstance(w1, (tuple, list))
    if packed:
        (a, ak, av), (b, bk, bv) = w1, w2
        m, n, k = _check(x, a, b, base, 3)
        if (k, n) != (384, 384):
            raise ValueError("Packed QKV requires three 3072-wide branches")
        _check(x, ak, bk, base, 3)
        _check(x, av, bv, base, 3)
    else:
        a, b = w1, w2
        ak = bk = av = bv = None
        m, n, k = _check(x, a, b, base)
    active = None
    t0 = t1 = None
    if tbl is not None:
        t0, t1 = tbl
        if n != 2048 or any(t.dtype != torch.bfloat16 or t.device != x.device or t.shape != (65536,)
                            or not t.is_contiguous() for t in tbl):
            raise ValueError("Expected two contiguous BF16 SiTU lookup tables for up/gate")
        active = base.new_empty((*x.shape[:-1], 4 * n))
    if not save_pre and tbl is None:
        raise ValueError("Discarding the preactivation requires SiTU tables")
    if inplace and not base.is_contiguous():
        raise ValueError("In-place output requires a contiguous base")
    r, c, d = 64, 128, 128 if packed else 32
    grid = triton.cdiv(m * 8, r) * (1 if packed else n // c)
    if save_pre_fp8:
        if tbl is None or not save_pre:
            raise ValueError("FP8 storage requires a saved SiTU preactivation")
        out = x.new_empty(base.shape, dtype=torch.float8_e4m3fn)
        pre_scale = x.new_empty(grid, dtype=torch.float32)
    else:
        out = (base if inplace else base.new_empty(base.shape)) if save_pre else None
        pre_scale = None
    peak = None if active_quant is None else active_quant.begin(active)
    with torch.cuda.device(x.device):
        _joint_kernel[(grid,)](x, a, b, ak, bk, av, bv, base, out, active, t0, t1,
                               pre_scale, peak, base_scale, m,
                               k, n, base.stride(-2), r, c, d, packed, tbl is not None,
                               num_warps=8 if packed else 4, num_stages=1 if packed else 3,
                               enable_fp_fusion=False)
    return out, pre_scale, active


def _remat(x, dy, w1, w2, dh=None, pre=None, da=None, pre_scale=None, dy_quant=None):
    m, n, k = _check(x, w1, w2, dy)
    r, c, d = (64, 128, 32) if n == 2048 else (64, 64, 64)
    grid = triton.cdiv(m * 8, r) * (n // c)
    if pre_scale is not None and (pre_scale.shape != (grid,) or pre_scale.device != x.device
                                  or pre_scale.dtype != torch.float32 or not pre_scale.is_contiguous()):
        raise ValueError("Expected one FP32 preactivation scale per SiTU tile")
    peak = None if dy_quant is None else dy_quant.begin(dy)
    if dh is None:
        dh = x.new_empty(dy.shape)
        stride = n
    else:
        if (dh.shape != (m * 8, n) or dh.stride() != (3 * n, 1)
                or dh.device != x.device or dh.dtype != x.dtype):
            raise ValueError("Expected an [M*8, N] column slice of packed QKV dH")
        stride = 3 * n
    part = x.new_empty((grid * 2, 8, 8), dtype=torch.float32)
    with torch.cuda.device(x.device):
        # Spread the live SiTU intermediates over eight warps without
        # changing the tile boundaries of the dW1 reduction.
        _remat_kernel[(grid,)](x, dy, w1, w2, dh, part, pre, da, pre_scale, peak,
                               m, k, n, dy.stride(-2), stride, r, c, d,
                               num_warps=8 if pre is not None else 4, num_stages=3, enable_fp_fusion=False)
    return dh, part.sum(0).bfloat16()


def fused_remat_axis_dw1(x, dy, w1, w2, *, dh_out=None):
    """Return (dH, dW1), optionally writing dH into a packed [M*8, 3*N] column slice."""
    return _remat(x, dy, w1, w2, dh_out)


def fused_situ_remat_axis_dw1(x, pre, da, w1, w2, *, pre_scale=None, dy_quant=None):
    """Fuse the SiTU derivative into up/gate rematerialization, returning (dY, dH, dW1)."""
    if (pre.shape != (*x.shape[:-1], 16384) or da.shape != (*x.shape[:-1], 8192)
            or pre.dtype != (x.dtype if pre_scale is None else torch.float8_e4m3fn)
            or da.dtype != x.dtype or any(t.device != x.device or not t.is_contiguous() for t in (pre, da))):
        raise ValueError("Expected contiguous up/gate preactivations and SiTU gradients")
    dy = x.new_empty(pre.shape)
    return dy, *_remat(x, dy, w1, w2, pre=pre, da=da, pre_scale=pre_scale, dy_quant=dy_quant)
