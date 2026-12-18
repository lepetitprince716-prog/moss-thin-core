"""BF16 LoKr for single and packed linear projections. No device-specific extensions."""
import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit(do_not_specialize=["M"])
    def _joint(X, A, B, OUT, H, M, FCT: tl.constexpr, K: tl.constexpr,
               N: tl.constexpr, STRIDE: tl.constexpr, BN: tl.constexpr):
        # Pack 4, 2 or 1 independent tokens into a block-diagonal 16x16 MMA.
        r = tl.arange(0, 16)
        i = tl.program_id(0) * 16 + r
        j = tl.program_id(1) * BN + tl.arange(0, BN)
        acc = tl.zeros((16, BN), tl.float32)
        for block in range(0, tl.cdiv(K, 32)):
            k = block * 32 + tl.arange(0, 32)
            x = tl.load(X + i[:, None] * K + k[None, :],
                        (i[:, None] < M * FCT) & (k[None, :] < K), 0.)
            b = tl.load(B + j[:, None] * K + k[None, :],
                        (j[:, None] < N) & (k[None, :] < K), 0.)
            acc = tl.dot(x, tl.trans(b), acc)
        h = acc.to(tl.bfloat16)
        ok = (i[:, None] < M * FCT) & (j[None, :] < N)
        tl.store(H + i[:, None] * N + j[None, :], h, ok)
        sub = r % FCT
        a = tl.load(A + sub[:, None] * FCT + sub[None, :],
                    r[:, None] // FCT == r[None, :] // FCT, 0.)
        delta = tl.dot(a, h).to(tl.bfloat16)
        pos = (i // FCT * STRIDE + sub * N)[:, None] + j[None, :]
        tl.store(OUT + pos, delta, ok)

    @triton.jit(do_not_specialize=["M"])
    def _axis_dw1_kernel(DY, A, H, DH, PART, M, FCT: tl.constexpr,
                         N: tl.constexpr, STRIDE: tl.constexpr, BN: tl.constexpr):
        pid = tl.program_id(0)
        cols = tl.cdiv(N, BN)
        r = tl.arange(0, 16)
        sub = r % FCT
        j = pid % cols * BN + tl.arange(0, BN)
        a = tl.load(A + sub[:, None] * FCT + sub[None, :],
                    r[:, None] // FCT == r[None, :] // FCT, 0.)
        acc = tl.zeros((16, 16), tl.float32)
        for step in range(16):
            i = (pid // cols * 16 + step) * 16 + r
            ok = (i[:, None] < M * FCT) & (j[None, :] < N)
            pos = (i // FCT * STRIDE + sub * N)[:, None] + j[None, :]
            dy = tl.load(DY + pos, ok, 0.)
            idx = i[:, None] * N + j[None, :]
            tl.store(DH + idx, tl.dot(tl.trans(a), dy), ok)
            h = tl.load(H + idx, ok, 0.)
            acc = tl.dot(dy, tl.trans(h), acc)
        tl.store(PART + pid * 256 + r[:, None] * 16 + r[None, :], acc)


@torch.library.custom_op("moss::lokr", mutates_args=())
def _lokr(x: Tensor, a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    m, f = x.shape[0], a.shape[1]
    count, n, k = b.shape
    delta = x.new_empty((m, count * f * n))
    h = x.new_empty((count, m * f, n))
    with torch.cuda.device(x.device):
        for i, chunk in enumerate(delta.chunk(count, -1)):
            _joint[(triton.cdiv(m * f, 16), triton.cdiv(n, 64))](
                x, a[i].bfloat16(), b[i], chunk, h[i], m, f, k, n, delta.stride(0), 64,
                enable_fp_fusion=False)
    return delta, h


@_lokr.register_fake
def _fake(x, a, b):
    return (x.new_empty((x.size(0), b.size(0) * a.size(1) * b.size(1))),
            x.new_empty((b.size(0), x.size(0) * a.size(1), b.size(1))))


@torch.library.custom_op("moss::lokr_axis", mutates_args=())
def _axis(dy: Tensor, a: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
    m, f, n = dy.size(0), a.size(0), h.size(1)
    grid = triton.cdiv(m * f, 256) * triton.cdiv(n, 64)
    dh = torch.empty_like(h)
    partial = h.new_empty((grid, 16, 16), dtype=torch.float32)
    with torch.cuda.device(dy.device):
        _axis_dw1_kernel[(grid,)](dy, a.bfloat16(), h, dh, partial, m, f, n,
                                  dy.stride(0), 64, enable_fp_fusion=False)
    return dh, _reduce_dw1(partial, f)


def _reduce_dw1(partial, f):
    # Cross-token blocks do not contribute to the shared W1 gradient.
    blocks = partial.sum(0).view(16 // f, f, 16 // f, f)
    return blocks.diagonal(dim1=0, dim2=2).sum(-1)


@_axis.register_fake
def _fake_axis(dy, a, h):
    return torch.empty_like(h), torch.empty_like(a, dtype=torch.float32)


def _setup(ctx, inputs, output):
    ctx.mark_non_differentiable(output[1])
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*inputs, output[1])


def _backward(ctx, dy, _):
    x, a, b, h = ctx.saved_tensors
    dy = dy.contiguous()
    dx = None
    da, db = [], []
    for i, chunk in enumerate(dy.chunk(b.size(0), -1)):
        dh, grad = _axis(chunk, a[i], h[i])
        da.append(grad)
        db.append(dh.T @ x.view(-1, b.size(2)))
        if ctx.needs_input_grad[0]:
            part = dh @ b[i]
            dx = part if dx is None else dx + part
    return dx.view_as(x) if dx is not None else None, torch.stack(da), torch.stack(db)


_lokr.register_autograd(_backward, setup_context=_setup)


def linear(layer, x):
    """Use eager math for non-BF16 inputs, unsupported shapes and trainable gates."""
    # Preserve the native Q/K/V split feeding compiled RMSNorm and RoPE.
    if torch.compiler.is_compiling() and len(layer.names) > 1:
        return layer._eager(x)
    base, gate = layer.base, layer.gate_buf
    out_features = base.out_features if hasattr(base, "codes") else base.weight.size(0)
    base_dtype = x.dtype if hasattr(base, "codes") else base.weight.dtype
    w1, w2, f = layer.w1_list, layer.w2_list, layer.factor
    if (triton is None or not x.is_cuda or x.dtype != torch.bfloat16
            or base.bias is not None or x.numel() == 0
            or base_dtype != x.dtype or gate.requires_grad or gate.ndim != 0
            or f not in (4, 8, 16) or w1[0].shape != (f, f)
            or out_features != len(w1) * f * w2[0].size(0)
            or torch.cuda.get_device_capability(x.device)[0] < 8):
        return layer._eager(x)

    def pack(weights, dtype):
        if len(weights) == 1:
            return weights[0].to(dtype).contiguous().unsqueeze(0)
        return torch.stack([w.to(dtype) for w in weights])

    # Keep the projection, gate and residual visible to the same graph as ordinary LoKr.
    base = layer.base(x)
    delta, _ = _lokr(x.reshape(-1, x.size(-1)).contiguous(), pack(w1, torch.float32),
                     pack(w2, x.dtype))
    return base + delta.view_as(base) * gate.to(x.dtype)
