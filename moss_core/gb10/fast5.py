"""Resident f8 LoKr with in-place residuals and a fused SiTU reverse."""
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:
    triton = None


def situ_backward_ref(hidden, gate, dactive):
    """Derivative in the operation order of the BF16 CUDA SiTU kernel."""
    th, tg, sig = (hidden / 25).tanh(), (gate / 4).tanh(), gate.sigmoid()
    left, right = 4 * tg, 25 * th
    dp = dactive * right
    dh = dactive * (left * sig) * 25 * (1 - th * th) / 25
    dg = dp * sig * 4 * (1 - tg * tg) / 4 + dp * left * (1 - sig) * sig
    return dh, dg


if triton is not None:
    @triton.jit
    def _bf(x):
        return x.to(tl.bfloat16).to(tl.float32)

    @triton.jit
    def _situ_grad(up, gate, d):
        th = _bf(libdevice.tanh(_bf(up * (1. / 25.))))
        tg = _bf(libdevice.tanh(_bf(gate * .25)))
        sig = _bf(tl.div_rn(1., 1. + libdevice.exp(-gate)))
        left = _bf(4. * tg)
        dp = _bf(d * _bf(25. * th))
        dh = _bf(_bf(_bf(d * _bf(left * sig)) * 25.) * _bf(1. - _bf(th * th)))
        dg = _bf(_bf(_bf(dp * sig) * 4.) * _bf(1. - _bf(tg * tg)))
        ds = _bf(_bf(_bf(dp * left) * _bf(1. - sig)) * sig)
        return (dh * (1. / 25.)).to(tl.bfloat16), (_bf(dg * .25) + ds).to(tl.bfloat16)

    @triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
    def _situ_axis_dw1_kernel(PRE, DA, W1, H, DY, DH, PART, M,
                              BN: tl.constexpr, PAIRS: tl.constexpr):
        pid = tl.program_id(0)
        r = tl.arange(0, 16)
        u = tl.arange(0, 8)
        j = pid % (2048 // BN) * BN + tl.arange(0, BN)
        w = tl.load(W1 + (r % 8)[:, None] * 8 + (r % 8)[None, :],
                    (r // 8)[:, None] == (r // 8)[None, :], 0.)
        acc = tl.zeros((16, 16), tl.float32)
        for step in range(PAIRS):
            start = (pid // (2048 // BN) * PAIRS + step) * 2
            t = start + u // 4
            mask = t[:, None] < M
            off = (t * 16384 + u % 4 * 2048)[:, None] + j[None, :]
            up = tl.load(PRE + off, mask, 0.).to(tl.float32)
            gate = tl.load(PRE + off + 8192, mask, 0.).to(tl.float32)
            da = tl.load(DA + (start * 4 + u)[:, None] * 2048 + j[None, :], mask, 0.)
            left, right = _situ_grad(up, gate, da.to(tl.float32))
            # [token, sub, col, half] -> [token, half, sub, col].
            pair = tl.reshape(tl.join(left, right), (2, 4, BN, 2))
            dy = tl.reshape(tl.permute(pair, (0, 3, 1, 2)), (16, BN))
            tok = start + r // 8
            ok = tok[:, None] < M
            idx = (start * 8 + r)[:, None] * 2048 + j[None, :]
            tl.store(DY + idx, dy, ok)
            tl.store(DH + idx, tl.dot(tl.trans(w), dy), ok)
            h = tl.load(H + ((r % 8 * M + tok) * 2048)[:, None] + j[None, :], ok, 0.)
            acc = tl.dot(dy, tl.trans(h), acc)
        tl.store(PART + pid * 256 + r[:, None] * 16 + r[None, :], acc)


def situ_axis_dw1(pre, dactive, w1, h):
    m = pre.size(1)
    assert pre.shape == (1, m, 16384) and dactive.shape == (1, m, 8192)
    assert w1.shape == (8, 8) and h.shape == (1, 8, m * 2048)
    assert all(t.is_cuda and t.device == pre.device and t.dtype == torch.bfloat16
               and t.is_contiguous() for t in (pre, dactive, w1, h))
    dy, dh = torch.empty_like(pre), torch.empty_like(pre)
    grid = triton.cdiv(m, 32) * 16
    partial = pre.new_empty((grid, 16, 16), dtype=torch.float32)
    _situ_axis_dw1_kernel[(grid,)](pre, dactive, w1, h, dy, dh, partial, m, 128, 16,
                                  num_warps=4, num_stages=2, enable_fp_fusion=False)
    s = partial.sum(0)
    return dy, dh, (s[:8, :8] + s[8:, 8:]).bfloat16()


def make_fast5_forward(model, *, sdpa_backend="flash"):
    from ..hw_caps import attention_context

    from .fast import joined_forward
    from .fast4 import axis_dw1
    from .ffn_tile import tables
    from .kron_joint import fused

    table = tables()

    def finish(ctx, x, w2, weight, dy, dh, dw1):
        flat = dh.view(-1, w2.size(0))
        dw2 = flat.T @ x.view(-1, w2.size(1))
        dx = None
        if ctx.needs_input_grad[0]:
            dx = (flat @ w2).view_as(x)
            dx.view(x.size(1), -1).addmm_(dy.reshape(x.size(1), -1), weight)
        return dx, dw1, dw2, None

    class _BranchFast5(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w1, w2, weight):
            base = F.linear(x, weight)
            y, h, _ = fused(x, w1, w2, base, out=base)
            ctx.save_for_backward(x, w1, w2, h, weight)
            return y

        @staticmethod
        def backward(ctx, dy):
            x, w1, w2, h, weight = ctx.saved_tensors
            return finish(ctx, x, w2, weight, dy, *axis_dw1(dy, w1, h))

    class _KronUpFast5(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w1, w2, weight):
            base = F.linear(x, weight)
            pre, h, active = fused(x, w1, w2, base, table, out=base)
            # Save the completed preactivation, not the original linear result.
            ctx.save_for_backward(x, w1, w2, h, pre, weight)
            return active

        @staticmethod
        def backward(ctx, dactive):
            x, w1, w2, h, pre, weight = ctx.saved_tensors
            return finish(ctx, x, w2, weight, *situ_axis_dw1(pre, dactive.contiguous(), w1, h))

    class _PackedKronFast5(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, *weights):
            base = F.linear(x, weight)
            packs = []
            for i, chunk in enumerate(base.chunk(3, -1)):
                _, h, _ = fused(x, *weights[2*i:2*i+2], chunk, out=chunk)
                packs.append(h)
            ctx.save_for_backward(x, weight, *weights, *packs)
            return base

        @staticmethod
        def backward(ctx, dy):
            x, weight, *data = ctx.saved_tensors
            chunks = dy.chunk(3, -1)
            dx = None
            if ctx.needs_input_grad[0]:
                dx = (dy.reshape(-1, 9216) @ weight).view_as(x)
            grads = [None] * 6
            for i in (2, 1, 0):
                w1, w2 = data[2*i:2*i+2]
                dh, da = axis_dw1(chunks[i], w1, data[6 + i])
                flat = dh.view(-1, 384)
                grads[2*i:2*i+2] = da, flat.T @ x.view(-1, 384)
                if dx is not None:
                    dx.view(-1, 384).addmm_(flat, w2)
            return dx, None, *grads

    def proj(x, layer):
        assert layer.factor == 8
        weights = [w.bfloat16() for pair in zip(layer.w1_list, layer.w2_list) for w in pair]
        if len(layer.names) == 1:
            return _BranchFast5.apply(x, *weights, layer.base.weight)
        return _PackedKronFast5.apply(x, layer.base.weight, *weights)

    def ffn(y, p):
        up = p["ffn_up_gate"]
        active = _KronUpFast5.apply(y, up.w1_list[0].bfloat16(), up.w2_list[0].bfloat16(), up.base.weight)
        return proj(active, p["ffn_down"])

    def forward(z, t, text):
        with attention_context(sdpa_backend):
            return joined_forward(model, proj, ffn, True, z, t, text)

    return forward
