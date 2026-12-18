"""Dual-packed frozen NVFP4 projections with input gradients only."""

import torch
from torch import Tensor, nn

from .hw_caps import detect_device_caps, hardware, require_nvfp4

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    from .fp8_base import _mx_offset

    @triton.jit
    def _sr_bits(v, idx, seed):
        # Mix the stream *before* hashing the counter. Adjacent steps must
        # not simply shift the same sequence one element to the left.
        h = idx.to(tl.uint32) ^ (seed.to(tl.uint32) * 0x9E3779B9).to(tl.uint32)
        h = ((h ^ (h >> 16)) * 0x7FEB352D).to(tl.uint32)
        h = ((h ^ (h >> 15)) * 0x846CA68B).to(tl.uint32)
        u = ((h ^ (h >> 16)) >> 8).to(tl.float32) * (1. / 16777216.)
        # Fractional code position between adjacent E2M1 magnitudes.
        a = tl.abs(v)
        pos = tl.where(a < 2., 2. * a, tl.where(a < 4., a + 2., .5 * a + 4.))
        low = tl.floor(pos)
        bits = (low + (u < pos - low).to(tl.float32)).to(tl.int32)
        return tl.minimum(bits, 7) | tl.where(v < 0., 8, 0)

    @triton.jit
    def _pack_nvfp4(X, Q, S, G, PEAK, SEED, H, HS, groups, C: tl.constexpr, B: tl.constexpr,
                    SQUARE: tl.constexpr, SR: tl.constexpr):
        pid = tl.program_id(0)
        if SQUARE:
            # One program owns a 16x16 tile. Its 16 identical scales still
            # use the 1x16 hardware layout, including for the transposed pack.
            g = (pid // C * 16 + tl.arange(0, B)) * C + pid % C
        else:
            g = pid * B + tl.arange(0, B)
        idx = g[:, None] * 16 + tl.arange(0, 16)[None, :]
        x = tl.load(X + idx, g[:, None] < groups, 0.).to(tl.float32)
        if PEAK is not None:
            peak = tl.load(PEAK)
            global_scale = tl.div_rn(tl.where(peak < 1.e-30, 1.e-30, peak), 2688.)
            if pid == 0:
                tl.store(G, global_scale)
        else:
            global_scale = tl.load(G)
        if H is not None:
            # The LoKr branch consumes a different encoding of this same X.
            hs = tl.div_rn(tl.where(peak < 1.e-12, 1.e-12, peak), 448.)
            if pid == 0:
                tl.store(HS, hs)
            tl.store(H + idx, x / hs, g[:, None] < groups)
        local = tl.max(tl.abs(x), 1)
        if SQUARE:
            local = tl.max(local, 0) + tl.zeros((B,), tl.float32)
        # Round the dequant scale *before* encoding nibbles. For SR a
        # nearest scale rounded down could clip the peak, biasing its mean.
        target = tl.clamp(tl.div_rn(local, 6. * global_scale), 0.001953125, 448.)
        s = target.to(tl.float8e4nv)
        if SR:
            bits = s.to(tl.uint8, bitcast=True)
            bits = bits + (s.to(tl.float32) < target).to(tl.uint8)
            s = bits.to(tl.uint8).to(tl.float8e4nv, bitcast=True)
        sw = _mx_offset(g // C, g % C, C)
        tl.store(S + sw, tl.where(g < groups, s.to(tl.float32), 0.))
        v = x / (s[:, None].to(tl.float32) * global_scale)
        if SR:
            bits4 = _sr_bits(v, idx, tl.load(SEED))
            lo, hi = tl.split(tl.reshape(bits4, (B, 8, 2)))
            code = lo | (hi << 4)
        else:
            lo, hi = tl.split(tl.reshape(v, (B, 8, 2)))
            # PTX places the first source in the high nibble.
            code = tl.inline_asm_elementwise(
                "{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, $2, $1; mov.b32 $0, {t,t,t,t}; }",
                constraints="=r,f,f", args=[lo, hi], dtype=tl.int32, is_pure=True, pack=1)
        tl.store(Q + g[:, None] * 8 + tl.arange(0, 8)[None, :], code.to(tl.uint8), g[:, None] < groups)


def _scale_count(rows, k):
    return (rows + 127) // 128 * 128 * (k // 16)


def _require_device(device):
    hw = hardware(device) if device.type == "cuda" else {"device": "cpu"}
    require_nvfp4(detect_device_caps(hw))


def quantize_nvfp4_1x16(x, global_scale=None, *, stochastic=False, seed=0, peak=None, square=False,
                         h_out=None):
    """Return row-major E2M1 pairs, swizzled E4M3 scales and a scalar FP32 multiplier.

    Pass a producer's absolute peak or a known dequant multiplier for a
    single-pass pack. Otherwise reduce the peak on device, without a host sync.
    Square scaling is for frozen weights only. The optional H output pair
    receives tensorwise E4M3 codes and their scale from the same load.
    """
    if x.ndim != 2 or not x.numel() or x.size(1) % 64 or (square and x.size(0) % 16):
        raise ValueError("NVFP4 requires a nonempty matrix with K divisible by 64 and complete weight tiles")
    if (not x.is_cuda or triton is None or torch.cuda.get_device_capability(x.device) < (12, 0)
            or not hasattr(torch, "float4_e2m1fn_x2")):
        raise RuntimeError("NVFP4 packing requires Blackwell CUDA SM 12.0+ and Triton")
    if global_scale is not None and (peak is not None or h_out is not None):
        raise ValueError("A supplied global_scale cannot be combined with peak or h_out")
    x = x.contiguous()
    m, k = x.shape
    if global_scale is None:
        if peak is None:
            peak = torch.linalg.vector_norm(x, ord=float("inf"), dtype=torch.float32)
        global_scale = x.new_empty((), dtype=torch.float32)
    h, hs = h_out or (None, None)
    if h_out is not None and (h.numel() != x.numel() or not h.is_contiguous() or h.device != x.device
                              or h.dtype != torch.float8_e4m3fn or hs is None):
        raise ValueError("Expected contiguous E4M3 H codes and a tensor scale")
    for scalar in (peak, global_scale, hs):
        if scalar is not None and (scalar.numel() != 1 or scalar.dtype != torch.float32 or scalar.device != x.device):
            raise ValueError("NVFP4 requires a single FP32 scale or peak on the input device")
    seed = torch.as_tensor(seed, device=x.device, dtype=torch.int64) if stochastic else None
    if stochastic and seed.numel() != 1:
        raise ValueError("NVFP4 stochastic rounding needs a scalar seed")
    codes = x.new_empty((m, k // 2), dtype=torch.uint8)
    scales = x.new_empty(_scale_count(m, k), dtype=torch.float8_e4m3fn)
    b = 16 if square else 64
    with torch.cuda.device(x.device):
        _pack_nvfp4[(scales.numel() // b,)](x, codes, scales, global_scale, peak, seed, h, hs, m * (k // 16),
                                             k // 16, b, square, stochastic, num_warps=1 if square else 4)
    return codes.view(torch.float4_e2m1fn_x2), scales, global_scale


def unpack_nvfp4(codes, scales, global_scale):
    """Decode for weight inspection, not for training."""
    pairs = codes.view(torch.uint8)
    m, half = pairs.shape
    s = scales.view(torch.uint8).view(-1, half // 32, 32, 4, 4).permute(0, 3, 2, 1, 4)
    s = s.reshape(-1, half // 8, 1)[:m].view(torch.float8_e4m3fn).float()
    idx = torch.stack((pairs & 15, pairs >> 4), -1).reshape(m, -1, 16)
    levels = codes.new_tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], dtype=torch.float32)
    values = levels[(idx & 7).long()] * torch.where(idx < 8, 1., -1.)
    return (values * s * global_scale).view(m, 2 * half)


def _product(a, sx, w_codes, w_scales):
    return torch._scaled_mm(a, w_codes.T, sx, w_scales, out_dtype=torch.bfloat16, use_fast_accum=False)


def nvfp4_mm(x_bf16, w_codes, w_scales, w_global, *, stochastic=False, seed=0, peak=None):
    """BF16 X @ W.T. The two global multipliers are not block scales."""
    a, sx, gx = quantize_nvfp4_1x16(x_bf16, stochastic=stochastic, seed=seed, peak=peak)
    return _product(a, sx, w_codes, w_scales).mul_(gx * w_global)


def _operands(storage, n, k, backward):
    # A single byte parameter keeps both orientations and their scales in
    # the same H2D slot. Padding can differ between W and W.T.
    size = n * k // 2
    offset = size + _scale_count(k, n) if backward else 0
    codes = storage.narrow(0, offset, size).view(n, k // 2)
    scales = storage.narrow(0, offset + size, _scale_count(n, k))
    return codes.view(torch.float4_e2m1fn_x2), scales.view(torch.float8_e4m3fn)


@torch.library.custom_op("moss::nvfp4_mm", mutates_args=())
def _mm(x: Tensor, storage: Tensor, scale: Tensor, seed: Tensor, n: int, sr: bool, backward: bool) -> Tensor:
    if not x.numel():
        return x.new_empty((0, n))
    codes, scales = _operands(storage, n, x.size(1), backward)
    return nvfp4_mm(x, codes, scales, scale, stochastic=sr and backward, seed=seed)


@_mm.register_fake
def _fake(x, storage, scale, seed, n, sr, backward):
    return x.new_empty((x.size(0), n), dtype=torch.bfloat16)


def _setup(ctx, inputs, output):
    x, storage, scale, seed, _, ctx.sr, ctx.backward_mm = inputs
    ctx.save_for_backward(storage, scale, seed)
    ctx.k = x.size(1)


def _backward(ctx, dy):
    dx = _mm(dy, *ctx.saved_tensors, ctx.k, ctx.sr, not ctx.backward_mm)
    return dx, None, None, None, None, None, None


_mm.register_autograd(_backward, setup_context=_setup)


def _validate(linear):
    if not isinstance(linear, nn.Linear) or linear.weight.requires_grad or linear.bias is not None:
        raise ValueError("NVFP4 requires a frozen, bias-free projection")
    if any(not n or n % 64 for n in linear.weight.shape):
        raise ValueError("NVFP4 requires input and output widths divisible by 64")


class FrozenNVFP4Linear(nn.Module):
    """Keep the forward and input-gradient packs; never retain the dense weight."""

    bias = None
    base_quant = "nvfp4"
    nn_layout = False

    def __init__(self, linear, device, *, nvfp4_sr_bwd=True, weight_block_size=16, seed=0):
        super().__init__()
        _validate(linear)
        if weight_block_size not in (1, 16):
            raise ValueError("NVFP4 weight blocks must be 1x16 or 16x16")
        device = torch.device(device)
        _require_device(device)
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.weight_block_size = weight_block_size
        self.nvfp4_sr_bwd = nvfp4_sr_bwd
        w = linear.weight.to(device)
        q, s, scale = quantize_nvfp4_1x16(w, square=weight_block_size == 16)
        qt, st, _ = quantize_nvfp4_1x16(w.T, scale, square=weight_block_size == 16)
        data = torch.cat([t.view(torch.uint8).flatten() for t in (q, s, qt, st)])
        self.codes = nn.Parameter(data, requires_grad=False)
        self.register_buffer("scale", scale)
        self.register_buffer("seed", torch.as_tensor(seed, dtype=torch.int64, device=device), persistent=False)

    def packed(self, backward=False):
        n, k = self.out_features, self.in_features
        if backward:
            n, k = k, n
        return *_operands(self.codes, n, k, backward), self.scale

    @property
    def weight(self):
        codes, scales, scale = self.packed()
        return unpack_nvfp4(codes, scales, scale.to(codes.device)).bfloat16()

    def project(self, x, *, peak=None, h_out=None):
        """Return the raw BF16 product and its multiplier for a fused epilogue."""
        a, sx, gx = quantize_nvfp4_1x16(x.reshape(-1, self.in_features), peak=peak, h_out=h_out)
        codes, scales, gw = self.packed()
        y = _product(a, sx, codes, scales)
        return y.view(*x.shape[:-1], self.out_features), gx * gw

    def input_grad(self, dy, peak=None):
        return nvfp4_mm(dy.reshape(-1, self.out_features), *self.packed(True),
                        stochastic=self.nvfp4_sr_bwd, seed=self.seed, peak=peak)

    def forward(self, x):
        y = _mm(x.reshape(-1, self.in_features), self.codes, self.scale, self.seed, self.out_features,
                self.nvfp4_sr_bwd, False)
        return y.view(*x.shape[:-1], self.out_features)


def set_step(model, microstep, seed=0):
    """Select independent per-projection streams from the absolute microstep."""
    seeds = model._nvfp4_seeds
    start = ((seed * 0x85EBCA6B) + microstep * seeds.numel()) & 0xFFFFFFFF
    torch.arange(start, start + seeds.numel(), out=seeds)


def quantize_blocks(model, device, skip_blocks=(), *, nvfp4_sr_bwd=True, weight_block_size=16, stage=False):
    """Pack original projections, optionally staging only the pager payload on CPU."""
    device = torch.device(device)
    if any(type(i) is not int or not 0 <= i < len(model.layers) for i in skip_blocks):
        raise ValueError("fp8_skip_blocks must contain valid block indices")
    _require_device(device)
    layers = [(i, block.proj, key, layer) for i, block in enumerate(model.layers)
              for key, layer in block.proj.items()]
    for i, _, _, layer in layers:
        base = getattr(layer, "base", layer)
        if isinstance(base, FrozenNVFP4Linear):
            if i in skip_blocks or base.weight_block_size != weight_block_size:
                raise ValueError(f"Block {i} is already quantized; repacking requires original BF16 weights")
        else:
            _validate(base)
    seeds = torch.arange(len(layers), device=device)
    model.register_buffer("_nvfp4_seeds", seeds, persistent=False)
    for idx, (i, proj, key, layer) in enumerate(layers):
        if i in skip_blocks:
            continue
        base = getattr(layer, "base", layer)
        if isinstance(base, FrozenNVFP4Linear):
            base.nvfp4_sr_bwd = nvfp4_sr_bwd
            base.seed = seeds[idx]
            continue
        frozen = FrozenNVFP4Linear(base, device, nvfp4_sr_bwd=nvfp4_sr_bwd,
                                   weight_block_size=weight_block_size, seed=seeds[idx])
        if stage:
            frozen.codes.data = frozen.codes.detach().cpu()
        if base is layer:
            proj[key] = frozen
        else:
            layer.base = frozen
