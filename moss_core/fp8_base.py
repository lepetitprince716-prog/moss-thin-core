"""Single-copy tensorwise and microscaled E4M3 frozen projections."""
import torch
from torch import Tensor, nn

from .hw_caps import detect_device_caps, hardware, require_mxfp8

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _block_peaks(X, Peaks, size, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        bits = tl.zeros((BLOCK,), tl.int32)
        for start in range(pid * BLOCK, size, tl.num_programs(0) * BLOCK):
            idx = start + tl.arange(0, BLOCK)
            x = tl.load(X + idx, idx < size, 0.).to(tl.float32)
            # Nonnegative IEEE floats sort by their bits, including NaNs above infinity.
            bits = tl.maximum(bits, tl.abs(x).to(tl.int32, bitcast=True))
        tl.store(Peaks + pid, tl.max(bits, axis=0))

    @triton.jit
    def _cast(X, S, Q, size, BLOCK: tl.constexpr, Peaks=None, PARTS: tl.constexpr = 0):
        pid = tl.program_id(0)
        if PARTS:
            # Each program reads the same small reduction, not another program's store.
            bits = tl.max(tl.load(Peaks + tl.arange(0, PARTS)), axis=0)
            peak = bits.to(tl.float32, bitcast=True)
            scale = tl.div_rn(tl.where(peak < 1e-12, 1e-12, peak), 448.)
            if pid == 0:
                tl.store(S, scale)
        else:
            scale = tl.load(S)
        for start in range(pid * BLOCK, size, tl.num_programs(0) * BLOCK):
            idx = start + tl.arange(0, BLOCK)
            x = tl.load(X + idx, idx < size, 0.).to(tl.float32)
            tl.store(Q + idx, x / scale, idx < size)

    @triton.jit
    def _mx_offset(row, col, GROUPS: tl.constexpr):
        # GEMM scale tiles: 128 rows x 4 groups, stored in 32 x 4 x 4 order.
        tile = row // 128 * (GROUPS // 4) + col // 4
        return tile * 512 + row % 32 * 16 + row % 128 // 32 * 4 + col % 4

    @triton.jit
    def _encode_mx(x):
        peak = tl.max(tl.abs(x), axis=1)
        exponent = tl.ceil(tl.log2(tl.maximum(peak / 448., 1e-30)))
        return x / tl.exp2(exponent[:, None]), (exponent + 127).to(tl.uint8)

    @triton.jit
    def _cast_mx(X, S, Q, size, GROUPS: tl.constexpr, BLOCK: tl.constexpr):
        group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        idx = group[:, None] * 32 + tl.arange(0, 32)[None, :]
        x = tl.load(X + idx, idx < size, 0.).to(tl.float32)
        codes, scales = _encode_mx(x)
        tl.store(Q + idx, codes, idx < size)
        # Padding is interleaved with live rows after the scale swizzle.
        scales = tl.where(group * 32 < size, scales, 0).to(tl.uint8)
        tl.store(S + _mx_offset(group // GROUPS, group % GROUPS, GROUPS), scales)

    @triton.jit
    def _transpose_mx(Q, S, QT, ST, ROWS: tl.constexpr, COLS: tl.constexpr):
        # dX contracts along the other axis. Repack a 32x32 tile in registers
        # rather than keeping a second weight or materializing a dense BF16 W.
        i = tl.program_id(0) // (COLS // 32)
        j = tl.program_id(0) % (COLS // 32)
        rows = i * 32 + tl.arange(0, 32)
        cols = j * 32 + tl.arange(0, 32)
        q = tl.load(Q + rows[:, None] * COLS + cols[None, :]).to(tl.float32)
        e = tl.load(S + _mx_offset(rows, j, COLS // 32)).to(tl.float32)
        codes, scales = _encode_mx(tl.trans(q * tl.exp2(e[:, None] - 127.)))
        tl.store(QT + cols[:, None] * ROWS + rows[None, :], codes)
        tl.store(ST + _mx_offset(cols, i, ROWS // 32), scales)


def _quantize(x):
    x = x.contiguous()
    if not x.numel():
        return x.to(torch.float8_e4m3fn), x.new_tensor(1e-12, dtype=torch.float32).div_(448)
    if triton is None or not x.is_cuda:
        scale = torch.linalg.vector_norm(x, ord=float("inf")).float().clamp_min_(1e-12).div_(448)
        return (x.float() / scale).to(torch.float8_e4m3fn), scale
    # Bound the scratch reduction to 2 KiB. Every slot is overwritten, so neither
    # a separate fill launch nor atomic initialization is needed.
    parts = min(512, triton.next_power_of_2(triton.cdiv(x.numel(), 2048)))
    peaks = torch.empty(parts, dtype=torch.int32, device=x.device)
    scale = torch.empty((), dtype=torch.float32, device=x.device)
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    _block_peaks[(parts,)](x, peaks, x.numel(), 2048)
    _cast[(parts,)](x, scale, q, x.numel(), 2048, peaks, parts)
    return q, scale


def quantize_mxfp8(x):
    """Pack E4M3 codes and padded, swizzled E8M0 scales along the contraction axis."""
    if x.ndim != 2 or x.size(1) % 128:
        raise ValueError("MXFP8 requires a matrix with K divisible by 128")
    if not x.numel():
        return x.to(torch.float8_e4m3fn), x.new_empty(0, dtype=torch.float8_e8m0fnu)
    if triton is None or not x.is_cuda:
        raise ValueError("MXFP8 requires Triton and a CUDA matrix")
    x = x.contiguous()
    rows, k = x.shape
    groups = k // 32
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty(triton.cdiv(rows, 128) * 128 * groups, device=x.device, dtype=torch.uint8)
    _cast_mx[(scales.numel() // 64,)](x, scales, q, x.numel(), groups, 64)
    return q, scales.view(torch.float8_e8m0fnu)


def _mx_transpose(codes, scale):
    rows, cols = codes.shape
    qt = codes.new_empty((cols, rows))
    st = torch.empty_like(scale)
    _transpose_mx[(rows * cols // 1024,)](codes, scale, qt, st, rows, cols)
    return qt, st


def _tensorwise_mm(a, sx, codes, scale, backward, nn_layout, out_dtype):
    # Older cuBLASLt paths require a column-major RHS in both directions.
    rhs = codes if backward else codes.T
    if backward and not nn_layout:
        rhs = codes.T.contiguous().T
    return torch._scaled_mm(a, rhs, sx, scale, out_dtype=out_dtype, use_fast_accum=False)


@torch.library.custom_op("moss::fp8_mm", mutates_args=())
def _mm(x: Tensor, codes: Tensor, scale: Tensor, backward: bool, nn_layout: bool) -> Tensor:
    if not x.numel():
        return x.new_empty((x.size(0), codes.size(1 if backward else 0)))
    codes = codes.view(torch.float8_e4m3fn)
    if scale.dtype == torch.uint8:
        a, sx = quantize_mxfp8(x)
        if backward:
            codes, scale = _mx_transpose(codes, scale)
        # _scaled_mm infers BlockWise1x32 from the two packed E8M0 operands.
        return torch._scaled_mm(a, codes.T, sx, scale.view(torch.float8_e8m0fnu),
                                out_dtype=x.dtype, use_fast_accum=False)
    a, sx = _quantize(x)
    return _tensorwise_mm(a, sx, codes, scale, backward, nn_layout, x.dtype)


@_mm.register_fake
def _fake(x, codes, scale, backward, nn_layout):
    return x.new_empty((x.size(0), codes.size(1 if backward else 0)))


def _setup(ctx, inputs, output):
    _, codes, scale, ctx.backward_mm, ctx.nn_layout = inputs
    ctx.save_for_backward(codes, scale)


def _backward(ctx, dy):
    codes, scale = ctx.saved_tensors
    dx = _mm(dy, codes, scale, not ctx.backward_mm, ctx.nn_layout)
    return dx, None, None, None, None


_mm.register_autograd(_backward, setup_context=_setup)


class FrozenFP8Linear(nn.Module):
    """Keep one weight and its scales; quantize X and dY only during use."""

    bias = None

    def __init__(self, linear, device, nn_layout, *, base_quant="fp8"):
        super().__init__()
        if linear.weight.requires_grad or linear.bias is not None:
            raise ValueError("FP8 requires a frozen, bias-free projection")
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.base_quant = base_quant
        self.nn_layout = nn_layout
        if base_quant == "mxfp8":
            if any(not n or n % 128 for n in linear.weight.shape):
                raise ValueError("MXFP8 requires input and output widths divisible by 128")
            codes, scale = quantize_mxfp8(linear.weight.to(device))
            scale = scale.view(torch.uint8)
        else:
            codes, scale = _quantize(linear.weight.to(device))
        # Keep storage byte-addressable for the host pager and schema alias checks.
        self.codes = nn.Parameter(codes.view(torch.uint8).cpu(), requires_grad=False)
        self.register_buffer("scale", scale)

    @property
    def weight(self):
        # Expose the logical BF16 weight for callers inspecting projection dtype.
        weight = self.codes.view(torch.float8_e4m3fn).bfloat16()
        scale = self.scale.to(self.codes.device)
        if self.base_quant == "mxfp8":
            m, k = weight.shape
            scale = scale.view(m // 128, k // 128, 32, 4, 4).permute(0, 3, 2, 1, 4)
            scale = torch.exp2(scale.reshape(m, k // 32, 1).float() - 127.)
            return weight.view(m, k // 32, 32).mul_(scale).view(m, k)
        return weight.mul_(scale)

    def forward(self, x):
        y = _mm(x.reshape(-1, self.in_features), self.codes, self.scale, False, self.nn_layout)
        return y.view(*x.shape[:-1], self.out_features)


def _supports_nn(device):
    if device.type != "cuda" or not torch.version.cuda:
        raise ValueError("--base_quant fp8 requires NVIDIA CUDA")
    caps = detect_device_caps(hardware(device))
    if not caps.supports_fp8_scaled_mm:
        raise ValueError(f"--base_quant fp8 requires scaled_mm support, unavailable on {caps.arch}")
    # Probe layout support once, without keeping a second orientation of every matrix.
    q = torch.zeros((16, 16), device=device, dtype=torch.float8_e4m3fn)
    scale = torch.ones((), device=device)
    if caps.arch_family == "blackwell":
        try:
            torch._scaled_mm(q, q, scale, scale, out_dtype=torch.bfloat16)
            return True
        except RuntimeError:
            pass
    try:
        torch._scaled_mm(q, q.T, scale, scale, out_dtype=torch.bfloat16)
    except RuntimeError as err:
        raise RuntimeError(f"--base_quant fp8 unavailable on {caps.arch}: {err}") from err
    return False


def quantize_blocks(model, device, skip_blocks: tuple[int, ...] = (), *, base_quant="fp8"):
    """Quantize frozen projections except at the given zero-based layer indices.

    A mixed-precision pager slot is sized for its largest block.
    """
    if any(not 0 <= i < len(model.layers) for i in skip_blocks):
        raise ValueError("skip_blocks contains an out-of-range layer index")
    if base_quant == "mxfp8":
        caps = detect_device_caps(hardware(device) if device.type == "cuda" else {"device": "cpu"})
        require_mxfp8(caps)
        nn_layout = False  # Native MXFP8 uses a column-major RHS in both directions.
    elif base_quant == "fp8":
        nn_layout = _supports_nn(device)
    else:
        raise ValueError(f"Unknown --base_quant: {base_quant}")
    for i, block in enumerate(model.layers):
        if i in skip_blocks:
            continue
        for name, layer in block.proj.items():
            base = getattr(layer, "base", layer)
            frozen = FrozenFP8Linear(base, device, nn_layout, base_quant=base_quant)
            if base is layer:
                block.proj[name] = frozen
            else:
                layer.base = frozen
