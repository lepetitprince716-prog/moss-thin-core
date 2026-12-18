"""Resident LoKr with projection-local H and optional attention and FFN replay."""
import torch
import torch.nn.functional as F
from torch.ops import aten

FP8_REPLAY_BLOCKS = 18


def _heads(raw, wq, wk, rope, grad_quant=None):
    from .foundry_norm import Packed

    extra = () if grad_quant is None else (grad_quant,)
    q, k, v = Packed.apply(raw, wq, wk, rope, *extra)
    return q.transpose(1, 2), k.transpose(1, 2), v.view_as(q).transpose(1, 2)


class _ReplayAttention(torch.autograd.Function):
    """Keep the native attention result and LSE, but not the three head tensors."""

    @staticmethod
    def forward(ctx, raw, wq, wk, rope, backend, grad_quant):
        ctx.grad_quant = grad_quant
        q, k, v = _heads(raw, wq, wk, rope, grad_quant)
        if backend == "flash":
            result = aten._scaled_dot_product_flash_attention(q, k, v)
        else:
            result = aten._scaled_dot_product_cudnn_attention(q, k, v, None, True)
        out, lse, cq, ck, mq, mk, seed, offset, _ = result
        ctx.backend, ctx.lengths = backend, (mq, mk)
        ctx.save_for_backward(raw, wq, wk, rope, out, lse, cq, ck, seed, offset)
        return out

    @staticmethod
    def backward(ctx, dout):
        raw, wq, wk, rope, out, lse, cq, ck, seed, offset = ctx.saved_tensors
        # Only the packed norms and rotation need a new autograd graph.
        with torch.enable_grad():
            x = raw.detach().requires_grad_()
            heads = _heads(x, wq, wk, rope, ctx.grad_quant)
        args = (dout, *heads, out, lse)
        lengths = (cq, ck, *ctx.lengths, 0.0, False)
        if ctx.backend == "flash":
            grads = aten._scaled_dot_product_flash_attention_backward(*args, *lengths, seed, offset)
        else:
            grads = aten._scaled_dot_product_cudnn_attention_backward(*args, seed, offset, None, *lengths)
        dx, = torch.autograd.grad(heads, x, grads)
        return dx, None, None, None, None, None


def _attention(raw, wq, wk, rope, backend, replay, grad_quant=None):
    # Replay needs the exact native forward/backward pair, not the SDPA dispatcher.
    if replay and backend != "sdpa":
        out = _ReplayAttention.apply(raw, wq, wk, rope, backend, grad_quant)
    else:
        out = F.scaled_dot_product_attention(*_heads(raw, wq, wk, rope, grad_quant))
    return out.transpose(1, 2).flatten(2)


def _prepare_fp8(model, skip_blocks, base_quant="fp8"):
    """Replace only frozen bases, never dequantize a skipped block to fake BF16."""
    from ..fp8_base import FrozenFP8Linear, _supports_nn

    if any(type(i) is not int or not 0 <= i < len(model.layers) for i in skip_blocks):
        raise ValueError("fp8_skip_blocks must contain valid block indices")
    # Check the entire selection before discarding any original weights.
    selected = []
    for i, block in enumerate(model.layers):
        for layer in block.proj.values():
            base = layer.base
            if isinstance(base, FrozenFP8Linear):
                if base.base_quant != base_quant:
                    raise ValueError(f"Block {i} is already quantized as {base.base_quant}")
                if i in skip_blocks:
                    raise ValueError(f"Block {i} is already quantized; skipping requires original BF16 weights")
            elif not isinstance(base, torch.nn.Linear) or base.weight.requires_grad or base.bias is not None:
                raise ValueError("FP8 requires a frozen, bias-free projection")
            if i not in skip_blocks:
                selected.append(layer)

    device = model.video_embedder.weight.device
    nn_layout = False if base_quant == "mxfp8" else _supports_nn(device)
    for layer in selected:
        if not isinstance(layer.base, FrozenFP8Linear):
            layer.base = FrozenFP8Linear(layer.base, device, nn_layout, base_quant=base_quant)
        # FrozenFP8Linear initially stages codes on the host for the block pager.
        layer.base.to(device)
        layer.base.nn_layout = nn_layout
    return nn_layout


def _projections(joint, axis_dw1, situ_axis_dw1, table, *, recompute_h, nn_layout=None,
                 nvfp4=False, lokr_v2=False, save_pre_fp8=False, packed_dx=False):
    if nn_layout is not None:
        from ..fp8_base import FrozenFP8Linear, _mm, _tensorwise_mm
    if nvfp4:
        from ..nvfp4_base import FrozenNVFP4Linear
    if lokr_v2:
        from .lokr_v2 import fused_remat_axis_dw1, fused_situ_remat_axis_dw1, kron_joint_v2

    def quant_mm(operand, weight, scale, backward):
        a, sx = operand
        return _tensorwise_mm(a, sx, weight.view(torch.float8_e4m3fn), scale, backward,
                              nn_layout, torch.bfloat16)

    def linear(x, weight, scale, quant=None):
        if scale is None:
            return F.linear(x, weight), {}
        if nvfp4:
            y, multiplier = scale.project(x, peak=quant.peak if quant is not None else None)
            # Avoid a separate read and write of the wide BF16 result.
            return (y, {"base_scale": multiplier}) if lokr_v2 else (y.mul_(multiplier), {})
        if quant is None:
            y = _mm(x.view(-1, weight.size(1)), weight, scale, False, nn_layout)
        else:
            y = quant_mm(quant.finish(x), weight, scale, False)
        return y.view(*x.shape[:-1], weight.size(0)), {}

    def base_dx(dy, weight, scale, grad_quant=None):
        if nvfp4 and scale is not None:
            return scale.input_grad(dy, peak=grad_quant.peak if grad_quant is not None else None)
        dy = dy.view(-1, weight.size(0))
        return dy @ weight if scale is None else _mm(dy, weight, scale, True, nn_layout)

    def packed_grad(x, dy, adapters, dx):
        # Each remat writes directly into its columns of [M*8, 3*N].
        n, k = adapters[1].shape
        rows = x.view(-1, k)
        packed = x.new_empty((rows.size(0), 3 * n))
        cols = packed.chunk(3, 1)
        chunks = dy.chunk(3, -1)
        grads = [None] * 6
        for i in (2, 1, 0):
            w1, w2 = adapters[2 * i : 2 * i + 2]
            _, grads[2 * i] = fused_remat_axis_dw1(x, chunks[i], w1, w2, dh_out=cols[i])
            if dx is not None and not packed_dx:
                dx.view(-1, k).addmm_(cols[i], w2)
        if dx is not None and packed_dx:
            dx.view(-1, k).addmm_(packed, torch.cat(adapters[1::2]))
        grads[1::2] = (packed.T @ rows).chunk(3, 0)
        return dx, grads

    def reverse(x, w1, w2, h, dy, pre=None):
        if h is None:
            h = joint.replay_h(x, w2)
        if pre is None:
            dh, dw1 = axis_dw1(dy, w1, h)
        else:
            dy, dh, dw1 = situ_axis_dw1(pre, dy.contiguous(), w1, h)
        del h
        flat = dh.view(-1, w2.size(0))
        dw2 = flat.T @ x.view(-1, w2.size(1))
        return dy, flat, dw1, dw2

    def branch_grad(x, weight, scale, w1, w2, h, dy, need_dx, pre=None, pre_scale=None, grad_quant=None):
        if lokr_v2:
            if pre is None:
                dh, dw1 = fused_remat_axis_dw1(x, dy, w1, w2)
            elif pre_scale is not None or grad_quant is not None:
                dy, dh, dw1 = fused_situ_remat_axis_dw1(
                    x, pre, dy.contiguous(), w1, w2, pre_scale=pre_scale, dy_quant=grad_quant)
            else:
                dy, dh, dw1 = fused_situ_remat_axis_dw1(x, pre, dy.contiguous(), w1, w2)
            flat = dh.view(-1, w2.size(0))
            dw2 = flat.T @ x.view(-1, w2.size(1))
        else:
            dy, flat, dw1, dw2 = reverse(x, w1, w2, h, dy, pre)

        dx = None
        if need_dx and (lokr_v2 or scale is not None):
            # v2 rounds the base first, including single-branch BF16 projections.
            if grad_quant is not None and not nvfp4:
                operand = grad_quant.finish(dy)
                del dy  # Release the up/gate gradient before allocating the GEMM output.
                dx = quant_mm(operand, weight, scale, True).view_as(x)
                del operand
            else:
                dx = base_dx(dy, weight, scale, grad_quant).view_as(x)
            dx.view(-1, w2.size(1)).addmm_(flat, w2)
        elif need_dx:
            dx = (flat @ w2).view_as(x)
            dx.view(-1, x.size(-1)).addmm_(dy.view(-1, weight.size(0)), weight)
        return dx, dw1, dw2

    class Linear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, quant, grad_quant, weight, scale, *adapters):
            # One input quantization and one base GEMM, even for packed QKV.
            ctx.grad_quant = grad_quant
            ctx.branches = len(adapters) // 2
            packs = []
            base, extra = linear(x, weight, scale, quant)
            if lokr_v2:
                w1, w2 = adapters if ctx.branches == 1 else (adapters[::2], adapters[1::2])
                base, _, _ = kron_joint_v2(x, w1, w2, base, inplace=True, **extra)
            else:
                for i, chunk in enumerate(base.chunk(ctx.branches, -1)):
                    w1, w2 = adapters[2 * i : 2 * i + 2]
                    _, h, _ = joint.fused(x, w1, w2, chunk, out=chunk, save_h=not recompute_h)
                    if h is not None:
                        packs.append(h)
            if nvfp4:
                ctx.nv_base = scale
            scales = () if nvfp4 or scale is None else (scale,)
            ctx.save_for_backward(x, weight, *adapters, *packs, *scales)
            return base

        @staticmethod
        def backward(ctx, dy):
            x, weight, *data = ctx.saved_tensors
            scale = ctx.nv_base if nvfp4 else (data.pop() if weight.dtype == torch.uint8 else None)
            dy = dy.contiguous()
            need_dx = ctx.needs_input_grad[0]
            if ctx.branches == 1:
                w1, w2 = data[:2]
                h = None if recompute_h else data[2]
                dx, dw1, dw2 = branch_grad(x, weight, scale, w1, w2, h, dy, need_dx,
                                           grad_quant=ctx.grad_quant)
                return dx, None, None, None, None, dw1, dw2

            dx = None
            if need_dx:
                if ctx.grad_quant is not None and not nvfp4:
                    dx = quant_mm(ctx.grad_quant.finish(dy), weight, scale, True).view_as(x)
                else:
                    dx = base_dx(dy, weight, scale, ctx.grad_quant).view_as(x)
            if lokr_v2:
                dx, grads = packed_grad(x, dy, data, dx)
                return dx, None, None, None, None, *grads
            chunks = dy.chunk(3, -1)
            grads = [None] * 6
            for i in (2, 1, 0):
                w1, w2 = data[2 * i : 2 * i + 2]
                h = None if recompute_h else data[6 + i]
                _, flat, dw1, dw2 = reverse(x, w1, w2, h, chunks[i])
                if dx is not None:
                    dx.view(-1, w2.size(1)).addmm_(flat, w2)
                del flat
                grads[2 * i : 2 * i + 2] = dw1, dw2
            return dx, None, None, None, None, *grads

    def up(x, weight, scale, w1, w2, save_h, save_pre=True, quant=None, active_quant=None):
        base, extra = linear(x, weight, scale, quant)
        if lokr_v2:
            if active_quant is not None or save_pre_fp8:
                return kron_joint_v2(x, w1, w2, base, tbl=table, inplace=True, save_pre_fp8=save_pre_fp8,
                                     active_quant=active_quant, **extra)
            return kron_joint_v2(x, w1, w2, base, tbl=table, inplace=True, save_pre=save_pre, **extra)
        return joint.fused(x, w1, w2, base, table, out=base, save_h=save_h)

    class FFN(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, wu, su, u1, u2, wd, sd, d1, d2, replay,
                    up_quant, active_quant, up_grad, down_grad):
            ctx.replay = replay
            ctx.up_grad, ctx.down_grad = up_grad, down_grad
            pre, hu, active = up(x, wu, su, u1, u2, not recompute_h, save_pre=not replay,
                                 quant=up_quant, active_quant=active_quant)
            if replay:
                pre = None
            base, down = linear(active, wd, sd, active_quant)
            if lokr_v2:
                out, hd, _ = kron_joint_v2(active, d1, d2, base, inplace=True, **down)
            else:
                out, hd, _ = joint.fused(active, d1, d2, base, out=base, save_h=not recompute_h)
            packs = () if recompute_h else (hu, hd)
            if save_pre_fp8:
                packs = (hu,)  # v2 returns tile scales instead of H.
            activations = () if replay else (pre, active)
            if nvfp4:
                ctx.nv_bases = su, sd
                su = sd = None
            ctx.save_for_backward(x, wu, su, u1, u2, wd, sd, d1, d2, *packs, *activations)
            return out

        @staticmethod
        def backward(ctx, dy):
            x, wu, su, u1, u2, wd, sd, d1, d2, *saved = ctx.saved_tensors
            if nvfp4:
                su, sd = ctx.nv_bases
            hu, hd = (None, None) if recompute_h else saved[:2]
            if ctx.replay:
                # The replay can emit H too, avoiding another up-branch W2 GEMM.
                emit_h = recompute_h and su is not None and not lokr_v2
                pre, replayed_h, active = up(x, wu, su, u1, u2, emit_h)
                if emit_h:
                    hu = replayed_h
            else:
                pre, active = saved[-2:]
            da, dd1, dd2 = branch_grad(active, wd, sd, d1, d2, hd, dy.contiguous(), True,
                                        grad_quant=ctx.down_grad)
            del active
            pre_scale = saved[0] if save_pre_fp8 else None
            dx, du1, du2 = branch_grad(x, wu, su, u1, u2, hu, da, ctx.needs_input_grad[0], pre,
                                        pre_scale, ctx.up_grad)
            return dx, None, None, du1, du2, None, None, dd1, dd2, None, None, None, None, None

    def weights(layer, dtype):
        base = layer.base
        if nvfp4 and isinstance(base, FrozenNVFP4Linear):
            # The frozen module owns both directions; no unpack or saved activation.
            weight, scale = None, base
        elif nn_layout is not None and isinstance(base, FrozenFP8Linear):
            weight, scale = base.codes, base.scale
        else:
            weight, scale = base.weight, None
        return (weight, scale, *(w.to(dtype) for pair in zip(layer.w1_list, layer.w2_list) for w in pair))

    def proj(x, layer, quant=None, grad_quant=None):
        return Linear.apply(x, quant, grad_quant, *weights(layer, x.dtype))

    def ffn(x, p, replay=False, *, up_quant=None, active_quant=None, up_grad=None, down_grad=None):
        return FFN.apply(x, *weights(p["ffn_up_gate"], x.dtype), *weights(p["ffn_down"], x.dtype),
                         replay, up_quant, active_quant, up_grad, down_grad)

    return proj, ffn


def make_lokr_fast5_lean_forward(model, *, sdpa_backend="flash", recompute_h=True,
                                 recompute_ffn_blocks: int | None = None,
                                 base_quant="off", fp8_skip_blocks: tuple[int, ...] = (),
                                 nvfp4_sr_bwd: bool = True, nvfp4_weight_block_size: int = 16,
                                 lokr_v2: bool = False, save_pre_fp8: bool = False):
    """Build a joined factor-8 LoKr forward with optional quantized base GEMMs.

    With FP8 or MXFP8, frozen projections are converted in place on the
    resident model. Skipped blocks must still have their original BF16 weights.
    Attention and adapters stay on the BF16 path.
    NVFP4 keeps separate forward and transposed packs, sharing a scale per
    16x16 weight tile by default. Call nvfp4_base.set_step before each
    microbatch to advance stochastic rounding independently of recomputation.

    LoKr v2 rematerializes H in tiles and accumulates dX base-first with
    addmm. By default v2 with FP8 replays the first 18 FFNs. With
    save_pre_fp8, store tiled E4M3 SiTU preactivations instead of replaying,
    pack QKV dX and collect exact tensor maxima in the producers.
    """
    from ..hw_caps import attention_context

    from . import _require_cuda_triton

    if sdpa_backend not in ("flash", "cudnn", "sdpa"):
        raise ValueError("sdpa_backend must be flash, cudnn or sdpa")
    if base_quant not in ("off", "fp8", "mxfp8", "nvfp4"):
        raise ValueError("base_quant must be off, fp8, mxfp8 or nvfp4")
    nvfp4 = base_quant == "nvfp4"
    if lokr_v2 and not recompute_h:
        raise ValueError("lokr_v2 requires recompute_h=True")
    if save_pre_fp8 and (not lokr_v2 or not (nvfp4 or (base_quant == "fp8" and not fp8_skip_blocks))):
        raise ValueError("Fused FP8 inputs require a full FP8 or NVFP4 base and lokr_v2=True")
    if recompute_ffn_blocks is not None:
        if type(recompute_ffn_blocks) is not int or not 0 <= recompute_ffn_blocks <= len(model.layers):
            raise ValueError("recompute_ffn_blocks must be an integer between zero and the model depth")
    elif save_pre_fp8:
        recompute_ffn_blocks = 0
    else:
        recompute_ffn_blocks = FP8_REPLAY_BLOCKS if lokr_v2 and base_quant == "fp8" else 0
    if save_pre_fp8 and recompute_ffn_blocks:
        raise ValueError("Fused FP8 inputs require recompute_ffn_blocks=0")
    _require_cuda_triton()
    from ..model import rope3d
    from . import kron_joint, ops
    from .fast4 import axis_dw1
    from .fast5 import situ_axis_dw1
    from .ffn_tile import tables
    from .foundry_norm import Joined, affine
    from .producer_fp8 import FP8Input

    if any(layer.factor != 8 for block in model.layers for layer in block.proj.values()):
        raise ValueError("GB10 LoKr requires factor=8")
    nn_layout = None
    if base_quant in ("fp8", "mxfp8"):
        nn_layout = _prepare_fp8(model, fp8_skip_blocks, base_quant)
    if nvfp4:
        from ..nvfp4_base import quantize_blocks

        device = model.video_embedder.weight.device
        quantize_blocks(model, device, fp8_skip_blocks, nvfp4_sr_bwd=nvfp4_sr_bwd,
                        weight_block_size=nvfp4_weight_block_size)
    proj, ffn = _projections(kron_joint, axis_dw1, situ_axis_dw1, tables(),
                             recompute_h=recompute_h, nn_layout=nn_layout, nvfp4=nvfp4, lokr_v2=lokr_v2,
                             save_pre_fp8=save_pre_fp8, packed_dx=save_pre_fp8)

    def forward(z, t, text):
        with attention_context(sdpa_backend):
            assert z.shape[:2] == (1, 128) and text.size(0) == 1
            h, w = z.shape[-2:]
            mod, head = model.time_conditioning(t, 1)
            video = z.flatten(2).transpose(1, 2).to(model.video_embedder.weight.dtype)
            video = model.video_embedder(video.contiguous())
            text = model.text_embedder.proj(text.to(video.dtype))
            rope = rope3d(model.config, h, w, text.size(1), video.device).to(video.dtype)
            for block in model.text_embedder.blocks:
                text = block(text, rope[:, h * w:])
            x = torch.cat((video, text), 1)
            sa, ca, ga, sf, cf, gf = mod.unbind(1)
            pending = None
            pending_grad = None

            for i, layer in enumerate(model.layers):
                p = layer.proj
                if save_pre_fp8:
                    # Each edge has one producer and one GEMM consumer. Keep
                    # their scratch local to this graph, not on the model.
                    q_in = FP8Input()
                    # The first block still needs pitched V and the dV scatter
                    # for the adapter VJP, even when it skips the base dX GEMM.
                    q_grad = FP8Input()
                    if pending is None:
                        y = affine(x, layer.norm1.weight, sa, ca, q_in)
                    else:
                        x, y = Joined.apply(x, pending, gf, layer.norm1.weight, sa, ca, q_in, pending_grad)
                    raw = proj(y, p["qkv"], q_in, q_grad)
                    att = _attention(raw, layer.q_norm.weight, layer.k_norm.weight, rope,
                                     sdpa_backend, True, q_grad)
                    del raw
                    o_grad = FP8Input()
                    up_in = FP8Input()
                    branch = proj(att, p["o"], grad_quant=o_grad)
                    x, y = Joined.apply(x, branch, ga, layer.norm2.weight, sf, cf, up_in, o_grad)
                    del branch
                    pending_grad = FP8Input() if i + 1 < len(model.layers) else None
                    pending = ffn(y, p, up_quant=up_in, active_quant=FP8Input(),
                                  up_grad=FP8Input(), down_grad=pending_grad)
                    continue
                if pending is None:
                    y = affine(x, layer.norm1.weight, sa, ca)
                else:
                    x, y = Joined.apply(x, pending, gf, layer.norm1.weight, sa, ca)
                att = _attention(proj(y, p["qkv"]), layer.q_norm.weight, layer.k_norm.weight,
                                 rope, sdpa_backend, True)
                x, y = Joined.apply(x, proj(att, p["o"]), ga, layer.norm2.weight, sf, cf)
                pending = ffn(y, p, replay=i < recompute_ffn_blocks)
            x = ops.residual(x, pending, gf)
            x = model.final_norm_video(x[:, :h * w])
            x = x * (1 + head[:, 1, None]) + head[:, 0, None]
            return model.final_linear_video(x).transpose(1, 2).reshape(1, -1, h, w)

    return forward
