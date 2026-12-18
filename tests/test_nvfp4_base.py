"""CPU execution of the NVFP4 indexing and rounding expressions, not CUDA emulation."""

import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from moss_core import checkpoint, engine, fp8_base, gb10, nvfp4_base as nv
from moss_core.gb10 import lean, lokr_v2, producer_fp8
from moss_core.gb10.fast5 import situ_backward_ref
from moss_core.hw_caps import detect_device_caps, estimate_vram_plan
from moss_core.lora import inject_lora
from moss_core.model import MOSSConfig, MOSSImageTransformer, situ
from moss_core.offload import HostMasters, checkpoint_blocks_olse
from moss_core.recipe import parse_args, recipe_sha256
from moss_foundry.lokr import inject_lokr

if __package__:
    from .test_gb10_lokr_v2 import _Ptr, _load, _store
    from .test_gb10_fp8_lean import joint_v2, remat_v2, situ_remat_v2
else:
    from test_gb10_lokr_v2 import _Ptr, _load, _store
    from test_gb10_fp8_lean import joint_v2, remat_v2, situ_remat_v2


LEVELS = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])


def cvt_pair(asm, *, args, **kwargs):
    # Model only the PTX conversion. Prefer the even code at a midpoint.
    assert "cvt.rn.satfinite.e2m1x2.f32 t, $2, $1" in asm

    def encode(v):
        d = (v.abs().unsqueeze(-1) - LEVELS).abs()
        lo = d.argmin(-1)
        hi = 7 - d.flip(-1).argmin(-1)
        return torch.where(lo % 2 == 0, lo, hi) | (v.signbit().long() << 3)

    return encode(args[0]) | (encode(args[1]) << 4)


def kernel_expressions():
    # CPU torch has no unsigned right shift. Widen the hash lanes and
    # truncate to 32 bits before each logical shift. Bitcasts are views.
    tl = SimpleNamespace(constexpr=int, float32=torch.float32, float8e4nv=torch.float8_e4m3fn,
                         uint8=torch.uint8, uint32=torch.int64, int32=torch.int32, load=_load, store=_store,
                         arange=torch.arange, max=torch.amax, abs=torch.abs,
                         zeros=lambda shape, dtype: torch.zeros(shape, dtype=dtype),
                         where=torch.where, clamp=torch.clamp, floor=torch.floor, minimum=torch.clamp_max,
                         div_rn=torch.div, reshape=torch.reshape, split=lambda a: a.unbind(-1),
                         inline_asm_elementwise=cvt_pair, program_id=lambda _: tl.pid)
    env = {"tl": tl}
    for mod in (fp8_base, nv):
        tree = ast.parse(Path(mod.__file__).read_text())
        tree.body = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
                     and f.name in ("_mx_offset", "_sr_bits", "_pack_nvfp4")]
        for fn in tree.body:
            fn.decorator_list = []
            for node in list(ast.walk(fn)):
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.RShift):
                    node.left = ast.BinOp(node.left, ast.BitAnd(), ast.Constant(0xFFFFFFFF))
                if isinstance(node, ast.Call) and any(k.arg == "bitcast" for k in node.keywords):
                    node.func.attr, node.keywords = "view", []
        exec(compile(ast.fix_missing_locations(tree), mod.__file__, "exec"), env)
    return env


KERNEL = kernel_expressions()


def cpu_pack(x, global_scale=None, *, stochastic=False, seed=0, peak=None, square=False, h_out=None):
    m, k = x.shape
    q = torch.empty(m, k // 2, dtype=torch.uint8)
    s = torch.full((nv._scale_count(m, k),), 255, dtype=torch.uint8).view(torch.float8_e4m3fn)
    if global_scale is None:
        global_scale = torch.empty(())
        if peak is None:
            peak = x.float().abs().max()
    h, hs = h_out or (None, None)
    args = [x.contiguous(), q, s, global_scale, peak, torch.as_tensor(seed), h, hs]
    ptrs = [None if t is None else _Ptr(t) for t in args]
    b = 16 if square else 64
    for pid in range(s.numel() // b):
        KERNEL["tl"].pid = pid
        KERNEL["_pack_nvfp4"](*ptrs, m * k // 16, k // 16, b, square, stochastic)
    return q.view(torch.float4_e2m1fn_x2), s, global_scale


def cpu_mm(a, b, sx, sw, *, out_dtype, use_fast_accum):
    assert a.dtype == b.dtype == torch.float4_e2m1fn_x2 and a.is_contiguous() and b.T.is_contiguous()
    assert sx.dtype == sw.dtype == torch.float8_e4m3fn and out_dtype == torch.bfloat16 and not use_fast_accum
    return (nv.unpack_nvfp4(a, sx, 1.) @ nv.unpack_nvfp4(b.T, sw, 1.).T).bfloat16()


class Packing(unittest.TestCase):
    def test_e2m1_table_pairs_and_ties(self):
        row = torch.cat((LEVELS, -LEVELS))
        x = torch.stack([row, torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5., 6.] * 2)]).repeat(1, 4)
        q, s, scale = cpu_pack(x, torch.tensor(1.))
        self.assertEqual(q.view(torch.uint8)[0, :8].tolist(), [16, 50, 84, 118, 152, 186, 220, 254])
        self.assertEqual(q.view(torch.uint8)[1, :4].tolist(), [0x20, 0x42, 0x64, 0x76])
        self.assertTrue(torch.equal(nv.unpack_nvfp4(q, s, scale)[0], row.repeat(4)))

    def test_swizzle_bijection_and_partial_rows(self):
        r = torch.arange(384)[:, None]
        c = torch.arange(12)[None, :]
        idx = KERNEL["_mx_offset"](r, c, 12)
        ids = torch.arange(idx.numel())
        self.assertTrue(torch.equal(idx.flatten().sort().values, ids))
        expected = ids.view(3, 3, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape_as(idx)
        self.assertTrue(torch.equal(idx, expected))
        x = (1 + (r + c) % 16)[:259].float().repeat_interleave(16, 1)
        q, s, g = cpu_pack(x)
        actual = s.float()[idx]
        self.assertFalse(actual[259:].count_nonzero())
        self.assertTrue(torch.equal(actual[:259], (x[:, ::16] / (6 * g)).to(s.dtype).float()))
        self.assertTrue(torch.equal(nv.unpack_nvfp4(q, s, g), (6 * actual[:259] * g).repeat_interleave(16, 1)))

    def test_shared_square_scales_and_h_codes(self):
        x = torch.randn(64, 192, generator=torch.Generator().manual_seed(4)).bfloat16()
        x[:16, :16] = 0
        for square in (False, True):
            h = x.new_empty(x.shape, dtype=torch.float8_e4m3fn)
            hs = torch.empty(())
            q, s, g = cpu_pack(x, square=square, h_out=(h, hs))
            self.assertEqual(g.item(), (x.abs().max().float() / 2688).item())
            ref_h, ref_hs = fp8_base._quantize(x)
            self.assertTrue(torch.equal(h.float(), ref_h.float()) and torch.equal(hs, ref_hs))
            rows = 16 if square else 1
            peaks = x.float().view(-1, rows, 12, 16).abs().amax((1, 3)).repeat_interleave(rows, 0)
            ref = (peaks / (6 * g)).clamp(2**-9, 448).to(s.dtype).float()
            actual = s.float().view(-1, 3, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(-1, 12)[:64]
            self.assertTrue(torch.equal(actual, ref))
            wt = nv.unpack_nvfp4(*cpu_pack(x.T, g, square=square)).T
            self.assertEqual(torch.equal(nv.unpack_nvfp4(q, s, g), wt), square)
        zero = torch.zeros_like(x)
        self.assertTrue(torch.equal(nv.unpack_nvfp4(*cpu_pack(zero)), zero))

    def test_sr_reproducible_and_unbiased_including_peak(self):
        values = torch.tensor([-.07, .25, -.745, 1.25, -1.75, 2.2, -2.65, 3.5, -4.3, 5.55, 6.])
        seeds = torch.arange(65536)[:, None]
        idx = torch.arange(len(values))[None, :]
        bits = KERNEL["_sr_bits"](values, idx, seeds)
        restored = LEVELS[bits & 7] * torch.where(bits < 8, 1., -1.)
        torch.testing.assert_close(restored.mean(0), values, rtol=0., atol=.012)
        x = torch.tensor([6.125, -2.3, .3, -.14] * 16).repeat(4096, 1)
        # Nearest E4M3 scale 1.0 would make 6.125 unrepresentable.
        def sample(seed):
            return cpu_pack(x, torch.tensor(1.), stochastic=True, seed=seed)
        q, s, g = sample(21)
        self.assertEqual(s.float().min().item(), 1.125)
        self.assertTrue(torch.equal(q.view(torch.uint8), sample(21)[0].view(torch.uint8)))
        self.assertFalse(torch.equal(q.view(torch.uint8), sample(22)[0].view(torch.uint8)))
        means = nv.unpack_nvfp4(q, s, g).view(-1, 4).mean(0)
        torch.testing.assert_close(means, x[0, :4], rtol=0., atol=.012)


def flags(*extra):
    return parse_args(["--dit", "model", "--cache", "data", "--out", "run", *extra])


class Runtime(unittest.TestCase):
    def test_fail_fast(self):
        for sm in (0, 89, 90, 100):
            hw = dict(device="cuda" if sm else "cpu", major=sm // 10, minor=sm % 10, gib=16)
            with self.subTest(sm=sm), patch("moss_core.recipe.hardware", return_value=hw):
                self.assertFalse(detect_device_caps(hw, triton=True).supports_nvfp4)
                with self.assertRaisesRegex(RuntimeError, "nvfp4.*SM 12.0"):
                    flags("--base_quant", "nvfp4")
        with patch("moss_core.recipe.hardware", return_value=dict(device="cuda", major=12, minor=0, gib=16)), \
                patch.object(gb10, "is_available", return_value=False), self.assertRaisesRegex(RuntimeError, "Triton"):
            flags("--base_quant", "nvfp4")
        with self.assertRaisesRegex(RuntimeError, "Blackwell"):
            nv.FrozenNVFP4Linear(nn.Linear(64, 64, bias=False).requires_grad_(False), "cpu")
        for layer in (nn.Linear(64, 64, bias=False), nn.Linear(64, 64).requires_grad_(False)):
            with self.assertRaisesRegex(ValueError, "frozen"):
                nv.FrozenNVFP4Linear(layer, "cpu")

    @patch.object(gb10, "is_available", return_value=True)
    def test_opt_in_and_resume(self, _):
        for minor, gb, digest in ((0, 16, "540bb0c6dc25c985741d244c3cfe010aa8c64aa54ec5f016c72489527ad6e694"),
                                  (1, 121, "45a459243731f5ab069ced1ff973a9a416143fa03e917f78bc8005af6ca44926")):
            hw = dict(device="cuda", major=12, minor=minor, gib=gb)
            with self.subTest(minor=minor), patch("moss_core.recipe.hardware", return_value=hw):
                caps = detect_device_caps(hw)
                self.assertTrue(caps.supports_nvfp4)
                self.assertEqual(recipe_sha256(vars(flags())), digest)
                self.assertEqual(vars(flags()), vars(flags("--base_quant", "off")))
                args = flags("--base_quant", "nvfp4", "--resume", "s")
                self.assertEqual(args.gb10_fast, "fast5_lean" if minor else "off")
                self.assertEqual(args.blocks_to_swap, 0 if minor else 38)
                self.assertTrue(args.nvfp4_sr_bwd)
                self.assertEqual(estimate_vram_plan(caps, args)["block_mib"], 121.5)
                rne = flags("--base_quant", "nvfp4", "--resume", "s", "--no-nvfp4_sr_bwd")
                self.assertFalse(rne.nvfp4_sr_bwd)
                state = dict(schema=checkpoint.SCHEMA, step=1, config=vars(args))
                with patch("torch.load", return_value=state):
                    self.assertIs(checkpoint.load_state(args), state)
                    with self.assertRaisesRegex(ValueError, "nvfp4_sr_bwd"):
                        checkpoint.load_state(rne)
                hybrid = flags("--base_quant", "nvfp4", "--quant_skip_blocks", "0,41")
                self.assertEqual(hybrid.fp8_skip_blocks, (0, 41))
                plan = estimate_vram_plan(caps, hybrid)
                self.assertEqual(plan["resident_base_gib"], round((432 + (40 if minor else 2)*121.5)/1024, 3))
                with self.assertRaisesRegex(ValueError, "fp8_skip_blocks"):
                    flags("--base_quant", "nvfp4", "--fp8_skip_blocks", "42")


class FrozenLinear(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(67)
        self.enterContext(patch.object(nv, "_require_device"))
        self.enterContext(patch.object(nv, "quantize_nvfp4_1x16", side_effect=cpu_pack))
        self.mm = self.enterContext(patch.object(torch, "_scaled_mm", side_effect=cpu_mm))

    def test_custom_op_directions_and_seed(self):
        w = nn.Linear(64, 192, bias=False, dtype=torch.bfloat16).requires_grad_(False)
        x = torch.randn(2, 5, 64, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(2, 5, 384, dtype=x.dtype)[..., ::2] * 1.e-6
        for sr in (False, True):
            layer = nv.FrozenNVFP4Linear(w, "cpu", nvfp4_sr_bwd=sr, seed=34)
            y = layer(x)
            dx, = torch.autograd.grad(y, x, dy)
            for src, out, reverse in ((x.detach(), y, False), (dy, dx, True)):
                q = cpu_pack(src.flatten(0, 1), stochastic=sr and reverse, seed=34)
                p = layer.packed(reverse)
                a = nv.unpack_nvfp4(q[0], q[1], 1.)
                b = nv.unpack_nvfp4(p[0], p[1], 1.)
                ref = (a @ b.T).bfloat16() * (q[2] * p[2])
                self.assertTrue(torch.equal(out.flatten(0, 1), ref))
            self.assertIsNone(layer.codes.grad)
        self.assertEqual(self.mm.call_count, 4)

    def test_paging_with_checkpoint_and_hybrid(self):
        cfg = MOSSConfig(dim=128, num_heads=2, ffn_dim=128, num_layers=3, text_dim=16,
                         latent_channels=4, freq_dim=8)
        for skip in ((), (0, 2)):
            model = MOSSImageTransformer(cfg, "sdpa").bfloat16()
            inject_lora(model, 4, 4, adapter_dtype="fp32")
            for layer in model.layers[1].proj.values():
                for b in layer.lora_B:
                    nn.init.normal_(b, std=.02)
            nv.quantize_blocks(model, "cpu", skip, stage=True)
            args = SimpleNamespace(gb10_fast="off", base_quant="nvfp4", fp8_skip_blocks=skip,
                                   blocks_to_swap=2, requested_attn_backend="auto", sigma_sampling="uniform",
                                   selective_olse=True)
            record = engine.backend_provenance(args, detect_device_caps({"major": 12}), model, "sdpa", False)
            self.assertEqual(record["resolved_base_quant"], "nvfp4")
            self.assertEqual(record.get("bf16_blocks", ()), skip)
            self.assertFalse(record["fallback_occurred"])
            nv.set_step(model, 42, 713)
            expected = model._nvfp4_seeds.clone()
            self.assertEqual(len(expected.unique()), 12)
            nv.set_step(model, 4, 713)
            self.assertFalse(torch.equal(model._nvfp4_seeds, expected))
            nv.set_step(model, 42, 713)
            self.assertTrue(torch.equal(model._nvfp4_seeds, expected))
            self.assertEqual(model.layers[1].proj["o"].base.seed.item(), expected[5].item())
            resident = copy.deepcopy(model)
            pager = HostMasters(model, "cpu", 2)
            self.addCleanup(pager.close)
            self.assertEqual(pager.host[1].nbytes, 7 * 128**2 * 9 // 8)
            self.assertEqual(pager.slots[0].nbytes, 7 * 128**2 * (2 if skip else 9 / 8))
            self.assertIsInstance(model.layers[0].proj["o"].base, nn.Linear if skip else nv.FrozenNVFP4Linear)
            checkpoint_blocks_olse(model.layers)
            inputs = torch.randn(1, 4, 2, 3), 825., torch.randn(1, 3, 16)
            outputs = [net(*inputs) for net in (model, resident)]
            self.assertTrue(torch.equal(*outputs))
            for y in outputs:
                y.float().square().mean().backward()
            for p, q in zip(model.parameters(), resident.parameters(), strict=True):
                self.assertTrue(torch.equal(p, q))
                if p.requires_grad:
                    self.assertTrue(torch.equal(p.grad, q.grad))

    def test_lean_forward_and_reverse_use_both_packs(self):
        cfg = MOSSConfig(dim=128, num_heads=2, ffn_dim=128, num_layers=1, text_dim=16)
        model = MOSSImageTransformer(cfg, "sdpa").bfloat16()
        inject_lokr(model, factor=8, unlock_heads=False)
        nv.quantize_blocks(model, "cpu")
        p = model.layers[0].proj
        x = torch.randn(1, 5, 128, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x)

        def joint(x, a, b, base, *, base_scale, **kw):
            return joint_v2(x, a, b, base.mul_(base_scale), **kw)

        with (patch.object(lokr_v2, "kron_joint_v2", joint),
              patch.object(lokr_v2, "fused_remat_axis_dw1", remat_v2),
              patch.object(lokr_v2, "fused_situ_remat_axis_dw1", situ_remat_v2)):
            proj, feed = lean._projections(None, None, None, True, recompute_h=True, lokr_v2=True, nvfp4=True)
            y = feed(proj(x, p["o"]), p)
            dx, = torch.autograd.grad(y, x, dy)
        self.assertEqual(self.mm.call_count, 6)
        # The zero-initialized W2 makes the frozen base alone an exact oracle.
        a = p["o"].base(x)
        pre = p["ffn_up_gate"].base(a)
        active = situ(*pre.chunk(2, -1)).detach().requires_grad_()
        ref = p["ffn_down"].base(active)
        da, = torch.autograd.grad(ref, active, dy)
        dpre = torch.cat(situ_backward_ref(*pre.chunk(2, -1), da), -1)
        expected, = torch.autograd.grad(pre, x, dpre)
        self.assertTrue(torch.equal(y, ref) and torch.equal(dx, expected))

    def test_lean_ffn_bf16_adapter_preserves_nvfp4_dx(self):
        cfg = MOSSConfig(dim=128, num_heads=2, ffn_dim=128, num_layers=1, text_dim=16)
        model = MOSSImageTransformer(cfg, "sdpa").bfloat16()
        inject_lokr(model, factor=8, unlock_heads=False)
        nv.quantize_blocks(model, "cpu")
        p = model.layers[0].proj
        up = p["ffn_up_gate"]
        x = torch.randn(1, 9, 128, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x)

        def joint(z, a, b, base, *, base_scale, tbl=None, active_quant=None, **kw):
            self.assertEqual((z.dtype, b.dtype), (torch.bfloat16,) * 2)
            self.assertFalse(b.float().count_nonzero())  # zero W2 at initialization
            out = base.mul_(base_scale)
            if tbl is None:
                return out, None, None
            active = situ(*out.chunk(2, -1))
            active_quant.peak = active.float().abs().max()
            return *fp8_base._quantize(out), active

        def remat(z, g, a, b):
            self.assertEqual((z.dtype, b.dtype), (torch.bfloat16,) * 2)
            return (a.T @ g.view(9, 8, -1)).view_as(g), torch.zeros_like(a)

        def reverse(z, pre, da, a, b, *, pre_scale, dy_quant, **kw):
            decoded = (pre.float() * pre_scale).bfloat16()
            g = torch.cat(situ_backward_ref(*decoded.chunk(2, -1), da), -1)
            dy_quant.peak = g.float().abs().max()
            dy_quant.value = g
            return g, *remat(z, g, a, b, **kw)

        with (patch.object(lokr_v2, "kron_joint_v2", joint),
              patch.object(lokr_v2, "fused_remat_axis_dw1", remat),
              patch.object(lokr_v2, "fused_situ_remat_axis_dw1", reverse)):
            _, feed = lean._projections(None, None, None, True, recompute_h=True,
                                        nvfp4=True, lokr_v2=True, save_pre_fp8=True)
            inp, grad = producer_fp8.FP8Input(), producer_fp8.FP8Input()
            inp.peak = x.detach().float().abs().max()
            y = feed(x, p, up_quant=inp, active_quant=producer_fp8.FP8Input(), up_grad=grad)
            saved = [t.dtype for t in y.grad_fn.saved_tensors if t is not None and t.ndim == 3]
            self.assertEqual(saved, [torch.bfloat16, torch.float8_e4m3fn, torch.bfloat16])
            dx, dw = torch.autograd.grad(y, (x, up.w2_list[0]), dy)
        self.assertEqual(self.mm.call_count, 4)
        base, = torch.autograd.grad(up.base(x), x, grad.value)
        self.assertTrue(torch.equal(dx, base))
        dh = (up.w1_list[0].bfloat16().T @ grad.value.view(9, 8, -1)).view(-1, 32)
        expected = dh.T @ x.detach().view(-1, 16)
        torch.testing.assert_close(dw, expected.float(), rtol=0, atol=0)
