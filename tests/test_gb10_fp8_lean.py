"""Real E4M3 tensors and autograd on CPU; emulate only the device kernels."""
import itertools
import sys
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import torch
import torch.nn.functional as F

from moss_core import engine, fp8_base, gb10
from moss_core.gb10 import build, fast4, fast5, foundry_norm, lean, lokr_v2, ops, producer_fp8
from moss_core.model import rope3d, situ

if __package__:
    from .test_fp8_base import reference_mm
    from .test_gb10_lean import CpuFlash, Joint, Norm, axis_dw1, model_for, packed, situ_axis_dw1
else:  # unittest discover -s tests
    from test_fp8_base import reference_mm
    from test_gb10_lean import CpuFlash, Joint, Norm, axis_dw1, model_for, packed, situ_axis_dw1


def reference_branch(layer, x, dy):
    """Eager factor VJPs, with dX accumulated in the BF16 addmm order."""
    y = layer(x)
    grads = torch.autograd.grad(y, (*layer.w1_list, *layer.w2_list), dy)
    dx, = torch.autograd.grad(layer.base(x), x, dy)
    parts = dy.chunk(len(layer.names), -1)
    for i in reversed(range(len(parts))):
        w1, w2 = layer.w1_list[i].bfloat16(), layer.w2_list[i].bfloat16()
        h = F.linear(x.view(-1, layer.q1, layer.q2), w2)
        delta = torch.einsum("pq,nqm->npm", w1, h).reshape_as(parts[i])
        dh, = torch.autograd.grad(delta, h, parts[i])
        dx = torch.addmm(dx.view(-1, layer.q2), dh.reshape(-1, layer.p2), w2).view_as(x)
    return y, dx, *grads


def joint_v2(x, w1, w2, base, tbl=None, *, inplace=False, save_pre=True):
    def delta(a, b):
        h = F.linear(x.view(-1, 8, b.size(1)), b)
        return (a @ h).view(1, x.size(1), -1)

    if isinstance(w1, tuple):
        y = base + torch.cat([delta(a, b) for a, b in zip(w1, w2, strict=True)], -1)
    else:
        y = base + delta(w1, w2)
    active = situ(*y.chunk(2, -1)) if tbl is not None else None
    if not save_pre:
        assert active is not None
        return None, None, active
    return base.copy_(y) if inplace else y, None, active


def remat_v2(x, dy, w1, w2, *, dh_out=None):
    h = F.linear(x.view(-1, 8, w2.size(1)), w2)
    g = dy.view_as(h)
    dh = (w1.T @ g).view_as(dy)
    if dh_out is not None:
        dh = dh_out.copy_(dh.view(-1, w2.size(0)))
    return dh, torch.einsum("mpn,mqn->pq", g, h)


def situ_remat_v2(x, pre, da, w1, w2):
    dy = torch.cat(fast5.situ_backward_ref(*pre.chunk(2, -1), da), -1)
    return dy, *remat_v2(x, dy, w1, w2)


def projections(h, ffn, layout=True, v2=False):
    proj, feed = lean._projections(Joint, axis_dw1, situ_axis_dw1, True,
                                   recompute_h=h, nn_layout=layout, lokr_v2=v2)
    return proj, partial(feed, replay=ffn)


def audit(model, x, rope, h, qkv, ffn, layout):
    """Count aliases once; require each saved base and scale to be resident storage."""
    def ptr(t):
        return t.untyped_storage().data_ptr()

    fixed = {ptr(t) for t in (*model.parameters(), *model.buffers(), rope)}
    weights = {ptr(t) for block in model.layers for layer in block.proj.values()
               for t in layer.base.parameters()}
    scales = {ptr(t) for block in model.layers for layer in block.proj.values()
              for t in layer.base.buffers()}
    saved, adapter_casts = {}, set()

    def pack(t):
        saved[ptr(t)] = t.untyped_storage().nbytes()
        if t.ndim == 2 and t.dtype == torch.bfloat16 and ptr(t) not in fixed:
            adapter_casts.add(ptr(t))
        return t.detach()

    project, feed = projections(h, ffn, layout)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        for block in model.layers:
            p = block.proj
            y = Norm.apply(x, block.norm1.weight, None)
            att = lean._attention(project(y, p["qkv"]), block.q_norm.weight, block.k_norm.weight,
                                  rope, "flash", qkv)
            x = x + project(att, p["o"])
            x = x + feed(Norm.apply(x, block.norm2.weight, None), p)
    return (sum(saved[k] for k in weights), sum(saved[k] for k in scales),
            sum(saved[k] for k in adapter_casts), sum(saved[k] for k in saved.keys() - fixed - adapter_casts))


class LeanFP8Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.enterContext(patch.object(fp8_base, "_supports_nn", return_value=True))
        self.enterContext(patch.object(torch, "_scaled_mm", reference_mm))
        self.enterContext(patch.object(foundry_norm.Packed, "apply", packed))
        self.enterContext(patch.object(lean, "aten", CpuFlash()))

    def check_projection_vjps(self, p, *, layout, v2, need_dx):
        x = torch.randn(1, 13, 48, dtype=torch.bfloat16, requires_grad=True)
        inp = x if need_dx else x.detach()

        def check(y, grad, factors, ref):
            if need_dx:
                factors = (x, *factors)
            else:
                ref = (ref[0], *ref[2:])
            torch.testing.assert_close((y, *torch.autograd.grad(y, factors, grad)), ref, atol=0, rtol=0)

        dy = torch.randn_like(x)
        up, down = p["ffn_up_gate"], p["ffn_down"]
        pre = up(x)
        hidden, gate = pre.chunk(2, -1)
        out, da, *dd = reference_branch(down, situ(hidden, gate), dy)
        dpre = torch.cat(fast5.situ_backward_ref(hidden, gate, da), -1)
        _, dx, *du = reference_branch(up, x, dpre)
        factors = (*up.w1_list, *up.w2_list, *down.w1_list, *down.w2_list)
        for h, ffn in itertools.product((True,) if v2 else (False, True), (False, True)):
            with self.subTest(h=h, ffn=ffn):
                proj, feed = projections(h, ffn, layout, v2)
                check(feed(inp, p), dy, factors, (out, dx, *du, *dd))
                for key in ("qkv", "o"):
                    layer = p[key]
                    grad = torch.randn(1, 13, layer.base.out_features, dtype=x.dtype)
                    check(proj(inp, layer), grad, (*layer.w1_list, *layer.w2_list), reference_branch(layer, x, grad))

    def test_frozen_linear_and_ffn_vjps(self):
        model = model_for(8, torch.bfloat16, layers=3)
        fp8_base.quantize_blocks(model, torch.device("cpu"))
        self.check_projection_vjps(model.layers[1].proj, layout=True, v2=False, need_dx=True)

    def emulate_v2(self):
        self.situ_remat = self.enterContext(patch.object(lokr_v2, "fused_situ_remat_axis_dw1",
                                                        side_effect=situ_remat_v2))
        return [self.enterContext(patch.object(lokr_v2, name, side_effect=fn)) for name, fn in (
            ("kron_joint_v2", joint_v2), ("fused_remat_axis_dw1", remat_v2)
        )]

    def test_v2_projection_vjps(self):
        # The BF16 single-branch legacy path rounds the adapter before adding
        # the base. Check v2 against the base-first eager VJP, including SiTU.
        self.emulate_v2()
        model = model_for(8, torch.bfloat16)
        for quant in ("off", "fp8"):
            layout = lean._prepare_fp8(model, ()) if quant == "fp8" else None
            for i, block in enumerate(model.layers):
                with self.subTest(quant=quant, layer=i):
                    self.check_projection_vjps(block.proj, layout=layout, v2=True, need_dx=i > 0)

    def test_lean_mxfp8_uses_block_scales_in_both_directions(self):
        self.emulate_v2()
        model = model_for(8, torch.bfloat16, dim=384, layers=1)
        args = engine.parse_args(["--plan-vram", "121:128:linux", "--compute_profile", "blackwell_fast"])

        def unit_pack(x):
            groups = ((x.size(0) + 127) // 128) * 128 * (x.size(1) // 32)
            scales = torch.full((groups,), 127, dtype=torch.uint8)
            return x.to(torch.float8_e4m3fn), scales.view(torch.float8_e8m0fnu)

        def mm(a, b, sx, sw, **kw):
            self.assertEqual((sx.dtype, sw.dtype), (torch.float8_e8m0fnu,) * 2)
            return reference_mm(a, b, 1., 1., **kw)

        x = torch.randn(1, 9, 384, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(1, 9, 1152, dtype=x.dtype)
        with (patch.object(fp8_base, "quantize_mxfp8", unit_pack),
              patch.object(fp8_base, "_mx_transpose", side_effect=lambda q, s: (q.T.contiguous(), s)) as transpose,
              patch.object(torch, "_scaled_mm", mm)):
            layout = lean._prepare_fp8(model, (), args.base_quant)
            record = engine.backend_provenance(args, args.plan_caps, model, "flash", False)
            self.assertEqual(record["projection_policy"], dict(args.projection_policy))
            layer = model.layers[0].proj["qkv"]
            proj, _ = lean._projections(Joint, axis_dw1, situ_axis_dw1, True, recompute_h=True,
                                        nn_layout=layout, lokr_v2=True)
            y = proj(x, layer)
            grads = torch.autograd.grad(y, (x, *layer.w1_list, *layer.w2_list), dy)
            transpose.assert_called_once()
            torch.testing.assert_close((y, *grads), reference_branch(layer, x, dy), rtol=0, atol=0)

    def test_packed_qkv_dx_rounds_once(self):
        self.emulate_v2()
        model = model_for(8, torch.bfloat16, dim=384)
        layout = lean._prepare_fp8(model, ())
        layer = model.layers[1].proj["qkv"]
        x = torch.randn(1, 13, 384, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(1, 13, 1152, dtype=x.dtype)
        proj, _ = lean._projections(Joint, axis_dw1, situ_axis_dw1, True,
                                    recompute_h=True, nn_layout=layout, lokr_v2=True, packed_dx=True)
        y = proj(x, layer)
        dx, *grads = torch.autograd.grad(y, (x, *layer.w1_list, *layer.w2_list), dy)
        ref_y, sequential, *expected = reference_branch(layer, x, dy)
        torch.testing.assert_close((y, grads), (ref_y, expected), atol=0, rtol=0)
        base, = torch.autograd.grad(layer.base(x), x, dy)
        dh = [(w1.bfloat16().T @ g.view(13, 8, 48)).reshape(-1, 48)
              for w1, g in zip(layer.w1_list, dy.chunk(3, -1), strict=True)]
        packed = torch.addmm(base.view(-1, 48), torch.cat(dh, 1), torch.cat(list(layer.w2_list)).bfloat16())
        torch.testing.assert_close(dx, packed.view_as(x), atol=0, rtol=0)
        self.assertLess((dx.float() - sequential.float()).norm() / sequential.float().norm(),
                        torch.finfo(torch.bfloat16).eps)

    def test_fp8_producer_constraints_before_conversion(self):
        model = model_for(8, torch.bfloat16)
        valid = dict(base_quant="fp8", lokr_v2=True)
        for conflict in (dict(base_quant="off"), dict(lokr_v2=False),
                         dict(fp8_skip_blocks=(0,)), dict(recompute_ffn_blocks=1)):
            with self.subTest(conflict=conflict), self.assertRaisesRegex(ValueError, "FP8"):
                gb10.make_lokr_fast5_lean_forward(model, **(valid | conflict), save_pre_fp8=True)
        self.assertIsInstance(model.layers[0].proj["qkv"].base, torch.nn.Linear)

    def test_packed_adapter_bf16_vjps_with_fp8_base(self):
        self.emulate_v2()
        model = model_for(8, torch.bfloat16, dim=384)
        layout = lean._prepare_fp8(model, ())
        layer = model.layers[1].proj["qkv"]
        proj, _ = lean._projections(Joint, axis_dw1, situ_axis_dw1, True, recompute_h=True,
                                    nn_layout=layout, lokr_v2=True, packed_dx=True)
        for m in (8, 9):
            x = torch.randn(1, m, 384, dtype=torch.bfloat16, requires_grad=True)
            dy = torch.randn(1, m, 1152, dtype=x.dtype)
            dh = torch.cat([(a.bfloat16().T @ g.view(m, 8, -1)).flatten(0, 1)
                            for a, g in zip(layer.w1_list, dy.chunk(3, -1), strict=True)], 1)
            w2 = torch.cat(list(layer.w2_list)).bfloat16()
            base, = torch.autograd.grad(layer.base(x), x, dy)
            edge = producer_fp8.FP8Input()
            with patch.object(edge, "finish", return_value=fp8_base._quantize(dy[0])) as finish:
                y = proj(x, layer, grad_quant=edge)
                self.assertEqual(y.grad_fn.saved_tensors[0].dtype, torch.bfloat16)
                dx, *dw2 = torch.autograd.grad(y, (x, *layer.w2_list), dy)
                finish.assert_called_once_with(dy)
            expected = torch.addmm(base.view(-1, 48), dh, w2)
            torch.testing.assert_close(dx.view(-1, 48), expected, rtol=0, atol=0)
            torch.testing.assert_close(torch.cat(dw2), (dh.T @ x.view(-1, 48)).float(), rtol=0, atol=0)

    def test_foundry_has_no_cublaslt_dependency(self):
        from pathlib import Path

        cmd = build.compile_command("foundry", Path("test.so"), arch="sm_121a", nvcc="nvcc")
        self.assertNotIn("-lcublasLt", cmd)
        self.assertIn(str(build.SRC_DIR / "foundry.cu"), cmd)

    def test_compressed_ffn_saved_tensors_and_gradients(self):
        model = model_for(8, torch.bfloat16)
        layout = lean._prepare_fp8(model, ())
        p = model.layers[0].proj
        up, down = p["ffn_up_gate"], p["ffn_down"]
        x = torch.randn(1, 13, 48, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn_like(x)
        pre = up(x)
        out, da, *dd = reference_branch(down, situ(*pre.chunk(2, -1)), dy)
        codes, scale = fp8_base._quantize(pre)
        decoded = (codes.float() * scale).bfloat16()
        dpre = torch.cat(fast5.situ_backward_ref(*decoded.chunk(2, -1), da), -1)
        _, dx, *du = reference_branch(up, x, dpre)

        def joint(*args, save_pre_fp8=False, active_quant=None, **kwargs):
            y, _, act = joint_v2(*args, **kwargs)
            if save_pre_fp8:
                return *fp8_base._quantize(y), act
            return y, None, act

        def reverse(x, pre, da, w1, w2, *, pre_scale, dy_quant):
            return situ_remat_v2(x, (pre.float() * pre_scale).bfloat16(), da, w1, w2)

        with (patch.object(lokr_v2, "kron_joint_v2", side_effect=joint) as calls,
              patch.object(lokr_v2, "fused_situ_remat_axis_dw1", reverse),
              patch.object(lokr_v2, "fused_remat_axis_dw1", remat_v2)):
            _, feed = lean._projections(Joint, axis_dw1, situ_axis_dw1, True, recompute_h=True,
                                        nn_layout=layout, lokr_v2=True, save_pre_fp8=True)
            y = feed(x, p)
            saved = [t for t in y.grad_fn.saved_tensors if t.shape == pre.shape]
            self.assertEqual([t.dtype for t in saved], [torch.float8_e4m3fn])
            self.assertTrue(torch.equal(saved[0].view(torch.uint8), codes.view(torch.uint8)))
            factors = (*up.w1_list, *up.w2_list, *down.w1_list, *down.w2_list)
            got = (y, *torch.autograd.grad(y, (x, *factors), dy))
            self.assertEqual(calls.call_count, 2)  # No backward FFN replay.
            torch.testing.assert_close(got, (out, dx, *du, *dd), atol=0, rtol=0)

            # Even with fused base inputs the adapter keeps BF16 X and dH.
            def finish(edge, value):
                return fp8_base._quantize(value.flatten(0, 1))

            with patch.object(producer_fp8.FP8Input, "finish", finish):
                edge = producer_fp8.FP8Input
                y = feed(x, p, up_quant=edge(), active_quant=edge(), up_grad=edge(), down_grad=edge())
                saved = [t for t in y.grad_fn.saved_tensors if t.ndim == 3]
                self.assertEqual([t.size(-1) for t in saved], [48, 256, 128])
                self.assertEqual([t.dtype for t in saved], [torch.bfloat16, torch.float8_e4m3fn, torch.bfloat16])
                got = (y, *torch.autograd.grad(y, (x, *factors), dy))
                torch.testing.assert_close(got, (out, dx, *du, *dd), atol=0, rtol=0)

    def emulate_builder(self):
        def affine(x, weight, shift, scale):
            return Norm.apply(x, weight, None) * (1 + scale) + shift

        def joined(x, z, gate, *args):
            y = x + z * gate
            return y, affine(y, *args)

        self.enterContext(patch.object(gb10, "_require_cuda_triton"))
        self.enterContext(patch.object(gb10, "kron_joint", Joint, create=True))
        self.enterContext(patch.dict(sys.modules, {"moss_core.gb10.ffn_tile": SimpleNamespace(tables=lambda: True)}))
        self.enterContext(patch.object(fast4, "axis_dw1", axis_dw1))
        self.enterContext(patch.object(fast5, "situ_axis_dw1", situ_axis_dw1))
        self.enterContext(patch.object(foundry_norm, "affine", affine))
        self.enterContext(patch.object(foundry_norm.Joined, "apply", joined))
        self.enterContext(patch.object(ops, "residual", lambda x, z, gate: x + z * gate))
        self.enterContext(patch.object(fp8_base.FrozenFP8Linear, "weight", new_callable=PropertyMock,
                                       side_effect=AssertionError("materialized BF16 weight")))

    def test_public_builder_replay_and_hybrid(self):
        self.emulate_builder()
        build = gb10.make_lokr_fast5_lean_forward
        model = model_for(8, torch.bfloat16, layers=3)
        model.video_embedder = torch.nn.Linear(128, 48, dtype=torch.bfloat16).requires_grad_(False)
        params = tuple(p for p in model.parameters() if p.requires_grad)
        z, text = torch.randn(1, 128, 2, 5), torch.randn(1, 3, 16)
        grad = torch.randn(1, 8, 2, 5, dtype=torch.bfloat16)

        def values(fn):
            y = fn(z, 825., text)
            return y, *torch.autograd.grad(y, params, grad)

        def assert_bits(got, expected):
            for a, b in zip(got, expected, strict=True):
                self.assertTrue(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))

        original = [b.proj["qkv"].base for b in model.layers]
        baseline = values(build(model))
        assert_bits(values(build(model, base_quant="off")), baseline)
        self.assertEqual(original, [b.proj["qkv"].base for b in model.layers])
        for skip in ((0, 2), ()):
            flags = dict(base_quant="fp8", fp8_skip_blocks=skip)
            ref = values(build(model, **flags, recompute_h=False))
            self.assertFalse(torch.equal(ref[0], baseline[0]))
            for i in skip:
                self.assertIs(model.layers[i].proj["qkv"].base, original[i])
            bases = [layer.base for i, block in enumerate(model.layers) if i not in skip
                     for layer in block.proj.values()]
            ptrs = {b.codes.data_ptr() for b in bases}
            for h, ffn in itertools.product((False, True), repeat=2):
                with self.subTest(skip=skip, h=h, ffn=ffn):
                    fn = build(model, **flags, recompute_h=h, recompute_ffn_blocks=3 if ffn else 0)
                    with (patch.object(torch, "_scaled_mm", side_effect=reference_mm) as mm,
                          patch.object(fp8_base, "_quantize", wraps=fp8_base._quantize) as quantize,
                          patch.object(Joint, "replay_h", wraps=Joint.replay_h) as replay):
                        got = values(fn)
                    assert_bits(got, ref)
                    # First QKV has no upstream gradient. Each FFN replay adds just one up GEMM.
                    expected = (8 + int(ffn)) * (3 - len(skip)) - int(0 not in skip)
                    self.assertEqual(mm.call_count, expected)
                    self.assertEqual(quantize.call_count, expected)
                    self.assertEqual({call.args[1].data_ptr() for call in mm.call_args_list}, ptrs)
                    # Replaying an FP8 up projection also supplies its packed H.
                    self.assertEqual(replay.call_count, (18 - int(ffn) * (3 - len(skip))) if h else 0)
                    self.assertTrue(all(t.dtype == torch.float32 and t.count_nonzero() for t in got[1:]))

    def test_v2_packed_replay(self):
        self.emulate_builder()
        joint, remat = self.emulate_v2()
        z, text = torch.randn(1, 128, 2, 5), torch.randn(1, 3, 16)
        grad = torch.randn(1, 8, 2, 5, dtype=torch.bfloat16)

        def values(**flags):
            fn = gb10.make_lokr_fast5_lean_forward(model, **flags)
            y = fn(z, 825., text)
            return y, *torch.autograd.grad(y, params, grad)

        for quant in ("off", "fp8"):
            model = model_for(8, torch.bfloat16, layers=2)
            model.video_embedder = torch.nn.Linear(128, 48, dtype=torch.bfloat16).requires_grad_(False)
            params = tuple(p for p in model.parameters() if p.requires_grad)
            if quant == "off":
                # Dense BF16: compare the whole gradient at BF16 precision
                # across accumulation orders, and exactly across replay modes.
                old_y, *old_grad = values()
                dense = values(lokr_v2=True)
                torch.testing.assert_close(dense[0], old_y, atol=0, rtol=0)
                torch.testing.assert_close(dense, values(lokr_v2=True, recompute_ffn_blocks=2), atol=0, rtol=0)
                ref, got = (torch.cat([g.flatten() for g in grads]) for grads in (old_grad, dense[1:]))
                self.assertLess((ref - got).norm() / ref.norm(), torch.finfo(torch.bfloat16).eps)

                # Also check exact parity when both dX products are individually
                # representable: one power of two per column, with dense QKV.
                with torch.no_grad():
                    for block in model.layers:
                        for key in ("o", "ffn_up_gate", "ffn_down"):
                            layer = block.proj[key]
                            for w in (layer.base.weight, layer.w2_list[0]):
                                col = torch.arange(w.size(1))
                                w.zero_()[col % w.size(0), col] = .5
            old = values(base_quant=quant, lokr_v2=False)
            for replay in (False, True, None):
                with self.subTest(quant=quant, replay=replay):
                    for kernel in (joint, remat, self.situ_remat):
                        kernel.reset_mock()
                    ffn = quant == "fp8" if replay is None else replay
                    count = None if replay is None else 2 * int(replay)
                    with (patch.object(Joint, "fused", side_effect=AssertionError("legacy forward")),
                          patch.object(Joint, "replay_h", side_effect=AssertionError("global H"))):
                        got = values(base_quant=quant, lokr_v2=True, recompute_ffn_blocks=count)
                    torch.testing.assert_close(got, old, atol=0, rtol=0)
                    self.assertTrue(all(t.dtype == torch.float32 and t.count_nonzero() for t in got[1:]))
                    self.assertEqual(joint.call_count, 2 * (4 + int(ffn)))
                    self.assertEqual(sum(isinstance(c.args[1], tuple) for c in joint.call_args_list), 2)
                    self.assertTrue(all(c.kwargs["inplace"] for c in joint.call_args_list))
                    self.assertEqual((remat.call_count, self.situ_remat.call_count), (10, 2))
                    qkv = [c for c in remat.call_args_list if c.args[1].stride(1) == 144]
                    self.assertEqual([c.args[1].storage_offset() for c in qkv], [96, 48, 0] * 2)
                    for calls in (qkv[:3], qkv[3:]):
                        cols = [c.kwargs["dh_out"] for c in calls]
                        self.assertEqual([c.storage_offset() for c in cols], [12, 6, 0])
                        self.assertEqual({c.stride() for c in cols}, {(18, 1)})
                        self.assertEqual(len({c.untyped_storage().data_ptr() for c in cols}), 1)

    def test_v2_partial_ffn_replay(self):
        self.emulate_builder()
        joint, _ = self.emulate_v2()
        model = model_for(8, torch.bfloat16, layers=42)
        model.video_embedder = torch.nn.Linear(128, 48, dtype=torch.bfloat16).requires_grad_(False)
        z, text = torch.randn(1, 128, 2, 5), torch.randn(1, 3, 16)
        params = tuple(p for p in model.parameters() if p.requires_grad)
        grad = torch.randn(1, 8, 2, 5, dtype=torch.bfloat16)

        def run(expected, **kwargs):
            fn = gb10.make_lokr_fast5_lean_forward(model, base_quant="fp8", lokr_v2=True, **kwargs)
            joint.reset_mock()
            y = fn(z, 825., text)
            values = (y, *torch.autograd.grad(y, params, grad))
            up = [c for c in joint.call_args_list if c.kwargs.get("tbl") is not None]
            self.assertEqual([c.kwargs["save_pre"] for c in up], [False] * expected + [True] * 42)
            # Replay uses the same inputs in reverse order, with no late binding of the index.
            self.assertEqual([c.args[0].data_ptr() for c in up[42:]],
                             [c.args[0].data_ptr() for c in reversed(up[:expected])])
            return [v.contiguous().view(torch.uint8) for v in values]

        ref = run(0, recompute_ffn_blocks=0)
        for count in (0, 1, 18, 42):
            with self.subTest(count=count):
                torch.testing.assert_close(run(count, recompute_ffn_blocks=count), ref, rtol=0, atol=0)
        torch.testing.assert_close(run(18), ref, rtol=0, atol=0)

    def test_qkv_replay_matches_retained_heads(self):
        self.emulate_builder()
        model = model_for(8, torch.bfloat16, layers=3)
        model.video_embedder = torch.nn.Linear(128, 48, dtype=torch.bfloat16).requires_grad_(False)
        z, text = torch.randn(1, 128, 2, 5), torch.randn(1, 3, 16)
        grad = torch.randn(1, 8, 2, 5, dtype=torch.bfloat16)
        params = tuple(p for p in model.parameters() if p.requires_grad)
        order = [b.q_norm.weight.data_ptr() for b in model.layers]

        fn = gb10.make_lokr_fast5_lean_forward(model)

        def run(keep):
            with patch.object(lean, "_heads", wraps=lean._heads) as heads:
                y = fn(z, 825., text)
                values = (y, *torch.autograd.grad(y, params, grad))
                calls = [c.args[1].data_ptr() for c in heads.call_args_list]
                self.assertEqual(calls, order + order[keep:][::-1])
            return [v.contiguous().view(torch.uint8) for v in values]

        ref = run(0)
        attention = lean._attention
        for keep in (1, 2, 3):
            def retain(raw, wq, wk, rope, backend, replay):
                return attention(raw, wq, wk, rope, backend, wq.data_ptr() not in order[:keep])

            with patch.object(lean, "_attention", retain):
                torch.testing.assert_close(run(keep), ref, atol=0, rtol=0)

    def test_storage_and_prequantized_bases(self):
        model = model_for(8, torch.bfloat16, dim=384, layers=3)
        x = torch.randn(1, 33, 384, dtype=torch.bfloat16, requires_grad=True)
        rope = rope3d(model.config, 5, 6, 3, x.device).bfloat16()
        bf16, _, casts, saved = audit(model, x, rope, False, False, False, None)
        self.assertEqual(casts, sum(2 * p.numel() for p in model.parameters() if p.requires_grad))
        weight = model.layers[0].proj["qkv"].base.weight
        scale = weight.float().abs().max() / 448
        fp8_base.quantize_blocks(model, x.device)
        qkv = model.layers[0].proj["qkv"].base
        self.assertTrue(torch.equal(qkv.scale, scale))
        self.assertTrue(torch.equal(qkv.codes, (weight.float() / scale).to(torch.float8_e4m3fn).view(torch.uint8)))
        del weight
        before = [layer.base.codes for b in model.layers for layer in b.proj.values()]
        layout = lean._prepare_fp8(model, ())
        self.assertEqual(before, [layer.base.codes for b in model.layers for layer in b.proj.values()])
        self.assertTrue(all(t.dtype == torch.uint8 and not t.requires_grad for t in before))
        for flags, reduction in (((False, False, False), 0), ((True, False, False), .3516),
                                 ((True, True, False), .4547), ((True, True, True), .7269)):
            codes, scales, adapter_casts, active = audit(model, x, rope, *flags, layout)
            self.assertEqual(2 * codes, bf16)
            self.assertEqual(scales, 3 * 4 * 4)
            self.assertEqual(adapter_casts, casts)
            self.assertAlmostEqual(1 - active / saved, reduction, places=4)

    def test_invalid_selection_does_not_discard_weights(self):
        model = model_for(8, torch.bfloat16, layers=3)
        first = model.layers[0].proj["qkv"].base
        with self.assertRaisesRegex(ValueError, "base_quant"):
            gb10.make_lokr_fast5_lean_forward(model, base_quant="int8")
        with self.assertRaisesRegex(ValueError, "recompute_h"):
            gb10.make_lokr_fast5_lean_forward(model, base_quant="fp8", lokr_v2=True, recompute_h=False)
        for invalid in (-1, 4, True, 1.5):
            with self.assertRaisesRegex(ValueError, "recompute_ffn_blocks"):
                gb10.make_lokr_fast5_lean_forward(model, base_quant="fp8", recompute_ffn_blocks=invalid)
        with self.assertRaisesRegex(ValueError, "fp8_skip_blocks"):
            lean._prepare_fp8(model, (3,))
        last = model.layers[-1].proj["o"].base
        last.requires_grad_()
        with self.assertRaisesRegex(ValueError, "frozen"):
            lean._prepare_fp8(model, ())
        self.assertIs(first, model.layers[0].proj["qkv"].base)
        last.requires_grad_(False)
        lean._prepare_fp8(model, (0,))
        with self.assertRaisesRegex(ValueError, "original BF16"):
            lean._prepare_fp8(model, (2,))
        self.assertIs(first, model.layers[0].proj["qkv"].base)


@unittest.skipUnless(gb10.is_available() and torch.cuda.get_device_capability() == (12, 1),
                     "requires GB10 and Triton")
class ProducerKernelTests(unittest.TestCase):
    def test_packed_dv_current_peak(self):
        from moss_core.gb10.producer_fp8 import FP8Input

        raw = torch.ones(1, 9, 9216, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = raw.new_ones(128)
        rope = raw.new_ones((1, 9, 128))
        for peak in (7., 8., 280.):
            quant = FP8Input()
            q, k, v = foundry_norm.Packed.apply(raw, w, w, rope, quant)
            self.assertEqual(v.stride(1), 9216)
            dv = torch.ones_like(v)
            dv[0, -1, -1] = -peak
            dx, = torch.autograd.grad((q, k, v), raw, (torch.zeros_like(q), torch.zeros_like(k), dv))
            self.assertTrue(torch.equal(dx[..., 6144:], dv))
            self.assertEqual(quant.peak.item(), peak)
            codes, scale = quant.finish(dx)
            torch.testing.assert_close(scale, scale.new_tensor(peak / 448), atol=0, rtol=0)
            ref = (dx[0].float() / scale).to(torch.float8_e4m3fn)
            self.assertTrue(torch.equal(codes.view(torch.uint8), ref.view(torch.uint8)))
            self.assertTrue(torch.isfinite(codes.float()).all())
