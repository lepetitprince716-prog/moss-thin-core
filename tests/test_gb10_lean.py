"""Exercise the lean autograd nodes with CPU equivalents of the device kernels."""
import ast
import itertools
from functools import partial
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from moss_core import gb10
from moss_core.gb10 import foundry_norm, lean
from moss_core.gb10.fast5 import situ_backward_ref
from moss_core.model import MOSSConfig, MOSSImageTransformer, rope3d, rotate, situ
from moss_foundry.lokr import inject_lokr, iter_lokr_modules


class Joint:
    @staticmethod
    def replay_h(x, w2):
        h = F.linear(x.reshape(-1, w2.size(1)), w2).to(x.dtype)
        return h.view(x.size(1), -1, w2.size(0)).transpose(0, 1).flatten(1).unsqueeze(0)

    @staticmethod
    def fused(x, w1, w2, base, table=None, *, out, save_h):
        h = (x.view(x.size(1), w1.size(1), -1) @ w2.T).to(x.dtype)
        delta = (w1 @ h).to(x.dtype).reshape_as(base)
        torch.add(base, delta, out=out)
        packed = h.transpose(0, 1).flatten(1).unsqueeze(0) if save_h else None
        active = situ(*out.chunk(2, -1)) if table else None
        return out, packed, active


def axis_dw1(dy, w1, h):
    m, f = dy.size(1), w1.size(0)
    rows = dy.reshape(m, f, -1).transpose(0, 1).flatten(1)
    dh = (w1.T @ rows).view(f, m, -1).transpose(0, 1).contiguous()
    return dh.view_as(dy), rows @ h[0].T


def situ_axis_dw1(pre, da, w1, h):
    dy = torch.cat(situ_backward_ref(*pre.chunk(2, -1), da), -1)
    return dy, *axis_dw1(dy, w1, h)


def projections(h, ffn):
    proj, feed = lean._projections(Joint, axis_dw1, situ_axis_dw1, True, recompute_h=h)
    return proj, partial(feed, replay=ffn)


def bf16_input_grad(layer, x, dy):
    """Assemble eager VJPs in the fused addmm order, not as separately rounded adds."""
    if len(layer.names) == 1:
        delta = layer._kron_apply(x, layer.w1_list[0], layer.w2_list[0])
        dx, = torch.autograd.grad(delta, x, dy)
        return torch.addmm(dx[0], dy[0], layer.base.weight).unsqueeze(0)
    dx, = torch.autograd.grad(layer.base(x), x, dy)
    chunks = dy.chunk(3, -1)
    for i in (2, 1, 0):
        w1, w2 = layer.w1_list[i].bfloat16(), layer.w2_list[i].bfloat16()
        h = F.linear(x.view(-1, layer.q1, layer.q2), w2)
        delta = torch.einsum("pq,nqm->npm", w1, h).reshape_as(chunks[i])
        dh, = torch.autograd.grad(delta, h, chunks[i])
        dx = torch.addmm(dx.view(-1, layer.q2), dh.reshape(-1, layer.p2), w2).view_as(x)
    return dx


class Norm(torch.autograd.Function):
    """Frozen RMS and optional head rotation; save the input view and FP32 inverse."""

    @staticmethod
    def forward(ctx, x, weight, rope):
        inv = (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        ctx.save_for_backward(x, weight, rope, inv)
        y = (x.float() * inv).to(x.dtype) * weight
        return rotate(y, rope) if rope is not None else y

    @staticmethod
    def backward(ctx, dy):
        x, weight, rope, inv = ctx.saved_tensors
        if rope is not None:
            sin, cos = rope.chunk(2, -1)
            dy = rotate(dy, torch.cat((-sin, cos), -1))
        g = (dy * weight).float()
        a = x.float() * inv
        return ((g - a * (g * a).mean(-1, keepdim=True)) * inv).to(x.dtype), None, None


def packed(raw, wq, wk, rope):
    q, k, v = raw.chunk(3, -1)
    shape = (-1, wq.numel())
    return (Norm.apply(q.unflatten(-1, shape), wq, rope),
            Norm.apply(k.unflatten(-1, shape), wk, rope), v.contiguous())


class CpuFlash:
    """Use the CPU Flash forward and its native O+LSE backward with the CUDA signature."""

    def __init__(self):
        self.forward_calls = self.backward_calls = 0

    def _scaled_dot_product_flash_attention(self, q, k, v):
        self.forward_calls += 1
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(q, k, v)
        return out, lse, None, None, q.size(2), k.size(2), None, None, None

    def _scaled_dot_product_flash_attention_backward(self, dy, q, k, v, out, lse, cq, ck,
                                                     mq, mk, dropout, causal, seed, offset):
        self.backward_calls += 1
        return torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(
            dy, q, k, v, out, lse, dropout, causal)


def model_for(factor, dtype, *, dim=48, layers=2):
    cfg = MOSSConfig(dim=dim, num_heads=3, ffn_dim=dim * 8 // 3, num_layers=layers,
                     text_dim=16, freq_dim=8, latent_channels=8)
    model = MOSSImageTransformer(cfg, attn_backend="sdpa").to(dtype)
    inject_lokr(model, factor=factor, unlock_heads=False)
    for _, _, w2, _ in iter_lokr_modules(model):
        torch.nn.init.normal_(w2, std=.08)
    return model


def stack(model, x, rope, h, qkv, ffn):
    project, feed = projections(h, ffn)
    for layer in model.layers:
        p = layer.proj
        y = Norm.apply(x, layer.norm1.weight, None)
        att = lean._attention(project(y, p["qkv"]), layer.q_norm.weight, layer.k_norm.weight,
                              rope, "flash", qkv)
        x = x + project(att, p["o"])
        x = x + feed(Norm.apply(x, layer.norm2.weight, None), p)
    return x


def saved_activations(model, x, rope, *flags):
    # The attention output is also the O input. Q and K are views of one raw allocation.
    fixed = {t.untyped_storage().data_ptr() for t in (*model.parameters(), rope)}
    saved = {}

    def pack(t):
        storage = t.untyped_storage()
        if storage.data_ptr() not in fixed:
            saved[storage.data_ptr()] = (t.dtype, storage.nbytes())
        return t.detach()

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        stack(model, x, rope, *flags)
    features = sum(dtype == x.dtype for dtype, _ in saved.values())
    return features, len(saved) - features, sum(n for _, n in saved.values())


class LeanTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.enterContext(patch.object(foundry_norm.Packed, "apply", packed))
        self.flash = self.enterContext(patch.object(lean, "aten", CpuFlash()))

    def check_values(self, got, expected, exact):
        for a, b in zip(got, expected, strict=True):
            if exact:
                self.assertTrue(torch.equal(a.contiguous().view(torch.uint8),
                                            b.contiguous().view(torch.uint8)))
            else:
                torch.testing.assert_close(a, b, atol=1e-5, rtol=0)

    def test_projection_gradients_and_packed_h(self):
        for f, dtype in itertools.product((4, 8), (torch.float32, torch.bfloat16)):
            for name, layer in model_for(f, dtype).layers[0].proj.items():
                with self.subTest(f=f, dtype=dtype, name=name):
                    x = torch.randn(1, 13, layer.base.in_features, dtype=dtype, requires_grad=True)
                    inputs = (x, *layer.w1_list, *layer.w2_list)
                    dy = torch.randn(1, 13, layer.base.out_features, dtype=dtype)
                    y = layer(x)
                    oracle = torch.autograd.grad(y, inputs, dy)
                    if dtype == torch.bfloat16:
                        oracle = (bf16_input_grad(layer, x, dy), *oracle[1:])
                    for replay in (False, True):
                        out = projections(replay, False)[0](x, layer)
                        packs = [t for t in out.grad_fn.saved_tensors if t.ndim == 3 and t.shape[1] == f]
                        self.assertEqual(len(packs), 0 if replay else len(layer.names))
                        for h, w2 in zip(packs, layer.w2_list):
                            self.assertTrue(torch.equal(h, Joint.replay_h(x, w2.to(dtype))))
                        values = (out, *torch.autograd.grad(out, inputs, dy))
                        if not replay:
                            baseline = values
                            self.check_values(values, (y, *oracle), dtype == torch.bfloat16)
                        else:
                            self.check_values(values, baseline, True)

    def test_joined_replay_and_single_attention_forward(self):
        for f, dtype in itertools.product((4, 8), (torch.float32, torch.bfloat16)):
            model = model_for(f, dtype)
            x = torch.randn(1, 13, 48, dtype=dtype, requires_grad=True)
            dy = torch.randn_like(x)
            rope = rope3d(model.config, 2, 5, 3, x.device).to(dtype)
            inputs = (x, *(p for p in model.parameters() if p.requires_grad))

            def values(y):
                return (y, *torch.autograd.grad(y, inputs, dy))

            baseline = values(stack(model, x, rope, False, False, False))
            if dtype == torch.float32:
                mod = torch.zeros(1, 6, 48)
                mod[:, [2, 5]] = 1
                y = x
                for layer in model.layers:
                    y = layer(y, rope, mod)
                self.check_values(baseline, values(y), False)
            for flags in itertools.product((False, True), repeat=3):
                with self.subTest(f=f, dtype=dtype, flags=flags):
                    self.flash.forward_calls = self.flash.backward_calls = 0
                    self.check_values(values(stack(model, x, rope, *flags)), baseline, True)
                    calls = len(model.layers) if flags[1] else 0
                    self.assertEqual((self.flash.forward_calls, self.flash.backward_calls), (calls, calls))

    def test_retained_activations(self):
        # One eighth of the model width, preserving head size and FFN expansion.
        layers, m = 3, 33
        model = model_for(8, torch.bfloat16, dim=384, layers=layers).bfloat16()
        x = torch.randn(1, m, 384, dtype=torch.bfloat16, requires_grad=True)
        rope = rope3d(model.config, 5, 6, 3, x.device).bfloat16()
        saved = saved_activations(model, x, rope, False, False, False)
        h = saved_activations(model, x, rope, True, False, False)
        norm = saved_activations(model, x, rope, True, True, False)
        full = saved_activations(model, x, rope, True, True, True)
        # Count distinct BF16 feature buffers and FP32 stats separately; charge both in bytes.
        self.assertEqual([r[:2] for r in (saved, h, norm, full)],
                         [(n * layers, s * layers) for n, s in ((17, 5), (11, 5), (8, 3), (6, 3))])
        for row, fraction in ((h, .35), (full, .55)):
            self.assertLessEqual(row[0], (1 - fraction) * saved[0])
            self.assertLessEqual(row[2], (1 - fraction) * saved[2])
        self.assertEqual(saved[2] - h[2], layers * m * 3968 * 2)
        self.assertEqual(h[2] - norm[2], layers * m * (3 * 384 * 2 + 2 * 3 * 4))
        self.assertEqual(norm[2] - full[2], layers * m * 3 * 1024 * 2)

    def test_partial_ffn_replay_retains_only_suffix(self):
        model = model_for(8, torch.bfloat16, layers=3)
        x = torch.randn(1, 13, 48, dtype=torch.bfloat16, requires_grad=True)
        grad = torch.randn_like(x)
        params = [p for name, p in model.named_parameters() if p.requires_grad and "ffn_" in name]
        _, feed = projections(True, False)

        def run(recompute_ffn_blocks):
            y = x
            for i, layer in enumerate(model.layers):
                block = feed(y, layer.proj, replay=i < recompute_ffn_blocks)
                saved = [t for t in block.grad_fn.saved_tensors if t is not None and t.ndim == 3]
                widths = [t.size(-1) for t in saved]
                self.assertEqual(widths, [48] if i < recompute_ffn_blocks else [48, 256, 128])
                y = y + block
            return y, *torch.autograd.grad(y, (x, *params), grad)

        ref = run(0)
        for count in (1, 2, 3):
            self.check_values(run(count), ref, True)

    def test_native_attention_signatures(self):
        with patch.object(lean, "aten", torch.ops.aten), torch.device("meta"):
            raw = torch.empty(1, 33, 1152, dtype=torch.bfloat16, requires_grad=True)
            w = raw.new_empty(128)
            rope = raw.new_empty(1, 33, 128)
            for backend in ("flash", "cudnn"):
                y = lean._attention(raw, w, w, rope, backend, True)
                dx, = torch.autograd.grad(y, raw, torch.empty_like(y))
                self.assertEqual(y.shape, (1, 33, 384))
                self.assertEqual((dx.shape, dx.dtype), (raw.shape, raw.dtype))

    def test_joint_optional_store(self):
        root = Path(lean.__file__).parent
        tree = ast.parse((root / "kron_joint.py").read_text())
        funcs = {fn.name: fn for fn in tree.body if isinstance(fn, ast.FunctionDef)}
        kernel = funcs["_joint"]
        arg = next(a for a in kernel.args.args if a.arg == "SAVE_H")
        self.assertEqual(ast.unparse(arg.annotation), "tl.constexpr")
        guard, = (n for n in kernel.body if isinstance(n, ast.If) and ast.unparse(n.test) == "SAVE_H")
        stores = [n for n in ast.walk(kernel) if isinstance(n, ast.Call)
                  and ast.unparse(n.func) == "tl.store" and ast.unparse(n.args[0]).startswith("H +")]
        self.assertEqual(len(stores), 1)
        self.assertIn(stores[0], ast.walk(guard))
        fused = funcs["fused"]
        self.assertEqual([a.arg for a in fused.args.kwonlyargs], ["save_h"])
        self.assertIs(ast.literal_eval(fused.args.kw_defaults[0]), True)
        alloc, = (n.value for n in fused.body if isinstance(n, ast.Assign)
                  and ast.unparse(n.targets[0]) == "packed")
        self.assertEqual(ast.unparse(alloc.test), "save_h")
        self.assertIsNone(ast.literal_eval(alloc.orelse))
        for name, save, only in (("fused", "save_h", "False"), ("replay_h", "True", "True")):
            launch, = (n for n in ast.walk(funcs[name]) if isinstance(n, ast.Call)
                       and ast.unparse(n.func).startswith("_joint["))
            flags = {k.arg: ast.unparse(k.value) for k in launch.keywords}
            self.assertEqual((flags["SAVE_H"], flags["H_ONLY"]), (save, only))
        for name in ("kron", "fast4", "fast5"):
            source = ast.parse((root / f"{name}.py").read_text())
            calls = [n for n in ast.walk(source) if isinstance(n, ast.Call) and ast.unparse(n.func) == "fused"]
            self.assertTrue(calls)
            self.assertFalse(any(k.arg == "save_h" for call in calls for k in call.keywords))

    def test_public_builder(self):
        with self.assertRaises(ValueError):
            gb10.make_lokr_fast5_lean_forward(None, sdpa_backend="math")
        with patch.object(torch.cuda, "is_available", return_value=False), self.assertRaises(RuntimeError):
            gb10.make_lokr_fast5_lean_forward(None)
