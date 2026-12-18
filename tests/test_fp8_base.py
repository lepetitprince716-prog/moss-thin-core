import ast
import copy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from moss_core import checkpoint, fp8_base
from moss_core.lora import inject_lora
from moss_core.model import MOSSConfig, MOSSImageTransformer
from moss_core.offload import HostMasters, checkpoint_blocks_olse
from moss_core.recipe import parse_args
from moss_foundry.lokr import inject_lokr


if __package__:
    from .test_gb10_lokr_v2 import _Ptr, _load, _store
else:
    from test_gb10_lokr_v2 import _Ptr, _load, _store


def cpu_cast_mx(x):
    """Run the production indexing and masking expressions one row tile at a time."""
    tree = ast.parse(Path(fp8_base.__file__).read_text())
    names = {"_cast_mx", "_mx_offset", "_encode_mx"}
    tree.body = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name in names]
    for f in tree.body:
        f.decorator_list = []
    tl = SimpleNamespace(constexpr=int, program_id=lambda _: pid, arange=torch.arange,
                         load=_load, store=_store, float32=torch.float32, uint8=torch.uint8,
                         max=torch.amax, abs=torch.abs, ceil=torch.ceil, log2=torch.log2,
                         exp2=torch.exp2, maximum=torch.clamp_min, where=torch.where)
    env = {"tl": tl}
    exec(compile(tree, fp8_base.__file__, "exec"), env)
    m, k = x.shape
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.full(((m + 127) // 128 * 128 * (k // 32),), 255, dtype=torch.uint8)
    block = 128 * (k // 32)
    for pid in range(scales.numel() // block):
        env["_cast_mx"](_Ptr(x), _Ptr(scales), _Ptr(q), x.numel(), k // 32, block)
    return q, scales


def reference_mm(a, b, sx, sw, *, out_dtype, use_fast_accum):
    assert not use_fast_accum
    assert a.dtype == b.dtype == torch.float8_e4m3fn
    return ((a.float() @ b.float()) * sx * sw).to(out_dtype)


class FrozenBase(unittest.TestCase):
    @patch("moss_core.recipe.hardware", return_value=dict(device="cuda", major=12, minor=1, gib=121))
    @patch("moss_core.gb10.is_available", return_value=True)
    def test_opt_in_and_resume(self, *_):
        flags = ["--dit", "model", "--cache", "cache", "--out", "run", "--device", "cuda", "--resume", "s"]
        original = parse_args(flags + ["--gb10_fast", "off"])
        self.assertEqual(original.base_quant, "off")
        self.assertNotIn("base_quant", vars(original))
        quant = parse_args(flags + ["--base_quant", "fp8"])
        self.assertEqual(quant.gb10_fast, "off")
        self.assertEqual(vars(quant)["base_quant"], "fp8")
        state = dict(schema=checkpoint.SCHEMA, step=1, config=vars(original))
        with patch("torch.load", return_value=state):
            self.assertIs(checkpoint.load_state(original), state)
            with self.assertRaisesRegex(ValueError, "base_quant"):
                checkpoint.load_state(quant)
        for extra in (["--device", "cpu"], ["--gb10_fast", "fast4"]):
            with self.assertRaisesRegex(ValueError, "base_quant"):
                parse_args(flags + ["--base_quant", "fp8", *extra])

    def test_only_frozen_bias_free_weights(self):
        for linear in (nn.Linear(32, 64, bias=False), nn.Linear(32, 64).requires_grad_(False)):
            with self.assertRaisesRegex(ValueError, "frozen"):
                fp8_base.FrozenFP8Linear(linear, "cpu", False)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            fp8_base.quantize_blocks(None, torch.device("cpu"))

    @patch("moss_core.fp8_base._supports_nn", return_value=False)
    def test_skip_blocks_keeps_bf16_projections(self, _):
        cfg = MOSSConfig(dim=32, ffn_dim=64, num_heads=2, num_layers=3, text_dim=16,
                         latent_channels=4, freq_dim=8)
        for wrapped in (False, True):
            model = MOSSImageTransformer(cfg, "sdpa").bfloat16().requires_grad_(False)
            if wrapped:
                inject_lokr(model, factor=4, unlock_heads=False)
            original = [{k: layer.base if wrapped else layer for k, layer in block.proj.items()}
                        for block in model.layers]
            with self.assertRaisesRegex(ValueError, "skip_blocks"):
                fp8_base.quantize_blocks(model, torch.device("cpu"), skip_blocks=(3,))
            fp8_base.quantize_blocks(model, torch.device("cpu"), skip_blocks=(0, 2))
            for i, block in enumerate(model.layers):
                for name, layer in block.proj.items():
                    base = layer.base if wrapped else layer
                    if i == 1:
                        self.assertIsInstance(base, fp8_base.FrozenFP8Linear)
                    else:
                        self.assertIs(base, original[i][name])
                        self.assertIsInstance(base, nn.Linear)
                        self.assertEqual(base.weight.dtype, torch.bfloat16)

    def test_tensor_scale_and_floor(self):
        x = torch.tensor([[1., -7.25, 0.], [2., -3., 4.]], dtype=torch.bfloat16).T
        for value, peak in ((x, 7.25), (torch.zeros_like(x), 1e-12), (x * 1e-15, 1e-12)):
            q, scale = fp8_base._quantize(value)
            expected = torch.tensor(peak, dtype=torch.float32) / 448
            torch.testing.assert_close(scale, expected, rtol=0, atol=0)
            self.assertEqual(q.dtype, torch.float8_e4m3fn)
            ref = (value.float() / expected).to(q.dtype)
            self.assertTrue(torch.equal(q.float(), ref.float()))

    def test_exactly_representable_linear_and_input_gradient(self):
        # With a peak of 7, the scale is 1/64 and all these integers are exact.
        torch.manual_seed(3)
        linear = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16).requires_grad_(False)
        linear.weight.copy_(torch.randint(-7, 8, linear.weight.shape))
        layer = fp8_base.FrozenFP8Linear(linear, "cpu", False)
        x = torch.randint(-7, 8, (16, 32)).bfloat16().requires_grad_()
        dy = torch.randint(-7, 8, (16, 64)).bfloat16()
        y = layer(x)
        dx, = torch.autograd.grad(y, x, dy)
        torch.testing.assert_close(y, linear(x), rtol=0, atol=0)
        torch.testing.assert_close(dx, dy @ linear.weight, rtol=0, atol=0)
        self.assertIsNone(layer.codes.grad)

    def test_one_weight_both_directions(self):
        torch.manual_seed(5)
        linear = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16).requires_grad_(False)
        x = torch.randn(2, 7, 32, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(2, 7, 128, dtype=x.dtype)[..., ::2]
        for native in (False, True):
            layer = fp8_base.FrozenFP8Linear(linear, "cpu", native)
            with patch("torch._scaled_mm", side_effect=reference_mm) as mm:
                y = layer(x)
                dx, = torch.autograd.grad(y, x, dy)
                self.assertEqual(mm.call_count, 2)
                rhs = mm.call_args.args[1]
                self.assertEqual(rhs.data_ptr() == layer.codes.data_ptr(), native)
                self.assertEqual(rhs.stride(0) == 1, not native)
            codes = layer.codes.view(torch.float8_e4m3fn)
            for inp, out, w in ((x, y, codes.T), (dy, dx, codes)):
                q, s = fp8_base._quantize(inp.detach())
                expected = reference_mm(q, w, s, layer.scale, out_dtype=x.dtype, use_fast_accum=False)
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
            self.assertIsNone(layer.codes.grad)

    @patch("moss_core.fp8_base._supports_nn", return_value=False)
    @patch("torch._scaled_mm", side_effect=reference_mm)
    def test_paged_adapters_and_selective_replay(self, *_):
        torch.manual_seed(14)
        cfg = MOSSConfig(dim=32, ffn_dim=64, num_heads=2, num_layers=3, text_dim=16,
                         latent_channels=4, freq_dim=8)
        for adapter in ("lora", "lokr"):
            model = MOSSImageTransformer(cfg, "sdpa").bfloat16()
            if adapter == "lora":
                inject_lora(model, 4, 4, adapter_dtype="fp32")
            else:
                inject_lokr(model, factor=4, unlock_heads=False)
            params = [p for p in model.parameters() if p.requires_grad]
            head = model.final_linear_video.weight
            fp8_base.quantize_blocks(model, torch.device("cpu"))
            self.assertIs(head, model.final_linear_video.weight)
            self.assertEqual(head.dtype, torch.bfloat16)
            self.assertEqual([p for p in model.parameters() if p.requires_grad], params)
            resident = copy.deepcopy(model)
            pager = HostMasters(model, "cpu", 2)
            self.addCleanup(pager.close)
            self.assertEqual(pager.host[0].nbytes, 4*32**2 + 3*32*64)
            checkpoint_blocks_olse(model.layers)
            inputs = torch.randn(1, 4, 2, 3), 825., torch.randn(1, 3, 16)
            outputs = [net(*inputs) for net in (model, resident)]
            self.assertTrue(torch.equal(*outputs))
            for y in outputs:
                y.float().square().mean().backward()
            for p, q in zip(params, (p for p in resident.parameters() if p.requires_grad)):
                self.assertEqual(p.grad.dtype, torch.float32)
                self.assertTrue(torch.equal(p.grad, q.grad))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9),
                         "requires CUDA FP8")
    def test_cuda_scaled_mm(self):
        torch.manual_seed(3)
        device = torch.device("cuda")
        base = nn.Linear(512, 1536, bias=False, dtype=torch.bfloat16).requires_grad_(False)
        layer = fp8_base.FrozenFP8Linear(base, device, fp8_base._supports_nn(device)).to(device)
        x = torch.randn(137, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
        torch.library.opcheck(fp8_base._mm, (x, layer.codes, layer.scale, False, layer.nn_layout))
        y = torch.compile(layer, fullgraph=True)(x)
        dy = torch.randn_like(y)
        dx, = torch.autograd.grad(y, x, dy)
        for actual, ref in ((y, base.to(device)(x)), (dx, dy @ base.weight)):
            err = (actual.float() - ref.float()).norm() / ref.float().norm()
            self.assertLess(err.item(), 0.05)

    @unittest.skipUnless(fp8_base.triton is not None and torch.cuda.is_available()
                         and torch.cuda.get_device_capability() >= (8, 9), "requires CUDA FP8 and Triton")
    def test_cuda_scale_across_tiles_and_masked_tail(self):
        x = torch.zeros(8195, dtype=torch.bfloat16)
        for index in (None, 4096, -1):
            if index is not None:
                x[index] = -7 if index == 4096 else 14
            ref, expected = fp8_base._quantize(x)
            q, scale = fp8_base._quantize(x.cuda())
            torch.testing.assert_close(scale.cpu(), expected, rtol=0, atol=0)
            self.assertTrue(torch.equal(q.view(torch.uint8).cpu(), ref.view(torch.uint8)))

    @unittest.skipUnless(fp8_base.triton is not None and torch.cuda.is_available()
                         and torch.cuda.get_device_capability() >= (12, 0), "requires Blackwell and Triton")
    def test_cuda_mxfp8_scale_layout(self):
        self.check_mxfp8_layout("cuda", fp8_base.quantize_mxfp8)

    def test_mxfp8_swizzled_padding(self):
        self.check_mxfp8_layout("cpu", cpu_cast_mx)

    def check_mxfp8_layout(self, device, quantize):
        for m, k in ((133, 256), (4155, 3840)):
            with self.subTest(m=m, k=k):
                exponent = torch.arange(m * (k // 32), device=device).view(m, -1) % 17 - 8
                x = (448 * torch.exp2(exponent.float())).repeat_interleave(32, dim=1).bfloat16()
                q, packed = quantize(x)
                tiles = packed.view(torch.uint8).view(-1, k // 128, 32, 4, 4)
                unpacked = tiles.permute(0, 3, 2, 1, 4).reshape(-1, k // 32)
                self.assertEqual(unpacked.size(0), (m + 127) // 128 * 128)
                self.assertTrue(torch.equal(unpacked[:m], (127 + exponent).byte()))
                self.assertTrue((unpacked[m:] == 0).all())
                self.assertTrue((q.float() == 448).all())
