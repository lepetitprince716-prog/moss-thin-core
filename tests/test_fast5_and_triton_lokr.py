import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode

from moss_core import checkpoint, triton_lokr
from moss_core.gb10.fast5 import situ_backward_ref
from moss_core.model import MOSSConfig, MOSSImageTransformer, situ
from moss_core.offload import HostMasters, checkpoint_blocks_olse
from moss_core.recipe import parse_args
from moss_foundry.lokr import LoKrLinear, inject_lokr, iter_lokr_modules


def resolve(*flags):
    return parse_args(["--dit", "model", "--cache", "cache", "--out", "run", *flags])


class FusedLoKr(unittest.TestCase):
    def test_situ_derivative(self):
        torch.manual_seed(19)
        edge = torch.tensor([-100., -25., 0., 25., 100.])
        for h, g in [(torch.randn(2048) * 20, torch.randn(2048) * 5),
                     (edge.repeat(5), edge.repeat_interleave(5))]:
            d = torch.randn_like(h)
            expected = torch.autograd.grad(situ(h.requires_grad_(), g.requires_grad_()), (h, g), d)
            for got, want in zip(situ_backward_ref(h, g, d), expected):
                self.assertLess((got - want).abs().max().item(), 1e-5)

    def test_eager_fallback_and_dense_oracle(self):
        torch.manual_seed(21)
        for f in (4, 8, 16, 3):
            for names in (("o",), ("q", "k", "v")):
                with self.subTest(f=f, names=names):
                    base = nn.Linear(48, len(names) * 96, bias=False)
                    layer = LoKrLinear(base, names, f, gate_buf=torch.tensor(.375))
                    for w in layer.w2_list:
                        nn.init.normal_(w, std=.1)
                    x = torch.randn(2, 5, 48, requires_grad=True)
                    grad = torch.randn(2, 5, base.out_features)
                    inputs = (x, *layer.parameters())

                    def values(y):
                        return (y, *torch.autograd.grad(y, inputs, grad))

                    eager = values(layer(x))
                    layer.fused_lokr = True
                    actual = values(layer(x))
                    dense = torch.cat([torch.kron(a, b) for a, b in zip(layer.w1_list, layer.w2_list)])
                    oracle = values(nn.functional.linear(x, base.weight + .375 * dense))
                    for got, want, ref in zip(actual, eager, oracle):
                        self.assertTrue(torch.equal(got, want))
                        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)

    def test_dw1_discards_cross_token_products(self):
        torch.manual_seed(33)
        for f in (4, 8, 16):
            dy, h = torch.randn(2, 3, 16, 17)
            partial = dy @ h.transpose(1, 2)
            expected = torch.einsum("mpn,mqn->pq", dy.reshape(-1, f, 17), h.reshape(-1, f, 17))
            torch.testing.assert_close(triton_lokr._reduce_dw1(partial, f), expected, atol=1e-5, rtol=1e-5)

    def test_fake_forward_and_autograd_shapes(self):
        with FakeTensorMode():
            for f in (4, 8, 16):
                def tensor(*shape, dtype=torch.bfloat16):
                    return torch.empty(shape, dtype=dtype, requires_grad=True)

                inputs = (tensor(7, f*19), tensor(3, f, f, dtype=torch.float32), tensor(3, 23, 19))
                y, h = triton_lokr._lokr(*inputs)
                self.assertEqual(y.shape, (7, 3*f*23))
                self.assertEqual(h.shape, (3, 7*f, 23))
                self.assertFalse(h.requires_grad)
                for grad, p in zip(torch.autograd.grad(y.sum(), inputs), inputs):
                    self.assertEqual((grad.shape, grad.dtype), (p.shape, p.dtype))

    @unittest.skipUnless(torch.cuda.is_available() and triton_lokr.triton is not None, "requires CUDA Triton")
    def test_packed_operator_and_strided_axis(self):
        torch.manual_seed(42)
        def bf(*shape):
            return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

        x = bf(67, 512).requires_grad_()
        a = torch.randn(3, 8, 8, device="cuda", requires_grad=True)
        b = bf(3, 64, 64).requires_grad_()
        torch.library.opcheck(triton_lokr._lokr, (x, a, b))
        dy = bf(67, 1536)[:, 512:1024]
        torch.library.opcheck(triton_lokr._axis, (dy, a[1].detach(), bf(67*8, 64)))
        layer = LoKrLinear(nn.Linear(512, 1536, device="cuda", dtype=x.dtype, bias=False),
                           ("q", "k", "v"), fused_lokr=True)
        # Compare the same GEMM backend: an eager GEMM and Inductor can round differently.
        self.assertTrue(torch.equal(layer(x), layer.base(x)))
        y = torch.compile(layer, fullgraph=True)(x)
        native = torch.compile(layer._eager, fullgraph=True)(x)
        self.assertTrue(torch.equal(y, native))
        dx, dw = torch.autograd.grad(y.sum(), (x, layer.weight))
        ref = torch.autograd.grad(native.sum(), (x, layer.weight))
        torch.testing.assert_close((dx, dw), ref)

    def test_cpu_paged_selective_fullgraph(self):
        torch.manual_seed(35)
        cfg = MOSSConfig(dim=16, num_heads=2, num_layers=3, text_dim=12,
                         latent_channels=4, freq_dim=8, ffn_dim=24)
        model = MOSSImageTransformer(cfg, attn_backend="sdpa")
        gate = inject_lokr(model, factor=4, unlock_heads=False, fused_lokr=True)
        gate.fill_(.625)
        for _, _, w2, _ in iter_lokr_modules(model):
            nn.init.normal_(w2, std=.1)
        reference = copy.deepcopy(model)
        for block in reference.layers:
            for layer in block.proj.values():
                self.assertTrue(layer.fused_lokr)
                layer.fused_lokr = False
        pager = HostMasters(model, "cpu", 2)
        self.addCleanup(pager.close)
        checkpoint_blocks_olse(model.layers)
        # Use the same weak-reference cleanup as a registered backend.
        if hasattr(torch._dynamo.config, "invalidate_compile_context_weakrefs"):
            self.enterContext(torch._dynamo.config.patch(invalidate_compile_context_weakrefs=True))

        def capture(gm, example_inputs):
            return gm.forward

        for block in model.layers:
            block.forward = torch.compile(block.forward, fullgraph=True, backend=capture)
        args = torch.randn(1, 4, 2, 3), 825., torch.randn(1, 3, 12)
        outputs = []
        for net in (reference, model):
            y = net(*args)
            outputs.append(y)
            y.square().mean().backward()
        self.assertTrue(torch.equal(*outputs))
        for p, q in zip(reference.parameters(), model.parameters()):
            if p.requires_grad:
                self.assertTrue(torch.equal(p.grad, q.grad))

    @patch("moss_core.recipe.hardware", return_value=dict(device="cuda", major=12, minor=1, gib=121))
    @patch("moss_core.gb10.is_available", return_value=True)
    def test_runtime(self, *_):
        def gpu(*flags):
            return resolve("--device", "cuda", "--hw", "auto", *flags)

        self.assertEqual(gpu().gb10_fast, "fast4")
        self.assertFalse(gpu().fused_lokr)
        for mode in ("fast3", "fast4", "fast5"):
            args = gpu("--gb10_fast", mode)
            self.assertEqual((args.gb10_fast, args.sdpa_backend), (mode, "flash"))
        self.assertEqual(gpu("--gb10_fast", "fast5", "--sdpa_backend", "cudnn").sdpa_backend, "cudnn")
        args = gpu("--fused_lokr", "--factor", "16", "--selective_olse")
        self.assertTrue(args.compile and args.fused_lokr and args.selective_olse)
        self.assertEqual(args.gb10_fast, "off")
        for flags in (("--gb10_fast", "fast5", "--factor", "4"),
                      ("--gb10_fast", "fast5", "--fused_lokr"),
                      ("--gb10_fast", "fast5", "--blocks_to_swap", "1"),
                      ("--adapter", "lora", "--fused_lokr"), ("--sdpa_backend", "cudnn")):
            with self.assertRaises(ValueError):
                gpu(*flags)

    def test_pre_kernel_snapshot_defaults(self):
        args = resolve("--device", "cpu", "--resume", "snapshot")
        old = {k: v for k, v in vars(args).items() if k not in ("sdpa_backend", "fused_lokr")}
        with patch("torch.load", return_value=dict(schema=checkpoint.SCHEMA, step=1, config=old)):
            self.assertEqual(checkpoint.load_state(args)["step"], 1)
            args.fused_lokr = True
            with self.assertRaisesRegex(ValueError, "fused_lokr"):
                checkpoint.load_state(args)
