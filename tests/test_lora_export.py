import copy
import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from moss_core.lora import diagnostics, export_lora, inject_lora, projections, top_sv_fraction
from moss_core.model import MOSSConfig, MOSSImageTransformer, stream_fp32_


def tiny(depth):
    cfg = MOSSConfig(dim=16, ffn_dim=24, num_heads=2, num_layers=depth,
                     text_dim=12, freq_dim=8, latent_channels=4)
    return stream_fp32_(MOSSImageTransformer(cfg).bfloat16())


class LoRAExport(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)

    def test_shared_and_independent_nonzero_deltas(self):
        fused = tiny(2)
        separate = copy.deepcopy(fused)
        inputs = torch.randn(1, 4, 3, 2), 913., torch.randn(1, 4, 12)
        baseline = fused(*inputs).detach()
        inject_lora(fused, 4, 2)
        inject_lora(separate, 4, 2, "independent")
        self.assertTrue(torch.equal(fused(*inputs), baseline))
        with torch.no_grad():
            for left, right in zip(projections(fused), projections(separate)):
                _, _, a, b, _ = left
                self.assertEqual(b.count_nonzero().item(), 0)
                self.assertLessEqual(a.abs().max().item(), 1 / math.sqrt(a.size(1)) + 1e-7)
                self.assertGreater(a.norm().item(), 0)
                b.normal_(std=0.25)
                right[2].copy_(a)
                right[3].copy_(b)
        y = fused(*inputs)
        self.assertFalse(torch.equal(y, baseline))
        torch.testing.assert_close(y, separate(*inputs))
        y.square().mean().backward()
        for p in fused.parameters():
            if p.requires_grad:
                self.assertEqual(p.grad.dtype, torch.float32)
                self.assertTrue(torch.isfinite(p.grad).all())
            else:
                self.assertIsNone(p.grad)

    def test_base_counts_storage_and_native_keys(self):
        names = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
        for mode, count, shared in (("fused", 420, 42), ("independent", 504, 0)):
            model = tiny(42)
            inject_lora(model, 3, 3, mode)
            self.assertEqual(sum(p.requires_grad for p in model.parameters()), count)
            self.assertEqual(len(list(projections(model))), 252)
            shared_count = sum(len({id(a) for a, _ in block.proj["qkv"].pairs()}) == 1
                               for block in model.layers)
            self.assertEqual(shared_count, shared)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "adapter.safetensors"
                export_lora(model, path)
                state = load_file(path)
                expected = {f"diffusion_model.layers.{i}.proj.{name}.lora_{letter}.weight"
                            for i in range(42) for name in names for letter in "AB"}
                self.assertEqual(set(state), expected)
                self.assertEqual(len(state), 504)
                self.assertTrue(all(t.dtype == torch.bfloat16 for t in state.values()))
                for i, name, a, b, _ in projections(model):
                    key = f"diffusion_model.layers.{i}.proj.{name}"
                    self.assertTrue(torch.equal(state[key + ".lora_A.weight"], a.bfloat16()))
                    self.assertTrue(torch.equal(state[key + ".lora_B.weight"], b.bfloat16()))

    def test_exclusion_alpha_and_fp32_shared_export(self):
        model = tiny(42)
        inject_lora(model, 4, 1.5, exclude_layer22=True)
        with torch.no_grad():
            for j, (_, _, _, b, _) in enumerate(projections(model)):
                b.fill_(j + 1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scaled.safetensors"
            export_lora(model, path, torch.float32)
            state = load_file(path)
            self.assertEqual(len(state), 492 + 246)
            self.assertFalse(any(".layers.22." in k for k in state))
            for i, name, a, b, _ in projections(model):
                prefix = f"diffusion_model.layers.{i}.proj.{name}"
                self.assertEqual(state[prefix + ".alpha"].item(), 1.5)
                for letter, p in (("A", a), ("B", b)):
                    torch.testing.assert_close(state[f"{prefix}.lora_{letter}.weight"], p)
            self.assertEqual(diagnostics(model)["EFF_dW"]["l22"], 0)

    def test_gram_means_match_dense_deltas(self):
        model = tiny(42)
        inject_lora(model, 3, 0.75)
        dense = []
        with torch.no_grad():
            for i, name, a, b, _ in projections(model):
                b.normal_(std=(i + 1) / 100)
                delta = 0.25 * b.double() @ a.double()
                keys = {"all", "ffn" if name.startswith("ffn") else "attn",
                        ["early", "mid", "late"][i // 14]}
                if i == 22:
                    keys.add("l22")
                dense.append((keys, delta.norm().item(), delta.square().mean().sqrt().item()))
        result = diagnostics(model)
        for group in ("all", "attn", "ffn", "early", "mid", "late", "l22"):
            for j, metric in enumerate(("EFF_dW", "EFF_RMS"), 1):
                selected = [row[j] for row in dense if group in row[0]]
                self.assertAlmostEqual(result[metric][group], sum(selected) / len(selected), places=12)
        q22 = next((a, b) for i, name, a, b, _ in projections(model) if i == 22 and name == "q")
        s_ref = torch.linalg.svdvals(q22[1].double() @ q22[0].double())
        self.assertAlmostEqual(result["depth"]["sv22"], (s_ref[0] / s_ref.norm()).item(), places=12)
        self.assertIsNotNone(result["depth"]["o_ratio"])
        self.assertIsNotNone(result["depth"]["q_ratio"])

    def test_top_sv_fraction_exact_on_noncommuting_matrices(self):
        # Non-commuting B^T B and A A^T where eigvalsh((B^T B)@(A A^T)) is invalid (>1).
        b = torch.tensor([[1.0, 0.0], [0.0, 2.0]], dtype=torch.float32)
        a = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float32)
        s = torch.linalg.svdvals(b.double() @ a.double())
        self.assertAlmostEqual(top_sv_fraction(a, b), (s[0] / s.norm()).item(), places=12)
        self.assertLessEqual(top_sv_fraction(a, b), 1.0 + 1e-12)
        self.assertIsNone(top_sv_fraction(a, torch.zeros_like(b)))

    def test_fp32_adapter_casts_to_bf16_before_residual_add(self):
        model = tiny(2).bfloat16()
        inject_lora(model, 4, 4.0, qkv_mode="fused", adapter_dtype="fp32")
        layer = model.layers[0].proj["qkv"]
        with torch.no_grad():
            for b in layer.lora_B:
                b.normal_(std=0.05)
        x = torch.randn(2, 5, 16, dtype=torch.bfloat16)
        out = layer(x)
        self.assertEqual(out.dtype, torch.bfloat16)
        b_cat = torch.cat(list(layer.lora_B))
        expected = layer.base(x) + F.linear(F.linear(x.float(), layer.lora_A[0]), b_cat).to(torch.bfloat16)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        out.float().square().mean().backward()
        self.assertEqual(layer.lora_A[0].grad.dtype, torch.float32)
        self.assertTrue(all(b.grad is not None and b.grad.dtype == torch.float32 for b in layer.lora_B))
