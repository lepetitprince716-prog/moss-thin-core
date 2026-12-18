"""CPU real-tensor unit tests for moss_foundry (exact Kronecker, phase-balanced views,
gauge-aligned Factor EMA / SWA, dose-preserving tail cosine LR, selective O+LSE, and GB10 CLI validation)."""
from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moss_foundry.caption_schema import build_vlm_caption_prompt, lint_style_caption
from moss_foundry.lokr import LoKrFactorEMA, LoKrLinear, align_lokr_gauge, export_lokr, lokr_diagnostics, swa_lokr_checkpoints
from moss_foundry.loss import compute_g_sigma, latent_edge_loss
from moss_foundry.train import compute_lr_mult, epoch_order, validate_runtime_args
from moss_foundry.views import compute_stem_phase_offsets, load_extra_views, select_view, stem_from_text_path


class _DummyBlock(torch.nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.proj = torch.nn.ModuleDict(
            {
                "qkv": LoKrLinear(torch.nn.Linear(dim, dim * 3, bias=False), ("q", "k", "v"), factor=8, w1_gain=0.5),
                "o": LoKrLinear(torch.nn.Linear(dim, dim, bias=False), ("o",), factor=8, w1_gain=0.5),
                "ffn_up_gate": LoKrLinear(torch.nn.Linear(dim, dim * 2, bias=False), ("ffn_up_gate",), factor=8, w1_gain=0.5),
                "ffn_down": LoKrLinear(torch.nn.Linear(dim, dim, bias=False), ("ffn_down",), factor=8, w1_gain=0.5),
            }
        )


class _DummyModel(torch.nn.Module):
    def __init__(self, n_layers: int = 3):
        super().__init__()
        self.layers = torch.nn.ModuleList([_DummyBlock() for _ in range(n_layers)])


class FoundryCpuTests(unittest.TestCase):
    def test_kron_exact_forward_and_backward(self):
        torch.manual_seed(42)
        for o, i in [(256, 256), (256, 128), (128, 256), (64, 256), (256, 64)]:
            base = torch.nn.Linear(i, o, bias=False)
            gate_buf = torch.tensor(0.75, dtype=torch.float32)
            mod = LoKrLinear(base, ("test",), factor=8, w1_gain=0.5, gate_buf=gate_buf)
            with torch.no_grad():
                mod.w2_list[0].normal_(0.0, 0.05)

            x1 = torch.randn(2, 7, i, requires_grad=True)
            x2 = x1.detach().clone().requires_grad_(True)
            w1_ref = mod.w1_list[0].detach().clone().requires_grad_(True)
            w2_ref = mod.w2_list[0].detach().clone().requires_grad_(True)

            y_fast = mod(x1)
            y_ref = base(x2) + F.linear(x2, torch.kron(w1_ref, w2_ref)) * 0.75
            self.assertLess((y_fast - y_ref).abs().max().item(), 1e-5)

            grad_out = torch.randn_like(y_fast)
            y_fast.backward(grad_out)
            y_ref.backward(grad_out)
            self.assertLess((x1.grad - x2.grad).abs().max().item(), 1e-5)
            self.assertLess((mod.w1_list[0].grad - w1_ref.grad).abs().max().item(), 1e-4)
            self.assertLess((mod.w2_list[0].grad - w2_ref.grad).abs().max().item(), 1e-4)

            gate_buf.fill_(0.30)
            y_low = mod(x1.detach())
            y_low_ref = base(x1.detach()) + F.linear(x1.detach(), torch.kron(w1_ref.detach(), w2_ref.detach())) * 0.30
            self.assertLess((y_low - y_low_ref).abs().max().item(), 1e-5)

    def test_g_sigma_and_edge_loss(self):
        self.assertEqual(compute_g_sigma(0.95, 0.30, 0.65, 0.78), 0.30)
        self.assertEqual(compute_g_sigma(0.50, 0.30, 0.65, 0.78), 1.00)
        mid = compute_g_sigma(0.715, 0.30, 0.65, 0.78)
        self.assertTrue(0.60 < mid < 0.70)
        gt = torch.randn(1, 32, 16, 16)
        pred = gt.clone().requires_grad_(True)
        l0 = latent_edge_loss(pred, gt)
        self.assertLess(l0.item(), 0.02)
        l0.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_multiview_100pct_coverage_and_balanced_late_window(self):
        self.assertEqual(stem_from_text_path(Path("sample_001.moss_te.safetensors")), "sample_001")
        views = [select_view(i, "full70_core20_anchor10") for i in range(20)]
        self.assertEqual(views.count("full"), 14)
        self.assertEqual(views.count("core"), 4)
        self.assertEqual(views.count("anchor"), 2)

        stems = {f"img_{i:03d}" for i in range(69)}
        offsets = compute_stem_phase_offsets(stems, "full70_core20_anchor10", mode="balanced")
        hits = {s: 0 for s in stems}
        ordered = sorted(stems) * 2
        late_views = []
        for step in range(1, 1601):
            st = ordered[(step - 1) % len(ordered)]
            v = select_view(hits[st], "full70_core20_anchor10", offsets[st])
            hits[st] += 1
            if step > 1400:
                late_views.append(v)
        self.assertGreaterEqual(late_views.count("core"), 30)
        self.assertGreaterEqual(late_views.count("anchor"), 15)
        self.assertLessEqual(late_views.count("full"), 155)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "core").mkdir()
            (root / "anchor").mkdir()
            s2 = {"img_001", "img_002"}
            for s in s2:
                save_file({"embeds": torch.randn(22, 4096, dtype=torch.bfloat16)}, str(root / "core" / f"{s}.moss_te.safetensors"))
            save_file({"embeds": torch.randn(12, 4096, dtype=torch.bfloat16)}, str(root / "anchor" / "_shared.moss_te.safetensors"))
            cache, mn, mx = load_extra_views(root, s2, "full70_core20_anchor10")
            self.assertEqual(len(cache), 4)
            self.assertEqual(mn, 12)
            self.assertEqual(mx, 22)

    def test_tail_cosine_dose_preservation_and_high_res_sampling(self):
        lr0 = 3.8e-5
        integral = sum(lr0 * compute_lr_mult(s, 1600, "tail_cosine", 1200, 0.0) for s in range(1, 1601))
        self.assertAlmostEqual(integral, 1400 * lr0, places=9)
        sq_tail = sum(compute_lr_mult(s, 1600, "tail_cosine", 1200, 0.0) ** 2 for s in range(1201, 1601))
        self.assertAlmostEqual(sq_tail, 150.0, places=3)

        fake_samples = []
        for i in range(40):
            fake_samples.append(types.SimpleNamespace(text=Path(f"s_{i:02d}.moss_te.safetensors"), n_img=100, n_text=20))
            fake_samples.append(types.SimpleNamespace(text=Path(f"s_{i:02d}.moss_te.safetensors"), n_img=200, n_text=20))
        stream = epoch_order(fake_samples, seed=42, high_res_prob=0.70)
        draws = [next(stream) for _ in range(400)]
        hi_frac = sum(1 for x in draws if x.n_img == 200) / len(draws)
        self.assertTrue(0.62 <= hi_frac <= 0.78, f"unexpected hi_frac={hi_frac}")
        per_stem = {f"s_{i:02d}": 0 for i in range(40)}
        for x in draws:
            per_stem[stem_from_text_path(x.text)] += 1
        self.assertTrue(all(v == 10 for v in per_stem.values()))

    def test_single_resolution_stem_does_not_disable_weighting(self):
        samples = [types.SimpleNamespace(text=Path(stem + ".moss_te.safetensors"), n_img=n, n_text=1)
                   for stem, n in (("paired", 100), ("single", 150), ("paired", 200))]
        for probability, wanted in ((0.0, 100), (1.0, 200)):
            stream = epoch_order(samples, seed=42, high_res_prob=probability)
            for _ in range(10):
                self.assertCountEqual([next(stream).n_img, next(stream).n_img], [150, wanted])

    def test_gauge_aligned_factor_ema_and_offline_swa(self):
        torch.manual_seed(7)
        model = _DummyModel(n_layers=2)
        with torch.no_grad():
            for p in model.parameters():
                p.normal_(0.0, 0.05)

        w1 = model.layers[0].proj["o"].w1_list[0].detach().clone()
        w2 = model.layers[0].proj["o"].w2_list[0].detach().clone()
        w1_a, w2_a = align_lokr_gauge(-2.5 * w1, w2 / -2.5, w1)
        self.assertLess((torch.kron(w1_a, w2_a) - torch.kron(w1, w2)).abs().max().item(), 1e-5)
        self.assertLess((w1_a - w1).abs().max().item(), 1e-5)

        ema = LoKrFactorEMA(half_life=4.0)
        ema.update(model)
        with torch.no_grad():
            for blk in model.layers:
                for mod in blk.proj.values():
                    for w2p in mod.w2_list:
                        w2p.add_(torch.randn_like(w2p) * 0.005)
        ema.update(model)

        diag = lokr_diagnostics(model)
        self.assertIn("EFF_dW_attn", diag)
        self.assertIn("EFF_dW_ffn", diag)
        self.assertIn("EFF_dW_early", diag)

        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "ckpt1.safetensors"
            p2 = Path(td) / "ckpt2.safetensors"
            p_ema = Path(td) / "ema.safetensors"
            p_swa = Path(td) / "swa.safetensors"
            export_lokr(model, str(p1))
            with torch.no_grad():
                for blk in model.layers:
                    for mod in blk.proj.values():
                        for w2p in mod.w2_list:
                            w2p.add_(0.01)
            export_lokr(model, str(p2))
            ema.export_safetensors(p_ema)
            res = swa_lokr_checkpoints([p1, p2], p_swa)
            self.assertEqual(res["n_slices"], 12.0)
            with safe_open(str(p1), framework="pt") as f1, safe_open(str(p2), framework="pt") as f2, safe_open(str(p_swa), framework="pt") as fs:
                k1 = "diffusion_model.layers.0.proj.o.lokr_w1"
                k2 = "diffusion_model.layers.0.proj.o.lokr_w2"
                exact_avg = 0.5 * (
                    torch.kron(f1.get_tensor(k1).float(), f1.get_tensor(k2).float())
                    + torch.kron(f2.get_tensor(k1).float(), f2.get_tensor(k2).float())
                )
                swa_prod = torch.kron(fs.get_tensor(k1).float(), fs.get_tensor(k2).float())
                rel_err = (swa_prod - exact_avg).norm().item() / max(exact_avg.norm().item(), 1e-8)
                self.assertLess(rel_err, 0.01)

    def test_caption_schema_contract(self):
        good_full = (
            "One woman sits on the right in left-facing profile, her chin supported by her hand and a red candy "
            "stick at her lips. A dark headrest fills the right edge. A red window frame cuts diagonally across "
            "the left, with a street and overhead wires beyond the glass. Sunlight from the left falls across her "
            "black hair and olive coat."
        )
        good_core = "A woman in profile rests her chin on her hand beside a car window, red candy at her lips."
        good_anchor = "one woman"
        self.assertTrue(lint_style_caption(good_full, "full").ok)
        self.assertTrue(lint_style_caption(good_core, "core").ok)
        self.assertTrue(lint_style_caption(good_anchor, "anchor").ok)

        bad_style = good_full + " Drawn in flat cel-shaded anime illustration style with crisp ink lines."
        res_style = lint_style_caption(bad_style, "full")
        self.assertFalse(res_style.ok)
        self.assertTrue(any("banned_style_word" in e for e in res_style.errors))

        bad_age = "A young woman stands by a blue fence holding a black umbrella in the rain."
        res_age = lint_style_caption(bad_age, "core")
        self.assertFalse(res_age.ok)
        self.assertTrue(any("banned_age_word" in e for e in res_age.errors))

        self.assertIn("HARD BANS", build_vlm_caption_prompt())

    def test_runtime_arg_validation(self):
        base = dict(
            adapter="lokr",
            rank=32,
            alpha=32.0,
            qkv_mode="fused",
            factor=8,
            blocks_to_swap=0,
            unlock_heads=False,
            high_noise_floor=1.0,
            compile=False,
            grad_checkpointing=False,
            selective_olse=False,
            gb10_fast="fast4",
        )
        validate_runtime_args(types.SimpleNamespace(**base))
        validate_runtime_args(types.SimpleNamespace(**{**base, "gb10_fast": "fast3"}))
        validate_runtime_args(types.SimpleNamespace(**{**base, "gb10_fast": "fast2", "adapter": "lora"}))
        validate_runtime_args(types.SimpleNamespace(**{**base, "gb10_fast": "off", "blocks_to_swap": 38, "compile": True, "selective_olse": True}))

        bad_cases = [
            {"gb10_fast": "off", "grad_checkpointing": True, "selective_olse": True},
            {"blocks_to_swap": 38},
            {"factor": 4},
            {"unlock_heads": True},
            {"high_noise_floor": 0.3},
            {"compile": True},
            {"selective_olse": True},
            {"gb10_fast": "fast2", "adapter": "lokr"},
            {"gb10_fast": "fast2", "adapter": "lora", "rank": 16},
        ]
        for patch in bad_cases:
            with self.assertRaises(ValueError, msg=f"expected failure for {patch}"):
                validate_runtime_args(types.SimpleNamespace(**{**base, **patch}))


if __name__ == "__main__":
    unittest.main()
