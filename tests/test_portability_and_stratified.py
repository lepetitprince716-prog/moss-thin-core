import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from moss_core import fp8_base, gb10
from moss_core.engine import backend_provenance
from moss_core.gb10 import lean
from moss_core.hw_caps import attention_context, detect_device_caps, resolve_attention
from moss_core.recipe import parse_args, recipe_sha256
from moss_foundry.loss import StratifiedShift5Sampler, sample_style_sigma

if __package__:
    from . import test_engine_v03
else:
    import test_engine_v03


def recipe(*flags, device="cpu"):
    return parse_args(["--dit", "model", "--cache", "data", "--out", "run", "--device", device, *flags])


def gpu(sm, gib):
    return dict(device="cuda", major=sm // 10, minor=sm % 10, gib=gib)


def distribution(draw):
    sigma = torch.tensor([draw() for _ in range(20_000)], dtype=torch.float64)
    # Invert shift5 after rounding; a few draws can cross a decile boundary.
    bins = (10 * sigma / (5 - 4 * sigma)).long().clamp_max(9)
    counts = torch.nn.functional.one_hot(bins, 10).view(-1, 10, 10).sum(1)
    hist = torch.bincount((sigma * 1000).round().long(), minlength=1001) / len(sigma)
    return counts.double().var(0).mean().item(), hist


class Sampling(unittest.TestCase):
    def test_coverage_and_marginal(self):
        uniform = torch.Generator().manual_seed(143)
        var, hist = distribution(lambda: sample_style_sigma(uniform, "shift5"))
        strat_var, strat_hist = distribution(StratifiedShift5Sampler(42).sample)
        self.assertLess(strat_var * 5, var)
        self.assertLess((hist - strat_hist).abs().max().item(), 0.015)
        self.assertLess((hist - strat_hist).cumsum(0).abs().max().item(), 0.015)

    def test_independent_cycles_and_state(self):
        sampler = StratifiedShift5Sampler(42)
        before = torch.get_rng_state()
        for _ in range(3):
            sampler.sample()
        state = sampler.state_dict()
        self.assertEqual(sorted(state["permutation"]), list(range(10)))
        self.assertEqual(state["slot"], 3)
        expected = [sampler.sample() for _ in range(21)]
        self.assertNotEqual(state["permutation"], sampler.state_dict()["permutation"])
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        other = StratifiedShift5Sampler(17)
        other.load_state_dict(state)
        self.assertEqual([other.sample() for _ in range(21)], expected)

    def test_toml_and_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "recipe.toml"
            path.write_text('sigma_sampling = "stratified10"\nattn_backend = "sdpa"\n')
            args = recipe("--config", str(path))
            self.assertEqual((args.sigma_sampling, args.requested_attn_backend), ("stratified10", "sdpa"))
            self.assertNotEqual(recipe_sha256(vars(args)), recipe_sha256(vars(recipe())))
            with self.assertRaisesRegex(ValueError, "shift5"):
                recipe("--config", str(path), "--sigma_mode", "shift2")
            args = recipe("--config", str(path), "--sigma_sampling", "uniform", "--attn_backend", "auto")
            self.assertEqual(vars(args), vars(recipe()))

    @patch.object(gb10, "is_available", return_value=True)
    def test_default_recipe_hashes(self, _):
        for hw, digest in (
            ({"device": "cpu"}, "a9854759165fdf50cae28f53e308ea48626421e2114f39445ee02eeebc6884fd"),
            (gpu(75, 8), "0dd86d2e31493446e8d8c1a5228ebad17c4406a2b04804e845012ae8730a7f0d"),
            (gpu(80, 24), "b0d6a2beb6086fdd2c57436bb608345c1970050ee7b472e327f22d42e1049cee"),
            (gpu(89, 16), "540bb0c6dc25c985741d244c3cfe010aa8c64aa54ec5f016c72489527ad6e694"),
            (gpu(90, 80), "ecdce5aa76551064bfed2a7f52b4a3ea7ab77bac842a63aab1667f0a860c3ad1"),
            (gpu(120, 16), "540bb0c6dc25c985741d244c3cfe010aa8c64aa54ec5f016c72489527ad6e694"),
            (gpu(121, 128), "45a459243731f5ab069ced1ff973a9a416143fa03e917f78bc8005af6ca44926"),
        ):
            with self.subTest(hw=hw), patch("moss_core.recipe.hardware", return_value=hw):
                for flags in ((), ("--attn_backend", "auto", "--sigma_sampling", "uniform")):
                    args = recipe(*flags, device=hw["device"])
                    self.assertEqual((args.sigma_sampling, args.requested_attn_backend), ("uniform", "auto"))
                    self.assertNotIn("sigma_sampling", vars(args))
                    self.assertEqual(recipe_sha256(vars(args)), digest)


class Training(unittest.TestCase):
    setUp = test_engine_v03.Resume.setUp
    fit = test_engine_v03.Resume.fit

    def rows(self, name):
        return [json.loads(line) for line in (self.root / name / "progress.jsonl").read_text().splitlines()]

    def test_exact_resume_and_exposure(self):
        flags = ("--views_dir", str(self.root), "--view_schedule", "full70_core20_anchor10")
        control = self.fit("control", 6, *flags)
        self.assertEqual([r["sigma"] for r in self.rows("control")], [0.97, 0.048, 0.128, 0.828, 0.961, 0.907])
        flags += ("--sigma_sampling", "stratified10")
        full = self.fit("full", 6, *flags)
        self.assertEqual(full["stem_hits"], control["stem_hits"])
        self.assertTrue(torch.equal(full["noise_rng"], control["noise_rng"]))
        self.assertEqual([(r["stem"], r["view"]) for r in self.rows("control")],
                         [(r["stem"], r["view"]) for r in self.rows("full")])
        self.assertEqual(self.fit("split", 3, *flags)["sigma_rng"]["slot"], 3)
        split = self.fit("split", 6, *flags, "--resume", "auto")
        self.assertEqual(split["skipped"], 0)
        for key in ("params", "optimizer", "sigma_rng", "noise_rng", "stem_hits"):
            torch.testing.assert_close(split[key], full[key], atol=0, rtol=0)
        sampler = StratifiedShift5Sampler(42)
        expected = [sampler.sample() for _ in range(6)]
        for name in ("full", "split"):
            self.assertEqual([r["sigma"] for r in self.rows(name)], expected)
        with self.assertRaisesRegex(ValueError, "sigma_sampling"):
            self.fit("split", 7, *flags[:-2], "--resume", "auto")

    def test_manifest_and_accumulation(self):
        flags = ("--sigma_sampling", "stratified10", "--grad_accum", "2", "--sigma_lineage", "core")
        full = self.fit("full", 6, *flags)
        self.fit("split", 3, *flags)
        split = self.fit("split", 6, *flags, "--resume", "auto")
        self.assertEqual(split["sigma_rng"]["slot"], 2)
        torch.testing.assert_close(split["params"], full["params"], atol=0, rtol=0)
        manifest = json.loads((self.root / "split" / "run_manifest.json").read_text())
        self.assertEqual(manifest["schema"], "moss.run_manifest.v1")
        self.assertEqual(manifest["backend_provenance"], dict(
            requested_base_quant="off", resolved_base_quant="off", kernel_family="linear",
            weight_layout="row_major", scale_recipe="none", fallback_occurred=False,
            activation_policy="save", blocks_to_swap=0, device_arch="cpu",
            requested_attn_backend="auto", resolved_attn_backend="sdpa", sigma_sampling="stratified10",
        ))


class Hardware(unittest.TestCase):
    @patch.object(gb10, "is_available", return_value=True)
    def test_dispatch(self, _):
        for sm, family in ((75, "turing"), (80, "ampere"), (86, "ampere"), (89, "ada"),
                           (90, "hopper"), (120, "blackwell"), (121, "blackwell")):
            for gib, profile, swap in ((8, "low8", 40), (12, "low12", 39), (16, "swap16", 38),
                                       (24, "swap24", 16), (128, "resident", 0)):
                hw = gpu(sm, gib)
                with self.subTest(sm=sm, gib=gib), patch("moss_core.recipe.hardware", return_value=hw):
                    caps = detect_device_caps(hw, is_windows=sm == 120, triton=True)
                    self.assertEqual((caps.arch_family, caps.arch, caps.vram_gib), (family, f"sm_{sm}", gib))
                    self.assertEqual((caps.is_uma, caps.is_windows), (sm == 121, sm == 120))
                    self.assertEqual(caps.supports_bf16, sm != 75)
                    self.assertEqual(caps.supports_triton, sm != 75)
                    self.assertEqual(caps.supports_fp8_scaled_mm, sm in (89, 90, 120, 121))
                    self.assertEqual(caps.supports_mxfp8, sm in (120, 121))
                    self.assertEqual(caps.recommended_hw_profile, profile)
                    args = recipe(device="cuda")
                    self.assertEqual(args.blocks_to_swap, swap)
                    self.assertEqual(args.gb10_fast, "fast4" if sm == 121 and not swap else "off")
                    if sm == 120 and gib == 16:
                        self.assertEqual((caps.recommended_attn_backend, args.activation_budget), ("cudnn", 0.25))
                    if sm in (80, 86, 89) and gib <= 12:
                        self.assertTrue(args.selective_olse and args.compile)
                        self.assertGreaterEqual(42 - swap, 2)
        self.assertFalse(detect_device_caps(gpu(89, 16), triton=False).supports_triton)

    @patch("moss_core.hw_caps._can_use")
    @patch("moss_core.recipe.hardware", return_value=gpu(89, 16))
    def test_attention_pinning_and_fallback(self, hw, available):
        caps = detect_device_caps(hw.return_value)
        available.side_effect = lambda name, *_: name == "flash"
        auto = recipe(device="cuda")
        self.assertEqual(resolve_attention(auto, caps, None, 128), ("flash", True))
        explicit = recipe("--attn_backend", "cudnn", device="cuda")
        with self.assertRaisesRegex(ValueError, "cudnn.*sm_89"):
            resolve_attention(explicit, caps, None, 128)
        for name in ("flash", "cudnn"):
            with self.assertRaisesRegex(ValueError, "cuda"):
                recipe("--attn_backend", name)
            with attention_context(name):
                cuda = torch.backends.cuda
                self.assertFalse(cuda.math_sdp_enabled() or cuda.mem_efficient_sdp_enabled())
                self.assertEqual(cuda.flash_sdp_enabled(), name == "flash")
                self.assertEqual(cuda.cudnn_sdp_enabled(), name == "cudnn")
        available.side_effect = None
        available.return_value = False
        self.assertEqual(resolve_attention(auto, caps, None, 128), ("sdpa", True))
        with self.assertRaisesRegex(ValueError, "flash"):
            resolve_attention(recipe("--attn_backend", "flash", device="cuda"), caps, None, 128)

    @patch("moss_core.hw_caps._can_use", return_value=True)
    @patch.object(gb10, "is_available", return_value=True)
    @patch("moss_core.recipe.hardware", return_value=gpu(121, 128))
    def test_resident_backends(self, hw, _, available):
        caps = detect_device_caps(hw.return_value)
        for mode in ("fast5", "fast5_lean"):
            for name in ("auto", "flash", "cudnn", "sdpa"):
                args = recipe("--gb10_fast", mode, "--attn_backend", name, device="cuda")
                expected = "flash" if name == "auto" else name
                self.assertEqual(resolve_attention(args, caps, None, 128), (expected, False))
        with self.assertRaisesRegex(ValueError, "Flash"):
            recipe("--gb10_fast", "fast4", "--attn_backend", "cudnn", device="cuda")
        available.side_effect = lambda name, *_: name == "cudnn"
        for flags in ((), ("--gb10_fast", "fast5_lean")):
            self.assertEqual(resolve_attention(recipe(*flags, device="cuda"), caps, None, 128), ("cudnn", True))
        with self.assertRaisesRegex(ValueError, "flash.*fast4"):
            resolve_attention(recipe("--gb10_fast", "fast4", device="cuda"), caps, None, 128)
        args = recipe("--gb10_fast", "fast5_lean", "--base_quant", "fp8", device="cuda")
        for nn in (True, False):
            layer = SimpleNamespace(base=SimpleNamespace(nn_layout=nn))
            model = SimpleNamespace(layers=[SimpleNamespace(proj={"qkv": layer})])
            record = backend_provenance(args, caps, model, "flash", False)
            self.assertEqual(record["resolved_base_quant"], "fp8")
            self.assertEqual(record["weight_layout"], "nn" if nn else "nt")
            self.assertEqual(record["fallback_occurred"], not nn)

    def test_lean_sdpa_uses_native_autograd(self):
        raw = torch.randn(1, 9, 48, requires_grad=True)
        heads = tuple(t.view(1, 9, 2, 8).transpose(1, 2) for t in raw.chunk(3, dim=-1))
        with patch.object(lean, "_heads", return_value=heads):
            out = lean._attention(raw, None, None, None, "sdpa", True)
        expected = torch.nn.functional.scaled_dot_product_attention(*heads).transpose(1, 2).flatten(2)
        self.assertTrue(torch.equal(out, expected))
        out.sum().backward()
        self.assertTrue(torch.isfinite(raw.grad).all())

    @patch.object(torch.version, "cuda", "12")
    @patch.object(fp8_base, "hardware")
    @patch.object(torch, "_scaled_mm")
    def test_ada_fp8_uses_column_major_rhs(self, mm, hw):
        device = torch.device("cuda")
        hw.return_value = gpu(80, 16)
        with self.assertRaisesRegex(ValueError, "sm_80"):
            fp8_base._supports_nn(device)
        mm.assert_not_called()
        hw.return_value = gpu(89, 16)
        q = torch.zeros(16, 16, dtype=torch.float8_e4m3fn)
        with patch.object(torch, "zeros", return_value=q), patch.object(torch, "ones", return_value=torch.tensor(1.)):
            self.assertFalse(fp8_base._supports_nn(device))
        mm.assert_called_once()
        self.assertEqual(mm.call_args.args[1].stride(), (1, 16))
