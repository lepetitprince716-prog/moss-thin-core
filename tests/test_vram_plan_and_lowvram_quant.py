import contextlib
import io
import json
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import torch

from moss_core import engine, fp8_base, recipe
from moss_core.hw_caps import detect_device_caps, estimate_vram_plan
from moss_core.lora import inject_lora
from moss_core.model import MOSSConfig, MOSSImageTransformer
from moss_core.offload import HostMasters


def gpu(sm, gib):
    return dict(device="cuda", major=sm // 10, minor=sm % 10, gib=gib)


def training_args(hw, *flags):
    with patch.object(recipe, "hardware", return_value=hw):
        return recipe.parse_args(["--device", "cuda", "--dit", "model", "--cache", "data", "--out", "run", *flags])


class VramPlan(unittest.TestCase):
    def plan(self, *flags):
        output = io.StringIO()
        with (contextlib.redirect_stdout(output),
              patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA probe")),
              patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError("CUDA init")),
              patch.object(engine, "train", side_effect=AssertionError("training")),
              patch.object(engine, "load_transformer", side_effect=AssertionError("weight load"))):
            self.assertEqual(engine.main(["--plan-vram", *flags]), 0)
        return json.loads(output.getvalue())

    def test_offline_dispatch(self):
        for sm, gib, os, profile, swap, policy in (
            (75, 8, "windows", "low8", 40, "selective_olse"),
            (89, 8, "windows", "low8", 40, "selective_olse"),
            (120, 8, "windows", "low8", 40, "selective_olse"),
            (86, 12, "linux", "low12", 39, "selective_olse"),
            (89, 12, "windows", "low12", 39, "selective_olse"),
            (89, 16, "linux", "swap16", 38, "compile_budget_0.25"),
            (120, 16, "windows", "swap16", 38, "compile_budget_0.25"),
            (80, 24, "linux", "swap24", 16, "compile_budget_0.25"),
            (89, 24, "windows", "swap24", 16, "compile_budget_0.25"),
            (90, 80, "linux", "resident", 0, "compile_budget_1.0"),
            (121, 128, "linux", "resident", 0, "save"),
        ):
            with self.subTest(sm=sm, gib=gib):
                p = self.plan(f"{sm}:{gib}:{os}")
                self.assertEqual(p["target_source"], "explicit")
                self.assertEqual((p["arch"], p["hw_profile"], p["activation_policy"]), (f"sm_{sm}", profile, policy))
                self.assertEqual((p["blocks_to_swap"], p["resident_blocks"]), (swap, 42 - swap))
                self.assertEqual((p["base_quant"], p["block_mib"]), ("off", 216))
                self.assertEqual((p["is_uma"], p["is_windows"]), (sm == 121, os == "windows"))
                self.assertAlmostEqual(p["estimated_dxgi_or_rss_gib"] - p["estimated_alloc_gib"],
                                       .68 if os == "windows" else 0, places=3)
                self.assertTrue(p["fits_device_budget"])
                self.assertEqual(bool(p["warnings"]), sm == 75)
        example = self.plan()
        self.assertEqual((example["target_source"], example["hw_profile"]), ("profile_example", "swap16"))
        self.assertEqual(self.plan("--preset", "low_vram_8gb")["vram_gib"], 8)
        self.assertEqual(self.plan("86:12:linux", "--hw", "low12")["blocks_to_swap"], 38)

    def test_peak_calibration(self):
        for flags, mib in (
            ([], 11108), (["--selective_olse"], 5538),
            (["--selective_olse", "--base_quant", "fp8"], 5106),
            (["--selective_olse", "--base_quant", "fp8", "--blocks_to_swap", "0"], 9210),
            (["--hw", "low8"], 4944),
        ):
            with self.subTest(flags=flags):
                p = self.plan("120:16:windows", *flags)
                self.assertAlmostEqual(p["estimated_alloc_gib"] * 1024, mib, delta=2)
        small = self.plan("89:8:windows", "--base_quant", "fp8")
        self.assertAlmostEqual(small["estimated_alloc_gib"], 4.62, places=2)
        self.assertAlmostEqual(small["estimated_dxgi_or_rss_gib"], 5.30, places=2)
        self.assertTrue(small["fits_device_budget"])
        fp8 = self.plan("120:12:windows", "--base_quant", "fp8")
        mx = self.plan("120:12:windows", "--base_quant", "mxfp8")
        self.assertEqual((mx["blocks_to_swap"], mx["block_mib"]), (38, 108))
        self.assertAlmostEqual(mx["estimated_alloc_gib"] - fp8["estimated_alloc_gib"], 42 * 108 / 32 / 1024, delta=.001)

    def test_uma_and_ffn_replay(self):
        resident = self.plan("121:128:linux")
        self.assertEqual((resident["gb10_fast"], resident["resident_base_gib"]), ("fast4", 8.859))
        self.assertEqual(resident["estimated_alloc_gib"], 40.25)
        flags = ["121:128:linux", "--gb10_fast", "fast5_lean"]
        self.assertAlmostEqual(self.plan(*flags)["estimated_alloc_gib"], 27.16, places=2)
        for count, peak in ((None, 19.37), (0, 22.73), (42, 14.89)):
            extra = [] if count is None else ["--recompute_ffn_blocks", str(count)]
            p = self.plan(*flags, "--base_quant", "fp8", *extra)
            self.assertEqual(p["resident_base_gib"], 4.43)
            self.assertEqual(p["recompute_ffn_blocks"], 18 if count is None else count)
            self.assertEqual(p["activation_policy"].endswith("_ffn"), count != 0)
            self.assertAlmostEqual(p["estimated_alloc_gib"], peak, places=2)
        paged = self.plan("121:128:linux", "--hw", "low8")
        self.assertAlmostEqual(paged["estimated_dxgi_or_rss_gib"] - paged["estimated_alloc_gib"], 8.86, places=2)

    def test_over_budget_and_invalid_inputs(self):
        p = self.plan("120:16:windows", "--activation_budget", "0.40")
        self.assertEqual(p["device_usable_budget_gib"], 14.2)
        self.assertGreater(p["estimated_dxgi_or_rss_gib"], p["device_usable_budget_gib"])
        self.assertFalse(p["fits_device_budget"])
        self.assertIn("--hw low8 --selective_olse", p["warnings"][0])
        ampere = self.plan("80:8:linux", "--hw", "resident")
        self.assertFalse(ampere["fits_device_budget"])
        self.assertNotIn("fp8", ampere["warnings"][0])
        with self.assertRaisesRegex(ValueError, "blocks_to_swap"):
            self.plan("89:8:windows", "--blocks_to_swap", "42")
        with self.assertRaisesRegex(ValueError, "recompute_ffn_blocks"):
            self.plan("121:128:linux", "--gb10_fast", "fast5_lean", "--recompute_ffn_blocks", "43")
        for flags in (["89:nan:windows"], ["89:8:other"], ["--device", "cpu"]):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.plan(*flags)
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            engine.main(["--device", "cpu"])
        self.assertIn("--dit, --cache and --out required", err.getvalue())

    def test_training_warns_before_loading_weights(self):
        hw = gpu(89, 8)
        caps = detect_device_caps(hw, is_windows=True, triton=False)
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(engine, "detect_device_caps", return_value=caps),
              patch.object(engine, "samples_from_cache", return_value=[SimpleNamespace(n_img=16, n_text=2)]),
              patch.object(engine, "resolve_attention", return_value=("sdpa", False)),
              patch.object(engine, "load_transformer", side_effect=FileNotFoundError),
              self.assertWarnsRegex(UserWarning, "exceeds.*--hw low8"), self.assertRaises(FileNotFoundError)):
            engine.train(training_args(hw, "--hw", "resident", "--out", tmp))


class QuantizedPaging(unittest.TestCase):
    @patch("moss_core.gb10.is_available", return_value=True)
    def test_profiles_and_quantized_payload(self, _):
        for profile, gib, swap in (("low8", 8, 40), ("low12", 12, 38)):
            for quant, sm, scale in (("fp8", 89, "e4m3_per_tensor_amax"), ("mxfp8", 120, "blockwise_1x32_e8m0")):
                with self.subTest(profile=profile, quant=quant):
                    hw = gpu(sm, gib)
                    caps = detect_device_caps(hw, is_windows=True)
                    args = training_args(hw, "--hw", profile, "--base_quant", quant, "--adapter", "lora")
                    self.assertEqual(training_args(hw, "--base_quant", quant).blocks_to_swap, swap)
                    self.assertEqual((args.blocks_to_swap, args.base_quant, args.gb10_fast), (swap, quant, "off"))
                    self.assertTrue(args.selective_olse and args.compile and not args.gpu_cache)
                    plan = estimate_vram_plan(caps, args)
                    self.assertEqual((plan["block_mib"], plan["resident_blocks"]), (108, 42 - swap))
                    self.assertTrue(plan["fits_device_budget"])
                    model = self.paged_model(args, caps)
                    record = engine.backend_provenance(args, caps, model, "cudnn", False)
                    self.assertEqual(record, dict(
                        requested_base_quant=quant, resolved_base_quant=quant, kernel_family="scaled_mm",
                        weight_layout="nt", scale_recipe=scale, fallback_occurred=False,
                        activation_policy="selective_olse", blocks_to_swap=swap, device_arch=f"sm_{sm}",
                        requested_attn_backend="auto", resolved_attn_backend="cudnn", sigma_sampling="uniform"))

    def paged_model(self, args, caps):
        cfg = MOSSConfig(dim=128, ffn_dim=128, num_heads=2, text_dim=16, latent_channels=4, freq_dim=8)
        model = MOSSImageTransformer(cfg, "sdpa").bfloat16()
        inject_lora(model, 2, 2)
        bf16_bytes = sum(p.weight.nbytes for p in model.layers[0].proj.values())

        def pack_unit_scales(x):
            scales = torch.full((x.numel() // 32,), 127, dtype=torch.uint8)
            return x.to(torch.float8_e4m3fn), scales.view(torch.float8_e8m0fnu)

        with (patch.object(fp8_base, "_supports_nn", return_value=False),
              patch.object(fp8_base, "detect_device_caps", return_value=caps),
              patch.object(fp8_base, "quantize_mxfp8", side_effect=pack_unit_scales)):
            fp8_base.quantize_blocks(model, torch.device("cpu"), base_quant=args.base_quant)
        with patch.object(fp8_base.FrozenFP8Linear, "weight", new_callable=PropertyMock,
                          side_effect=AssertionError("dense weight unpack")):
            pager = HostMasters(model, "cpu", args.blocks_to_swap)
            self.addCleanup(pager.close)
            self.assertEqual((len(pager.host), len(pager.slots)), (42, 42 - args.blocks_to_swap))
            for t in (*pager.host.values(), *pager.slots.values()):
                self.assertEqual((t.dtype, t.nbytes * 2), (torch.uint8, bf16_bytes))
            base = model.layers[pager.keep].proj["qkv"].base
            scale = base.scale
            pager._swap(0, pager.keep)
            self.assertIs(base.scale, scale)
            self.assertEqual(base.codes.data_ptr(), pager.slots[0].data_ptr())
            self.assertTrue(torch.equal(pager.slots[0], pager.host[pager.keep]))
            pager._swap(pager.keep, 0)
            self.assertEqual(base.codes.data_ptr(), pager.host[pager.keep].data_ptr())
            # Exercise the real dtype lookup and empty GEMMs without a CUDA kernel.
            x = torch.empty(1, 0, cfg.dim, dtype=torch.bfloat16)
            out = model.layers[0].forward(x, x[..., :cfg.head_dim], x.new_zeros((1, 6, cfg.dim)))
            self.assertEqual(out.shape, x.shape)
        return model

    def test_reject_unsupported_hardware(self):
        for sm in (80, 86, 89, 90):
            with self.subTest(sm=sm), self.assertRaisesRegex(ValueError, f"Blackwell.*sm_{sm}"):
                training_args(gpu(sm, 12), "--base_quant", "mxfp8")
        with patch("moss_core.gb10.is_available", return_value=False), self.assertRaisesRegex(ValueError, "Triton"):
            training_args(gpu(120, 12), "--base_quant", "mxfp8")
        with self.assertRaisesRegex(ValueError, "scaled_mm.*sm_80"):
            training_args(gpu(80, 8), "--base_quant", "fp8")

    def test_empty_scales(self):
        for shape in ((0, 128), (128, 0)):
            x = torch.empty(shape, dtype=torch.bfloat16)
            codes, scale = fp8_base._quantize(x)
            self.assertEqual((codes.shape, codes.dtype), (shape, torch.float8_e4m3fn))
            torch.testing.assert_close(scale, torch.tensor(1e-12) / 448, atol=0, rtol=0)
            codes, scales = fp8_base.quantize_mxfp8(x)
            self.assertEqual((codes.shape, codes.dtype), (shape, torch.float8_e4m3fn))
            self.assertEqual((scales.numel(), scales.dtype), (0, torch.float8_e8m0fnu))

    @patch("moss_core.gb10.is_available", return_value=True)
    def test_default_hashes(self, _):
        for hw, digest in (
            (gpu(89, 8), "714c8fd27bf39df0fd2fae1a76ffe154d5817c5c09974370d603ac87f371dd8d"),
            (gpu(86, 12), "17fd45779e58a9e53e6b97a367ffaa89979dcb000303a0ff3b4f556407ca7da0"),
            (gpu(120, 16), "540bb0c6dc25c985741d244c3cfe010aa8c64aa54ec5f016c72489527ad6e694"),
        ):
            for flags in ((), ("--base_quant", "off")):
                with self.subTest(hw=hw, flags=flags):
                    args = training_args(hw, *flags)
                    self.assertTrue(args.compile)
                    self.assertEqual(recipe.recipe_sha256(vars(args)), digest)
