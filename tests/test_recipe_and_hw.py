import contextlib
from dataclasses import FrozenInstanceError
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from moss_core import checkpoint, engine
from moss_core.hw_caps import COMPUTE_PROFILES, detect_device_caps, resolve_attention
from moss_core.recipe import parse_args, recipe_sha256, validate_runtime_args


def resolve(*flags):
    return parse_args(["--dit", "model", "--cache", "data", "--out", "run", *flags])


class ComputeProfiles(unittest.TestCase):
    def plan(self, target, name, *flags):
        return parse_args(["--plan-vram", target, "--compute_profile", name, *flags])

    def test_immutable_presets_and_device_dispatch(self):
        self.assertEqual(set(COMPUTE_PROFILES), {"bf16_exact", "fp8_balanced", "blackwell_fast"})
        with self.assertRaises(TypeError):
            COMPUTE_PROFILES["extra"] = None
        with self.assertRaises(FrozenInstanceError):
            COMPUTE_PROFILES["blackwell_fast"].base_quant = "nvfp4"
        for target, swap in (("120:16:windows", 38), ("121:128:linux", 0)):
            for name, quant in (("bf16_exact", "off"), ("fp8_balanced", "fp8"),
                                ("blackwell_fast", "mxfp8")):
                with self.subTest(target=target, name=name):
                    args = self.plan(target, name)
                    self.assertEqual((args.base_quant, args.adapter_dtype, args.stream), (quant, "fp32", "bf16"))
                    self.assertEqual(args.blocks_to_swap, swap)
                    self.assertEqual(dict(args.projection_policy),
                                     dict.fromkeys(("qkv", "o", "ffn_up_gate", "ffn_down"), quant))
                    self.assertEqual(args.gb10_fast, "off" if swap or quant == "off" else "fast5_lean")
                    if name == "bf16_exact":
                        with patch("moss_core.hw_caps._can_use", return_value=False):
                            with self.assertRaisesRegex(ValueError, "flash"):
                                resolve_attention(args, args.plan_caps, None, 128)
            override = self.plan(target, "blackwell_fast", "--base_quant", "nvfp4")
            self.assertEqual((override.base_quant, override.nvfp4_weight_block_size), ("nvfp4", 16))
            self.assertTrue(override.nvfp4_sr_bwd)
            self.assertEqual(set(dict(override.projection_policy).values()), {"nvfp4"})
            self.assertEqual(override.gb10_fast, "off" if swap else "fast5_lean")
            self.assertEqual(self.plan(target, "blackwell_fast").base_quant, "mxfp8")
        self.assertEqual(self.plan("121:128:linux", "blackwell_fast", "--hw", "low8").gb10_fast, "off")
        self.assertEqual(self.plan("121:128:linux", "fp8_balanced", "--adapter", "lora").gb10_fast, "off")
        self.assertEqual(self.plan("89:16:windows", "fp8_balanced").base_quant, "fp8")

    def test_unsupported_devices_and_conflicts(self):
        for target, name in (("75:8:linux", "bf16_exact"), ("86:24:linux", "fp8_balanced"),
                             ("100:80:linux", "blackwell_fast"), ("122:32:linux", "blackwell_fast")):
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.plan(target, name)
        for flags in (("--base_quant", "fp8"), ("--gb10_fast", "fast4"), ("--attn_backend", "cudnn"),
                      ("--adapter_dtype", "input"), ("--fp8_skip_blocks", "0"), ("--no-nvfp4_sr_bwd",),
                      ("--recompute_ffn_blocks", "1"), ("--sdpa_backend", "flash")):
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, "compute_profile"):
                self.plan("121:128:linux", "blackwell_fast", *flags)
        with self.assertRaisesRegex(ValueError, "base_quant"):
            self.plan("120:16:windows", "bf16_exact", "--base_quant", "nvfp4")

    def test_toml_and_resume_identity(self):
        self.assertNotIn("compute_profile", vars(resolve("--device", "cpu")))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "recipe.toml"
            path.write_text('compute_profile = "blackwell_fast"\n')
            args = parse_args(["--plan-vram", "120:16:windows", "--config", str(path), "--resume", "s"])
        self.assertEqual(args.base_quant, "mxfp8")
        state = dict(schema=checkpoint.SCHEMA, step=1, config=vars(args).copy())
        with patch("torch.load", return_value=state):
            self.assertIs(checkpoint.load_state(args), state)
            for key, different in (("compute_profile_revision", 99), ("projection_policy", ())):
                with patch.dict(state["config"], {key: different}), self.assertRaisesRegex(ValueError, key):
                    checkpoint.load_state(args)

    def test_exact_sets_and_restores_strict_determinism(self):
        args = self.plan("121:128:linux", "bf16_exact")
        previous = torch.get_deterministic_debug_mode()

        def run(*_):
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())
            raise RuntimeError("interrupted")

        with patch.object(engine, "_train", run), self.assertRaisesRegex(RuntimeError, "interrupted"):
            engine.train(args)
        self.assertEqual(torch.get_deterministic_debug_mode(), previous)


class Recipe(unittest.TestCase):
    def test_linux_auto_compile_requires_triton(self):
        hw = dict(device="cuda", major=12, minor=0, gib=16)
        for available in (False, True):
            caps = detect_device_caps(hw, is_windows=False, triton=available)
            self.assertEqual(caps.supports_compile, available)
            with patch("moss_core.recipe.detect_device_caps", return_value=caps):
                args = resolve("--device", "cuda")
                self.assertEqual(args.compile, available)
                self.assertEqual(args.selective_olse, not available)
                self.assertTrue(resolve("--device", "cuda", "--compile").compile)

    def test_windows_auto_compile_requires_triton_and_inductor(self):
        hw = dict(device="cuda", major=12, minor=0, gib=16)
        for triton, compiler in ((False, True), (True, False), (True, True)):
            with (self.subTest(triton=triton, compiler=compiler),
                  patch("moss_core.gb10.is_available", return_value=triton),
                  patch("torch.utils._triton.has_triton", return_value=triton),
                  patch("torch._dynamo.is_inductor_supported", return_value=compiler)):
                caps = detect_device_caps(hw, is_windows=True)
                with patch("moss_core.recipe.detect_device_caps", return_value=caps):
                    args = resolve("--device", "cuda")
                self.assertEqual(args.compile, triton and compiler)
                self.assertEqual(args.selective_olse, not args.compile)

    @patch("moss_core.recipe.hardware", return_value=dict(device="cuda", major=12, minor=0, gib=16))
    @patch("moss_core.gb10.is_available", return_value=True)
    def test_olse_effective_budget_and_legacy_resume(self, *_):
        args = resolve("--device", "cuda", "--preset", "style_lokr_r4", "--selective_olse", "--resume", "snapshot")
        self.assertTrue(args.compile and args.selective_olse)
        self.assertEqual(args.activation_budget, 1.0)
        old = dict(vars(args), activation_budget=0.25)
        with patch("torch.load", return_value=dict(schema=checkpoint.SCHEMA, step=3, config=old)):
            self.assertEqual(checkpoint.load_state(args)["step"], 3)
            old["selective_olse"] = False
            with self.assertRaisesRegex(ValueError, "activation_budget"):
                checkpoint.load_state(args)
        self.assertEqual(resolve("--device", "cuda").activation_budget, 0.25)

    @patch("torch.cuda.is_available", return_value=False)
    def test_cpu(self, _):
        with patch("torch.cuda.current_device", side_effect=AssertionError):
            for preset in ("style_lokr_r4", "lora_r32_fast", "low_vram_8gb"):
                args = resolve("--preset", preset)
                self.assertEqual(args.blocks_to_swap, 0)
                self.assertFalse(args.compile or args.gpu_cache or args.selective_olse)
        self.assertEqual(recipe_sha256({"a": 2, "b": 3}), recipe_sha256({"b": 3, "a": 2}))

    @patch("moss_core.recipe.hardware", return_value=dict(device="cuda", major=12, minor=1, gib=121))
    @patch("moss_core.gb10.is_available", return_value=True)
    def test_lean_opt_in_and_recipe_hash(self, *_):
        device = ("--device", "cuda")
        legacy = resolve(*device)
        self.assertEqual(legacy.gb10_fast, "fast4")
        self.assertNotIn("base_quant", vars(legacy))
        self.assertEqual(recipe_sha256(vars(legacy)),
                         "45a459243731f5ab069ced1ff973a9a416143fa03e917f78bc8005af6ca44926")
        self.assertEqual(vars(legacy), vars(resolve(*device, "--gb10_fast", "fast4", "--base_quant", "off")))
        portable = resolve(*device, "--base_quant", "fp8")
        self.assertEqual(portable.gb10_fast, "off")
        self.assertEqual(recipe_sha256(vars(portable)),
                         "a94df737989e19245bd819c10ad58a2fa4263ae7b32a1f4cf164737d0537ad13")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "recipe.toml"
            path.write_text('adapter = "lokr"\nfactor = 8\n')
            flags = (*device, "--config", str(path), "--gb10_fast", "fast5_lean")
            bf16 = resolve(*flags)
            validate_runtime_args(bf16)
            self.assertEqual(vars(bf16), dict(vars(legacy), gb10_fast="fast5_lean"))
            fp8 = resolve(*flags, "--base_quant", "fp8")
            validate_runtime_args(fp8)
            self.assertEqual(vars(fp8), dict(vars(bf16), base_quant="fp8"))
            self.assertEqual(resolve(*flags, "--sdpa_backend", "cudnn").sdpa_backend, "cudnn")
            self.assertNotEqual(recipe_sha256(vars(fp8)), recipe_sha256(vars(bf16)))

    @patch("moss_core.recipe.hardware", return_value=dict(device="cuda", major=12, minor=1, gib=121))
    @patch("moss_core.gb10.is_available", return_value=True)
    def test_lean_constraints(self, available, hw):
        flags = ("--device", "cuda", "--gb10_fast")
        lean = resolve(*flags, "fast5_lean", "--base_quant", "fp8")
        for mode in ("fast2", "fast3", "fast4", "fast5"):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "base_quant"):
                resolve(*flags, mode, "--base_quant", "fp8")
        for extra in (("--adapter", "lora"), ("--factor", "4"), ("--blocks_to_swap", "1"),
                      ("--compile",), ("--grad_checkpointing",), ("--selective_olse",),
                      ("--stream", "fp32"), ("--adapter_dtype", "input"), ("--fused_lokr",)):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                resolve(*flags, "fast5_lean", "--base_quant", "fp8", *extra)
        for minor, triton in ((0, True), (1, False)):
            hw.return_value = dict(hw.return_value, minor=minor)
            available.return_value = triton
            with self.assertRaisesRegex(ValueError, "SM 12.1 and Triton"):
                validate_runtime_args(lean)
            with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                resolve(*flags, "fast5_lean")
            self.assertIn("SM 12.1 and Triton", err.getvalue())

    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.cuda.current_device", return_value=3)
    @patch("torch.cuda.get_device_properties")
    @patch("moss_core.gb10.is_available", return_value=True)
    def test_profiles(self, available, props, *_):
        for gb, swap in [(8, 40), (12, 39), (16, 38), (24, 16), (80, 0), (121, 0)]:
            props.return_value = SimpleNamespace(
                total_memory=gb * 2**30, major=12 if gb == 121 else 9, minor=int(gb == 121)
            )
            args = resolve()
            props.assert_called_with(3)
            self.assertEqual(args.blocks_to_swap, swap)
            self.assertEqual(args.selective_olse, gb < 13)
            self.assertEqual(args.gpu_cache, gb >= 13)
            self.assertEqual(args.compile, gb != 121)
            self.assertEqual(args.gb10_fast, "fast4" if gb == 121 else "off")
        self.assertEqual(resolve("--adapter", "lora").gb10_fast, "fast2")
        self.assertEqual(resolve("--preset", "low_vram_8gb").blocks_to_swap, 40)
        self.assertEqual(resolve("--hw", "low8", "--blocks_to_swap", "41").blocks_to_swap, 41)
        for opts in (["--unlock_heads"], ["--factor", "4"], ["--adapter", "lora", "--exclude_layer22"]):
            args = resolve(*opts)
            self.assertTrue(args.compile)
            self.assertEqual(args.gb10_fast, "off")
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "config.toml"
            file.write_text("blocks_to_swap = 4\nrank = 6\ngpu_cache = false\n")
            flags = ["--config", str(file), "--hw", "swap16"]
            self.assertEqual(resolve(*flags).rank, 6)
            self.assertEqual(resolve(*flags).blocks_to_swap, 38)
            self.assertTrue(resolve(*flags).gpu_cache)
            self.assertEqual(resolve(*flags, "--blocks_to_swap", "5").blocks_to_swap, 5)
            self.assertFalse(resolve(*flags, "--no-gpu_cache").gpu_cache)

        # Pre-Ampere (SM < 8) GPUs still swap safely based on VRAM without compile/cuDNN.
        props.return_value = SimpleNamespace(total_memory=11 * 2**30, major=7, minor=5)
        sm75 = resolve()
        self.assertEqual(sm75.blocks_to_swap, 39)
        self.assertTrue(sm75.selective_olse)
        self.assertFalse(sm75.compile)
        self.assertEqual(sm75.attn_backend, "sdpa")
        self.assertEqual(sm75.gb10_fast, "off")

    def test_presets_packaged_as_importable_subpackage(self):
        import importlib
        import moss_core.presets as presets_pkg

        pkg_dir = Path(presets_pkg.__file__).resolve().parent
        self.assertTrue((pkg_dir / "__init__.py").is_file())
        self.assertIs(importlib.import_module("moss_core.presets"), presets_pkg)
        found = sorted(p.name for p in pkg_dir.glob("*.toml"))
        self.assertEqual(found, ["lora_r32_fast.toml", "low_vram_8gb.toml", "style_lokr_r4.toml"])
