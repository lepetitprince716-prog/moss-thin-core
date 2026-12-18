"""CPU unit tests for selective O+LSE checkpointing and self-contained GB10 packaging."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moss_core import gb10
from moss_core.gb10 import build as gb10_build
from moss_core.lora import inject_lora
from moss_core.model import MOSSConfig, MOSSImageTransformer
from moss_core.offload import checkpoint_blocks_olse
from moss_core.train import parse_args as parse_train_args


class SelectiveOlseAndGb10Tests(unittest.TestCase):
    def test_exported_check_is_self_contained(self):
        script = (ROOT / "check").read_text(encoding="utf-8")
        self.assertNotIn("./ci/", script)
        self.assertIn("MOSS_THIN_CORE_PYTHON", script)

    @unittest.skipUnless(os.getenv("MOSS_TEST_TRANSFORMER") and os.getenv("MOSS_TEST_CACHE"),
                         "requires GB10, MOSS_TEST_TRANSFORMER and MOSS_TEST_CACHE")
    def test_fast2_accepts_fp32_flow_input(self):
        from moss_core.train import main

        with tempfile.TemporaryDirectory() as out:
            exit_code = main([
                "--model", os.environ["MOSS_TEST_TRANSFORMER"],
                "--cache", os.environ["MOSS_TEST_CACHE"], "--out_dir", out,
                "--device", "cuda", "--steps", "1", "--blocks_to_swap", "0",
                "--rank", "32", "--alpha", "32", "--qkv_mode", "fused",
                "--stream", "bf16", "--adapter_dtype", "fp32",
                "--attn_backend", "sdpa", "--gb10_fast2",
            ])
            self.assertEqual(exit_code, 0)
            result = json.loads((Path(out) / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(result["step"], 1)
            self.assertEqual(result["skipped"], 0)

    def test_checkpoint_blocks_olse_matches_eager_gradients(self):
        cfg = MOSSConfig(dim=64, ffn_dim=128, num_heads=4, num_layers=2, text_dim=32, freq_dim=16, latent_channels=16)
        torch.manual_seed(7)
        ref = MOSSImageTransformer(cfg, attn_backend="sdpa")
        inject_lora(ref, rank=4, alpha=4.0, qkv_mode="fused", adapter_dtype="fp32")

        cand = MOSSImageTransformer(cfg, attn_backend="sdpa")
        inject_lora(cand, rank=4, alpha=4.0, qkv_mode="fused", adapter_dtype="fp32")
        cand.load_state_dict(ref.state_dict())
        checkpoint_blocks_olse(cand.layers)

        z = torch.randn(1, 16, 4, 4)
        text = torch.randn(1, 5, 32)
        t = 500.0

        y_ref = ref(z, t, text)
        y_cand = cand(z, t, text)
        self.assertLess((y_ref - y_cand).abs().max().item(), 1e-5)

        y_ref.pow(2).mean().backward()
        y_cand.pow(2).mean().backward()
        checked = 0
        for (n1, p1), (n2, p2) in zip(ref.named_parameters(), cand.named_parameters()):
            self.assertEqual(n1, n2)
            if p1.requires_grad:
                self.assertIsNotNone(p2.grad)
                self.assertLess((p1.grad - p2.grad).abs().max().item(), 1e-4, msg=f"grad mismatch in {n1}")
                checked += 1
        self.assertGreater(checked, 0)

    def test_train_cli_selective_olse_and_gb10_fast2_validation(self):
        base = ["--model", "m", "--cache", "c", "--out_dir", "o", "--steps", "10", "--device", "cpu"]
        ok = parse_train_args(base + ["--selective_olse", "--compile"])
        self.assertTrue(ok.selective_olse)
        self.assertTrue(ok.compile)

        with self.assertRaises(SystemExit):
            parse_train_args(base + ["--selective_olse", "--grad_checkpointing"])
        with self.assertRaises(SystemExit):
            parse_train_args(base + ["--selective_olse", "--compile", "--activation_budget", "0.25"])
        with self.assertRaises(SystemExit):
            parse_train_args(base + ["--gb10_fast2"])

        ok_gb10 = parse_train_args(
            ["--model", "m", "--cache", "c", "--out_dir", "o", "--steps", "10",
             "--device", "cuda", "--stream", "bf16", "--adapter_dtype", "fp32",
             "--blocks_to_swap", "0", "--gb10_fast2"]
        )
        self.assertTrue(ok_gb10.gb10_fast2)

        with self.assertRaises(SystemExit):
            parse_train_args(
                ["--model", "m", "--cache", "c", "--out_dir", "o", "--steps", "10",
                 "--device", "cuda", "--stream", "bf16", "--adapter_dtype", "fp32",
                 "--blocks_to_swap", "12", "--gb10_fast2"]
            )

    def test_gb10_sources_and_nvcc_contract(self):
        gb10_dir = ROOT / "moss_core" / "gb10"
        for rel in ("kernels.cu", "foundry.cu", "rev_norm.cu", "split_plan.json", "fast.py", "fast4.py", "build.py"):
            p = gb10_dir / rel
            self.assertTrue(p.is_file(), msg=f"Missing packaged asset: {rel}")
            self.assertGreater(p.stat().st_size, 0)

        plan = json.loads((gb10_dir / "split_plan.json").read_text(encoding="utf-8"))
        self.assertGreater(len(plan), 0)

        for tag, cu in gb10_build.TARGETS.items():
            cmd = gb10_build.compile_command(tag, Path(f"/tmp/{tag}.so"), arch="sm_121", nvcc="/usr/local/cuda/bin/nvcc")
            self.assertIn("-arch=sm_121", cmd)
            self.assertIn("--fmad=false", cmd)
            self.assertIn("--prec-div=true", cmd)
            self.assertIn("--prec-sqrt=true", cmd)
            self.assertIn("--ftz=false", cmd)
            self.assertTrue(cmd[-1].endswith(cu))

        # CPU-only check: importing gb10 never requires CUDA or Triton
        self.assertIsInstance(gb10.is_available(), bool)
        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError):
                gb10.make_r32_fast2_forward(None)
            with self.assertRaises(RuntimeError):
                gb10.make_lokr_fast3_forward(None)
            with self.assertRaises(RuntimeError):
                gb10.make_lokr_fast4_forward(None)

    def test_gb10_build_module_cli_emits_no_runpy_warning(self):
        import subprocess

        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT)
        proc = subprocess.run(
            [sys.executable, "-W", "error", "-m", "moss_core.gb10.build", "--help"],
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("build_cuda_libs", repr(gb10.build_cuda_libs))


if __name__ == "__main__":
    unittest.main()
