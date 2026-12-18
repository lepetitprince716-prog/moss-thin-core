import io
import json
import math
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch
from safetensors.torch import save_file

from moss_core import ckpt_cli as cli


def projection(block, name):
    return f"diffusion_model.layers.{block}.proj.{name}"


def lokr(prefix, value):
    return {prefix + ".lokr_w1": torch.ones(1, 1), prefix + ".lokr_w2": torch.tensor([[float(value)]])}


class Spectrum(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def save(self, state, name="model"):
        path = self.root / f"{name}.safetensors"
        save_file(state, path)
        return path

    def test_dense_parity(self):
        rng = torch.Generator().manual_seed(13)
        q, o = projection(0, "q"), projection(1, "o")
        w1, w2 = torch.randn(3, 2, generator=rng), torch.randn(7, 11, generator=rng)
        kron = torch.kron(w1.double(), w2.double()).norm().item()
        for rank in (4, 8, 16, 32, 64):
            down = torch.randn(rank, 83, generator=rng)
            up = torch.randn(79, rank, generator=rng)
            for alpha in (None, -3.5):
                with self.subTest(rank=rank, alpha=alpha):
                    state = {q + ".lokr_w1": w1, q + ".lokr_w2": w2,
                             o + ".lora_A.weight": down, o + ".lora_B.weight": up}
                    if alpha is not None:
                        state[q + ".alpha"] = torch.tensor(alpha)
                        state[o + ".alpha"] = torch.tensor(alpha)
                    scale = 1.0 if alpha is None else alpha / rank
                    lora = (scale * (up.double() @ down.double())).norm().item()
                    report = cli.spectrum([self.save(state)])
                    self.assertNotIn("comparison", report)
                    row = report["checkpoints"][0]
                    layers = {x["layer"]: x["frobenius"] for x in row["top_layers"]}
                    self.assertAlmostEqual(layers[q], kron, delta=1e-5)
                    self.assertAlmostEqual(layers[o], lora, delta=1e-5)
                    self.assertAlmostEqual(row["total_frobenius"], math.hypot(kron, lora), delta=1e-5)

    def test_sparse_depth_and_heads(self):
        state = lokr("diffusion_model.final_linear_video", 7)
        for value, (index, name) in enumerate(
            [(0, "q"), (13, "k"), (14, "v"), (14, "o"), (27, "ffn_up_gate"), (28, "ffn_down"), (41, "qkv")], 1
        ):
            state.update(lokr(projection(index, name), value))
        row = cli.checkpoint_spectrum(self.save(state))
        families = row["by_family"]
        self.assertEqual(families["qkv"]["layer_count"], 4)
        for name, energy in {"qkv": 63, "o": 16, "ffn_up": 25, "ffn_down": 36, "other": 49}.items():
            self.assertAlmostEqual(families[name]["energy_share"], energy / 189)
            self.assertAlmostEqual(families[name]["frobenius"], math.sqrt(energy))
        for name, energy in {"early": 5, "mid": 50, "late": 85}.items():
            self.assertAlmostEqual(row["by_stage"][name]["energy_share"], energy / 140)
        blocks = row["per_block"]
        self.assertEqual([x["block"] for x in blocks], [0, 13, 14, 27, 28, 41])
        self.assertEqual(blocks[2]["frobenius"], 5)
        for groups in (families.values(), row["by_stage"].values(), blocks):
            self.assertAlmostEqual(sum(x["energy_share"] for x in groups), 1)
        self.assertEqual([x["frobenius"] for x in row["top_layers"]], [7, 7, 6, 5, 4])

    def test_comparison_cli(self):
        first = self.save(lokr(projection(0, "q"), 5), "first")
        state = {}
        for i, name, value in [(2, "q", 6), (5, "ffn_up", 8)]:
            prefix = projection(i, name)
            state[prefix + ".lora_down.weight"] = torch.ones(1, 1)
            state[prefix + ".lora_up.weight"] = torch.tensor([[float(value)]])
        second = self.save(state, "second")
        result = subprocess.run(
            [sys.executable, "-B", "-m", "moss_core.ckpt_cli", "spectrum", first, second, "--json"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["schema"], "moss.ckpt_spectrum.v1")
        self.assertEqual([x["path"] for x in report["checkpoints"]], [str(first), str(second)])
        stages = report["checkpoints"][1]["by_stage"]
        self.assertEqual(stages["mid"]["energy_share"], 0.36)
        self.assertEqual(stages["late"]["energy_share"], 0.64)
        comparison, = report["comparison"]
        self.assertEqual(comparison["frobenius_ratio_vs_first"], 2)
        delta = comparison["family_share_delta_vs_first"]
        self.assertAlmostEqual(delta["qkv"], -0.64)
        self.assertAlmostEqual(delta["ffn_up"], 0.64)
        with redirect_stdout(io.StringIO()) as out:
            cli.main(["spectrum", str(first), str(second)])
        self.assertIn("vs first: 2x", out.getvalue())
        self.assertIn(projection(5, "ffn_up"), out.getvalue())

    def test_zero_baseline(self):
        zero = self.save(lokr(projection(0, "q"), 0))
        report = cli.spectrum([zero, self.save(lokr(projection(0, "q"), 1), "nonzero")])
        json.dumps(report, allow_nan=False)
        self.assertIsNone(report["comparison"][0]["frobenius_ratio_vs_first"])
        self.assertEqual(report["checkpoints"][0]["by_family"]["qkv"]["energy_share"], 0)
