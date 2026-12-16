import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from moss_core.cache import EMPTY, LATENT, TE, pack_latents, samples_from_cache, target_size
from moss_core.lora import inject_lora
from moss_core.model import MOSSConfig, MOSSImageTransformer
from moss_core.train import (build_optimizer, flow_loss, gold_flow_loss, load_gold_grid,
                             parse_args, sample_sigma, train, update)


class TrainSmoke(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(25)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.c = MOSSConfig(dim=16, ffn_dim=24, num_heads=2, num_layers=3,
                            text_dim=12, freq_dim=8, latent_channels=4)
        self.model = MOSSImageTransformer(self.c)
        self.path = root / "base.safetensors"
        save_file(self.model.bfloat16().state_dict(), self.path)
        self.dirs = [root / "small", root / "large"]
        for i, folder in enumerate(self.dirs):
            folder.mkdir()
            save_file({"embeds": torch.randn(4 + i, 12).bfloat16()}, folder / ("a_b" + TE))
            save_file({"embeds": torch.randn(2, 12).bfloat16()}, folder / EMPTY)
            for h in (2, 3 + i):
                save_file({"latent": torch.randn(4, h, 3)}, folder / f"a_b_48x{h * 16}{LATENT}",
                          metadata={"width": "48", "height": str(16 * h)})

    def args(self, name, steps, *extra):
        return parse_args(["--model", str(self.path), "--out_dir", str(self.root / name),
                           "--cache", ",".join(map(str, self.dirs)), "--steps", str(steps),
                           "--device", "cpu", "--blocks_to_swap", "2", "--grad_checkpointing",
                           "--grad_accum", "2", "--rank", "3", "--alpha", "1.5",
                           "--lr", "0.003", "--weight_decay", "0.0", "--eps", "0.000002", *extra])

    def test_grid_no_upscale_and_packed_bn(self):
        self.assertEqual(target_size(1024, 1024, 768), (768, 768))
        self.assertEqual(target_size(1024, 1024, 1024), (1024, 1024))
        for w, h in [(33, 48), (1003, 1307), (2048, 1280), (16, 99999)]:
            u, v = target_size(w, h, 768)
            self.assertTrue(16 <= u <= w and 16 <= v <= h and u * v <= 768 ** 2)
            self.assertEqual((u % 16, v % 16), (0, 0))
        with self.assertRaises(ValueError):
            target_size(15, 64, 1024)
        z = torch.randn(1, 32, 6, 4)
        mean, var = torch.randn(128), torch.rand(128)
        expected = torch.nn.functional.pixel_unshuffle(z, 2)
        expected = (expected - mean[:, None, None]) / torch.sqrt(var[:, None, None] + 1e-5)
        torch.testing.assert_close(pack_latents(z, mean, var, 1e-5), expected)

    def test_multiscale_cache_keeps_both_directories_and_both_sizes(self):
        samples = samples_from_cache(self.args("cache", 1).cache)
        self.assertEqual(len(samples), 4)
        self.assertEqual([s.n_img + s.n_text for s in samples], [10, 13, 11, 17])
        self.assertEqual(samples[0].text, samples[1].text)
        self.assertNotEqual(samples[0].text, samples[2].text)
        self.assertEqual(samples[1].load()[0].shape, (4, 3, 3))
        self.assertEqual(samples[3].load(drop=True)[1].shape, (2, 12))

    def test_sigma_grid_and_flow_target(self):
        for mode, s in (("shift5", 5), ("shift3", 3)):
            gen = torch.Generator().manual_seed(42)
            raw = torch.Generator().manual_seed(42)
            for _ in range(100):
                u = torch.rand((), generator=raw).item()
                expected = math.ceil(1000 * (s * u / (1 + (s - 1) * u))) / 1000
                self.assertEqual(sample_sigma(gen, mode), expected)
        gen = torch.Generator().manual_seed(42)
        self.assertEqual([sample_sigma(gen, "tln") for _ in range(6)],
                         [0.89, 0.475, 0.827, 0.728, 0.935, 0.837])
        gen = torch.Generator().manual_seed(6)
        raw = torch.Generator().manual_seed(6)
        torch.rand((), generator=raw)
        self.assertEqual(sample_sigma(gen, "tln", 1), torch.randint(1, 1001, (), generator=raw).item() / 1000)
        x, text = torch.randn(1, 4, 2, 3), torch.randn(1, 4, 12)
        noise = torch.randn_like(x)
        pred = self.model(x * 0.25 + noise * 0.75, 750., text)
        expected = (pred.float() - (noise - x)).square().mean()
        self.assertTrue(torch.equal(flow_loss(self.model, x, text, 0.75, noise), expected))

    def test_three_steps_and_exact_resume(self):
        args = self.args("full", 3, "--save_every", "2")
        result = train(args, self.c)
        out = Path(args.out_dir)
        self.assertEqual(json.loads((out / "summary.json").read_text())["skipped"], 0)
        self.assertEqual(result["trainable_tensors"], 30)
        self.assertGreater(result["checkpoints"][-1]["EFF_dW"]["all"], 0)
        events = [json.loads(s) for s in (out / "progress.jsonl").read_text().splitlines()]
        self.assertEqual(len(events), 4)
        self.assertEqual(events[0]["seq_range"], [10, 17])
        self.assertEqual(events[1]["batch"][0]["tokens"], 17)
        self.assertEqual(len({s["latent"] for row in events[1:3] for s in row["batch"]}), 4)
        for row in events[1:]:
            self.assertTrue(math.isfinite(row["loss"]) and row["grad_norm"] > 0)
            self.assertFalse(any(s["dropout"] for s in row["batch"]))
        full = torch.load(out / "state.pt", weights_only=True)
        group, = full["optimizer"]["param_groups"]
        self.assertEqual((group["lr"], group["eps"], group["weight_decay"], group["fused"]),
                         (0.003, 2e-6, 0.0, False))
        self.assertEqual(len(load_file(out / "step-000002.safetensors")), 54)
        train(self.args("split", 1), self.c)
        state = self.root / "split" / "state.pt"
        train(self.args("split", 3, "--resume", str(state)), self.c)
        split = torch.load(state, weights_only=True)
        for key in ("params", "optimizer", "sigma", "noise"):
            torch.testing.assert_close(full[key], split[key], rtol=0, atol=0)

    def test_loraplus_tln_and_rejected_accumulation(self):
        bad = self.dirs[1] / ("a_b_48x64" + LATENT)
        save_file({"latent": torch.full((4, 4, 3), float("nan"))}, bad)
        args = self.args("reject", 2, "--optimizer", "loraplus", "--sigma_mode", "tln",
                         "--lr_a", "0.0005", "--lr_b", "0.001", "--caption_dropout_rate", "1")
        result = train(args, self.c)
        self.assertEqual(result["skipped"], 1)
        out = Path(args.out_dir)
        rows = [json.loads(s) for s in (out / "progress.jsonl").read_text().splitlines()]
        self.assertTrue(rows[1]["skipped"])
        self.assertIsNone(rows[1]["loss"])
        self.assertFalse(rows[2]["skipped"])
        self.assertTrue(all(s["dropout"] for row in rows[1:] for s in row["batch"]))
        opt = torch.load(out / "state.pt", weights_only=True)["optimizer"]
        self.assertEqual([(len(g["params"]), g["lr"], g["weight_decay"]) for g in opt["param_groups"]],
                         [(12, 0.0005, 0.0), (18, 0.001, 0.0)])
        self.assertTrue(all(s["step"].item() == 1 for s in opt["state"].values()))

    def test_nonfinite_norm_skips_without_touching_masters(self):
        inject_lora(self.model, 3, 1.5)
        params = {k: p for k, p in self.model.named_parameters() if p.requires_grad}
        opt = build_optimizer(self.args("guard", 1), params)
        p = next(iter(params.values()))
        before = p.detach().clone()
        (p * float("inf")).sum().backward()
        self.assertIsNone(update(opt, list(params.values()), 1.0, 1.0))
        self.assertTrue(torch.equal(p, before))
        self.assertIsNone(p.grad)
        self.assertFalse(opt.state)

    def test_gold_grid_fp32_adapter_gpu_cache_and_resume(self):
        grid_path = self.root / "gold_shift5.json"
        grid = {"t": [1000.0, 800.0, 500.0, 200.0, 24.414066], "low": 0, "high_exclusive": 4}
        grid_path.write_text(json.dumps(grid), encoding="utf-8")
        t_grid, low, high = load_gold_grid(grid_path)
        self.assertEqual((len(t_grid), low, high), (5, 0, 4))
        args = self.args("gold_full", 3, "--stream", "bf16", "--adapter_dtype", "fp32",
                         "--gold_grid", str(grid_path), "--gpu_cache", "--weight_decay", "0.01",
                         "--save_every", "2")
        res = train(args, self.c)
        self.assertEqual(res["skipped"], 0)
        self.assertEqual(res["checkpoints"][-1]["valid_steps"], 3)
        out = Path(args.out_dir)
        rows = [json.loads(s) for s in (out / "progress.jsonl").read_text().splitlines()]
        for row in rows[1:]:
            for item in row["batch"]:
                self.assertIn(item["t_idx"], range(0, 4))
                self.assertAlmostEqual(item["t"], grid["t"][item["t_idx"]], places=4)
        # Resume from step 1 with gpu_cache toggled off produces bit-identical state
        train(self.args("gold_split", 1, "--stream", "bf16", "--adapter_dtype", "fp32",
                        "--gold_grid", str(grid_path), "--gpu_cache", "--weight_decay", "0.01"), self.c)
        state = self.root / "gold_split" / "state.pt"
        train(self.args("gold_split", 3, "--stream", "bf16", "--adapter_dtype", "fp32",
                        "--gold_grid", str(grid_path), "--weight_decay", "0.01",
                        "--resume", str(state)), self.c)
        full = torch.load(out / "state.pt", weights_only=True)
        split = torch.load(state, weights_only=True)
        for key in ("params", "optimizer", "sigma", "noise"):
            torch.testing.assert_close(full[key], split[key], rtol=0, atol=0)

    def test_cli_validation_guards(self):
        with self.assertRaises(SystemExit):
            self.args("bad1", 1, "--compile", "--grad_checkpointing")
        with self.assertRaises(SystemExit):
            self.args("bad2", 1, "--sigma_mode", "tln", "--gold_grid", "x.json")
        with self.assertRaises(SystemExit):
            self.args("bad3", 1, "--device", "cuda", "--stream", "fp32", "--attn_backend", "cudnn")
