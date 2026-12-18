import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file, load_file

from moss_core import ckpt_cli as cli
from moss_core.checkpoint import file_sha256
from moss_core.engine import export_adapter, parse_args
from moss_core.model import MOSSConfig, MOSSImageTransformer
from moss_core.lora import inject_lora
from moss_foundry.lokr import LoKrFactorEMA, inject_lokr


def command(*args):
    with redirect_stdout(io.StringIO()) as out:
        cli.main([*map(str, args), "--json"])
    return json.loads(out.getvalue())


def projection(kind, name, rows, cols, factor=32):
    shapes = ((2, cols), (rows, 2)) if kind == "lora" else ((factor, factor), (rows // factor, cols // factor))
    return {name + suffix: torch.ones(shape) for suffix, shape in zip(cli.SUFFIXES[kind], shapes)}


class Checkpoints(unittest.TestCase):
    def test_metadata_and_math(self):
        torch.manual_seed(5)
        for kind in ("lora", "lokr"):
            with tempfile.TemporaryDirectory() as tmp:
                args = parse_args(
                    [
                        "--adapter",
                        kind,
                        "--out",
                        tmp,
                        "--cache",
                        ".",
                        "--dit",
                        ".",
                        "--rank",
                        "3",
                        "--alpha",
                        "1.5",
                        "--save_dtype",
                        "fp32",
                    ]
                )
                model = MOSSImageTransformer(
                    MOSSConfig(
                        dim=16, ffn_dim=24, num_heads=2, num_layers=1, text_dim=12, freq_dim=8, latent_channels=4
                    )
                )
                # Inspect the miniature transformer's actual dimensions, not the 5B model's.
                self.enterContext(patch.object(cli, "MOSSConfig", return_value=model.config))
                if kind == "lora":
                    inject_lora(model, 3, 1.5)
                else:
                    inject_lokr(model, factor=8)
                paths = [Path(tmp) / f"{i}.safetensors" for i in range(4)]
                dense = []
                for i, path in enumerate(paths[:2]):
                    for p in model.parameters():
                        if p.requires_grad:
                            torch.nn.init.normal_(p)
                    export_adapter(model, path, args, i, trajectory_sha256="a" * 64)
                    state = load_file(path)
                    deltas = []
                    blocks = []
                    for k in sorted(state):
                        if k.endswith(".lokr_w1"):
                            deltas.append(torch.kron(state[k], state[k[:-1] + "2"]))
                        if k.endswith(".lora_A.weight"):
                            deltas.append((state[k.replace("_A.", "_B.")] @ state[k]) * 0.5)
                        if ".layers." in k and k.endswith((".lokr_w1", ".lora_A.weight")):
                            blocks.append(deltas[-1])
                    dense.append(torch.cat([x.flatten() for x in deltas]).double())
                    info = command("inspect", path)
                    self.assertAlmostEqual(
                        info["EFF_dW"]["blocks"],
                        sum(x.double().norm().item() for x in blocks) / len(blocks),
                        delta=1e-5,
                    )
                a, b = dense
                metrics = command("diff", *paths[:2])["bands"]["all"]
                self.assertAlmostEqual(metrics["cosine"], float((a @ b) / (a.norm() * b.norm())), delta=1e-5)
                self.assertAlmostEqual(metrics["rel_l2"], float((a - b).norm() / a.norm()), delta=1e-5)
                command("swa", *paths[:2], "-o", paths[2], "--weights", "1,3", "--dtype", "fp32")
                metadata = command("inspect", paths[2])["metadata"]
                self.assertEqual((metadata["moss_skipped"], metadata["moss_valid_updates"]), ("0", "1"))
                self.assertEqual(json.loads(metadata["moss_swa_parents"]),
                                 [dict(step=str(i), sha256=file_sha256(p)) for i, p in enumerate(paths[:2])])
                if kind == "lokr":
                    ema = LoKrFactorEMA()
                    ema.update(model)
                    export_adapter(model, paths[3], args, 1, ema)
                else:
                    key = next(k for k in state if k.endswith(".lora_A.weight"))
                    torch.testing.assert_close(
                        load_file(paths[2])[key], 0.25 * load_file(paths[0])[key] + 0.75 * state[key]
                    )
                for path in paths:
                    if path.exists():
                        report = command("inspect", path)
                        self.assertTrue(report["finite"])
                        self.assertEqual(report["adapter"], kind)
                        for k in (
                            "engine_version",
                            "adapter",
                            "backbone",
                            "step",
                            "recipe_sha256",
                            "eff_dw_blocks",
                            "rank" if kind == "lora" else "factor",
                        ):
                            self.assertIsInstance(report["metadata"]["moss_" + k], str)
                state[key if kind == "lora" else next(iter(state))].fill_(float("nan"))
                save_file(state, paths[0])
                self.assertFalse(command("inspect", paths[0])["finite"])

    def test_incomplete_mixed_and_invalid_factors(self):
        pair = {"q.lora_A.weight": torch.ones(2, 4), "q.lora_B.weight": torch.ones(4, 2)}
        kron = {"q.lokr_w1": torch.ones(2, 2), "q.lokr_w2": torch.ones(3, 3)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter.safetensors"
            for state, meta in (
                (pair | {"v.lora_B.weight": torch.ones(4, 2)}, {}),
                (pair | {"v.lora_A.weight": torch.ones(2, 4)}, {}),
                (pair | {"q.lora_B.weight": torch.ones(4, 3)}, {}),
                (pair | {"q.lora_A.weight": torch.ones(2, 4, 1)}, {}),
                (pair | {"q.alpha": torch.ones(2)}, {}),
                (pair | {"v.lokr_w2": torch.ones(2, 2)}, {}),
                (pair | kron, {}),
                (pair, {"moss_adapter": "lokr"}),
                (pair, {"moss_rank": "3"}),
                (kron | {"v.lokr_w2": torch.ones(3, 3)}, {}),
                (kron | {"v.lokr_w1": torch.ones(3, 3)}, {}),
                (kron | {"q.lokr_w1": torch.ones(0, 2)}, {}),
                (kron | {"q.lokr_w2": torch.ones(3)}, {}),
                (kron, {"moss_factor": "3"}),
            ):
                with self.subTest(keys=list(state), meta=meta):
                    save_file(state, path, metadata=meta)
                    with self.assertRaises(ValueError):
                        command("inspect", path)

    def test_projection_outer_dimensions(self):
        widths = {"q": (3072, 3072), "k": (3072, 3072), "v": (3072, 3072), "o": (3072, 3072),
                  "qkv": (9216, 3072), "ffn_up_gate": (16384, 3072), "ffn_down": (3072, 8192)}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter.safetensors"
            for kind in cli.SUFFIXES:
                for proj, (rows, cols) in widths.items():
                    name = f"diffusion_model.layers.0.proj.{proj}"
                    with self.subTest(kind=kind, proj=proj):
                        save_file(projection(kind, name, rows, cols), path)
                        self.assertEqual(cli.inspect(path)["comfyui"]["projections"], 1)
                        for h, w in ((rows + 32, cols), (rows, cols - 32)):
                            save_file(projection(kind, name, h, w), path)
                            with self.assertRaisesRegex(ValueError, "projection dimensions"):
                                command("inspect", path)

    def test_head_and_embedding_outer_dimensions(self):
        with torch.device("meta"):
            model = MOSSImageTransformer(MOSSConfig(num_layers=0), attn_backend="sdpa")
        heads = {name: m for name, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
        heads.update(txt_in=model.text_embedder.proj, img_in=model.video_embedder)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "head.safetensors"
            for kind in cli.SUFFIXES:
                for key, layer in heads.items():
                    name = "diffusion_model." + key
                    rows, cols = layer.weight.shape
                    with self.subTest(kind=kind, name=name):
                        save_file(projection(kind, name, rows, cols), path)
                        self.assertEqual(cli.inspect(path)["comfyui"]["projections"], 1)
                        for h, w in ((rows - 8, cols), (rows, cols - 8)):
                            save_file(projection(kind, name, h, w, factor=8), path)
                            with self.assertRaisesRegex(ValueError, "projection dimensions"):
                                cli.inspect(path)

    def test_swa_requires_a_common_trajectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            left, right, out = (Path(tmp) / f"{stem}.safetensors" for stem in ("a", "b", "out"))
            for kind in cli.SUFFIXES:
                state = projection(kind, "q", 3072, 3072)
                identity = dict(moss_recipe_sha256="a" * 64, moss_trajectory_sha256="b" * 64)
                save_file(state, left, metadata=identity)
                for key in identity:
                    save_file(state, right, metadata=identity | {key: "c" * 64})
                    with self.assertRaisesRegex(ValueError, "trajectory"):
                        cli.swa([left, right], out)
                    self.assertFalse(out.exists())
                save_file(state, left)
                with self.assertRaisesRegex(ValueError, "identities"):
                    cli.swa([left, right], out)

    def test_swa_rejects_conflicting_counts_and_weights_with_matching_old_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            left, right, out = (Path(tmp) / f"{stem}.safetensors" for stem in ("a", "b", "out"))
            meta = dict(moss_recipe_sha256="a" * 64, moss_trajectory_sha256="b" * 64,
                        moss_step="2", moss_valid_updates="2", moss_skipped="0")
            for kind in cli.SUFFIXES:
                state = projection(kind, "diffusion_model.layers.0.proj.o", 3072, 3072)
                save_file(state, left, metadata=meta)
                for changes in (dict(moss_step="3", moss_skipped="1"), dict(moss_valid_updates="1"), {}):
                    with self.subTest(kind=kind, changes=changes):
                        save_file({k: 2 * v for k, v in state.items()}, right, metadata=meta | changes)
                        with self.assertRaisesRegex(ValueError, "trajectory"):
                            cli.swa([left, right], out)
                        self.assertFalse(out.exists())

    def test_swa_bounds_valid_updates_without_skipped(self):
        meta = dict(moss_recipe_sha256="a" * 64, moss_trajectory_sha256="b" * 64)
        for kind in cli.SUFFIXES:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                left, right, out = (Path(tmp) / f"{stem}.safetensors" for stem in ("a", "b", "out"))
                state = projection(kind, "diffusion_model.layers.0.proj.o", 3072, 3072)
                save_file(state, left, metadata=dict(meta, moss_step="3", moss_valid_updates="2"))
                for count in ("40", "-1"):
                    save_file(state, right, metadata=dict(meta, moss_step="4", moss_valid_updates=count))
                    with self.assertRaisesRegex(ValueError, "update counts"):
                        cli.swa([left, right], out)
                    self.assertFalse(out.exists())
                save_file(state, right, metadata=dict(meta, moss_step="4", moss_valid_updates="3"))
                cli.swa([left, right], out)
                self.assertTrue(out.is_file())

    def test_mixed_lokr_factor_layout(self):
        a, b, c, d = [torch.randn(*shape, dtype=torch.float64) for shape in [(2, 3), (6, 4), (3, 2), (4, 6)]]
        expected = (torch.kron(a, b) * torch.kron(c, d)).sum()
        self.assertAlmostEqual(cli.inner("lokr", (a, b, 1), (c, d, 1)), float(expected), places=10)
