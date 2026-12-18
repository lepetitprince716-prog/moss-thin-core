import contextlib
import io
import itertools
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from moss_core import ckpt_cli, engine
from moss_core.cache import LATENT, TE
from moss_core.engine import parse_args, train
from moss_core.model import MOSSConfig, MOSSImageTransformer


class Resume(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        torch.manual_seed(31)
        self.config = MOSSConfig(
            dim=16, ffn_dim=24, num_heads=2, num_layers=1, text_dim=4096, freq_dim=8, latent_channels=4
        )
        save_file(MOSSImageTransformer(self.config).bfloat16().state_dict(), root / "base.safetensors")
        rows = []
        cache = root / "data"
        cache.mkdir()
        for view in ("core", "anchor"):
            (root / view).mkdir()
        for i, stem in enumerate(("oak", "pine")):
            for j, folder in enumerate((cache, root / "core", root / "anchor")):
                save_file({"embeds": torch.randn(4 - j + i, 4096).bfloat16()}, folder / (stem + TE))
            path = cache / (stem + LATENT)
            save_file({"latent": torch.randn(4, 3, 3 + i)}, path)
            rows.append(dict(bucket="data", stem=path.stem))
        (root / "order.json").write_text(json.dumps(rows * 6))

    def fit(self, name, n, *extra):
        out = self.root / name
        args = parse_args(
            [
                "--dit",
                str(self.root / "base.safetensors"),
                "--device",
                "cpu",
                "--cache",
                str(self.root / "data"),
                "--steps",
                str(n),
                "--rank",
                "3",
                "--out",
                str(out),
                "--sample_manifest_out",
                str(out / "order.json"),
                *extra,
            ]
        )
        with contextlib.redirect_stdout(io.StringIO()):
            train(args, self.config)
        return torch.load(out / "state_latest.pt", weights_only=True)

    def test_deterministic_replay_and_interrupted_resume(self):
        # Exercise the same small trajectory on CPU CI and the pinned profile on CUDA.
        flags = ("--hw", "resident", "--no-compile")
        if torch.cuda.is_available():
            flags += ("--device", "cuda", "--compute_profile", "bf16_exact")
        previous = torch.get_deterministic_debug_mode()
        self.addCleanup(torch.set_deterministic_debug_mode, previous)
        torch.use_deterministic_algorithms(True)
        full = self.fit("full", 4, *flags)
        repeat = self.fit("repeat", 4, *flags)
        self.fit("split", 2, *flags)
        resumed = self.fit("split", 4, *flags, "--resume", "auto")
        for result in (repeat, resumed):
            self.assertEqual(result["skipped"], 0)
            for key in ("params", "optimizer", "sigma_rng", "noise_rng"):
                torch.testing.assert_close(result[key], full[key], rtol=0, atol=0)

    def test_checkpoint_hashes_and_schedule_fork(self):
        flags = ("--lr_schedule", "tail_cosine", "--tail_decay_start", "1", "--ema_start_step", "1")
        initial = self.fit("cosine", 1, *flags)
        run = self.root / "cosine"
        extended = self.fit("cosine", 3, *flags, "--resume", "auto")
        self.assertNotEqual(initial["recipe_sha256"], extended["recipe_sha256"])
        self.assertEqual(extended["checkpoints"][0], initial["checkpoints"][0])
        manifest = json.loads((run / "run_manifest.json").read_text())
        for row in manifest["checkpoints"]:
            for key in ("file", "ema"):
                with safe_open(run / row[key], framework="pt") as f:
                    meta = f.metadata()
                for field in ("recipe_sha256", "trajectory_sha256", "skipped", "valid_updates"):
                    self.assertEqual(meta["moss_" + field], str(row[field]))
        with self.assertRaisesRegex(ValueError, "Cosine decay"):
            self.fit("cosine", 4, *flags, "--resume", "auto")
        fork = ("--resume", str(run / "state_latest.pt"), "--fork_schedule")
        with self.assertRaisesRegex(ValueError, "different --out"):
            self.fit("cosine", 4, *flags, *fork)
        branch = self.fit("branch", 4, *flags, *fork)
        self.assertEqual(branch["forked_from"], dict(step=3, trajectory_sha256=extended["trajectory_sha256"]))
        self.assertNotEqual(branch["trajectory_sha256"], extended["trajectory_sha256"])
        self.assertEqual([row["step"] for row in branch["checkpoints"]], [4])
        self.assertEqual(json.loads((run / "run_manifest.json").read_text()), manifest)

    def test_resume_preserves_operational_identity(self):
        first = self.fit("same", 2, "--save_every", "1")
        resumed = self.fit("same", 3, "--resume", "auto")
        self.assertEqual(first["recipe_sha256"], resumed["recipe_sha256"])
        self.assertEqual(first["trajectory_sha256"], resumed["trajectory_sha256"])
        self.assertEqual(first["checkpoints"], resumed["checkpoints"][:2])
        manifest = json.loads((self.root / "same/run_manifest.json").read_text())
        self.assertEqual((manifest["skipped"], manifest["valid_updates"]), (0, 3))
        self.assertEqual(manifest["input_sha256"], first["input_sha256"])
        self.assertEqual(manifest["checkpoints"], resumed["checkpoints"])
        del resumed["input_sha256"]
        unverified = self.root / "unverified.pt"
        torch.save(resumed, unverified)
        with self.assertRaisesRegex(ValueError, "missing input identities"):
            self.fit("same", 4, "--resume", str(unverified))

    def test_cross_directory_resume_keeps_only_verified_files_and_rebuilds_order(self):
        for replay in (False, True):
            flags = ("--save_every", "1", "--ema_start_step", "1", "--grad_accum", "2")
            if replay:
                flags += ("--sample_manifest_in", str(self.root / "order.json"))
            src, dst = (self.root / f"{name}-{replay}" for name in ("source", "destination"))
            first = self.fit(src.name, 2, *flags)
            prefix = (src / "order.json").read_bytes()
            dst.mkdir()
            keep, missing = first["checkpoints"]
            shutil.copyfile(src / keep["file"], dst / keep["file"])
            (dst / keep["ema"]).write_bytes(b"unrelated")
            (dst / "order.json").write_text('[{"step":1,"stem":"wrong"}]')
            resumed = self.fit(dst.name, 3, *flags, "--resume", str(src / "state_latest.pt"))
            self.assertEqual([r["step"] for r in resumed["checkpoints"]], [1, 3])
            self.assertEqual(resumed["checkpoints"][0]["file"], keep["file"])
            self.assertNotIn("ema", resumed["checkpoints"][0])
            self.assertFalse((dst / missing["file"]).exists())
            manifest = json.loads((dst / "run_manifest.json").read_text())
            self.assertEqual(manifest["checkpoints"], resumed["checkpoints"])
            order = json.loads((dst / "order.json").read_text())
            self.assertEqual(order[:2], json.loads(prefix))
            self.assertEqual(order[-1]["step"], 3)
            self.assertEqual((src / "order.json").read_bytes(), prefix)
            full = self.fit("full", 3, *flags)
            torch.testing.assert_close(resumed["params"], full["params"], rtol=0, atol=0)

    def test_cross_directory_resume_requires_new_steps_and_isolated_output(self):
        parent = self.fit("parent", 1)
        resume = ("--resume", str(self.root / "parent/state_latest.pt"))
        self.assertEqual(self.fit("parent", 1, *resume)["checkpoints"], parent["checkpoints"])
        with self.subTest(destination="empty"):
            with self.assertRaisesRegex(ValueError, "new step"):
                self.fit("empty", 1, *resume)
            self.assertFalse(list((self.root / "empty").glob("*")))

        for name in ("progress.jsonl", "run_manifest.json", "summary.json", "state_latest.pt", "state.pt",
                     "state_history_0.pt", "unrelated.safetensors", parent["checkpoints"][0]["file"]):
            with self.subTest(name=name):
                out = self.root / ("other-" + name)
                out.mkdir()
                old = b'{"step":1,"stem":"unrelated"}\n'
                (out / name).write_bytes(old)
                with self.assertRaisesRegex(ValueError, "existing run"):
                    self.fit(out.name, 2, *resume)
                self.assertEqual(list(out.iterdir()), [out / name])
                self.assertEqual((out / name).read_bytes(), old)

    def test_fork_requires_new_updates_and_unused_run_directory(self):
        flags = ("--lr_schedule", "tail_cosine", "--tail_decay_start", "1", "--save_every", "1",
                 "--keep_state_history", "1")
        parent = self.fit("parent", 3, *flags)
        fork = ("--fork_schedule", "--resume", str(self.root / "parent/state_history_0.pt"))
        with self.assertRaisesRegex(ValueError, "new step"):
            self.fit("empty", 2, *flags, *fork)
        self.assertFalse((self.root / "empty/run_manifest.json").exists())
        other = self.root / "other"
        other.mkdir()
        old = b'{"step":1,"stem":"unrelated"}\n'
        (other / "progress.jsonl").write_bytes(old)
        with self.assertRaisesRegex(ValueError, "existing run"):
            self.fit("other", 4, *flags, *fork)
        self.assertEqual((other / "progress.jsonl").read_bytes(), old)
        self.assertFalse((other / "run_manifest.json").exists())
        standalone = self.root / "standalone/moss_lokr_u0004.safetensors"
        standalone.parent.mkdir()
        original = (self.root / "parent" / parent["checkpoints"][-1]["file"]).read_bytes()
        standalone.write_bytes(original)
        with self.assertRaisesRegex(ValueError, "existing run"):
            self.fit("standalone", 4, *flags, *fork)
        self.assertEqual(standalone.read_bytes(), original)
        self.assertEqual(list(standalone.parent.iterdir()), [standalone])

    def test_per_stem_resolution_for_both_sigma_lineages(self):
        for stem in ("oak", "pine"):
            save_file({"latent": torch.randn(4, 1, 1)}, self.root / "data" / (stem + "_16x16" + LATENT))
        for lineage, prob in itertools.product(("core", "foundry"), (0, 1)):
            name = f"{lineage}-{prob}"
            state = self.fit(name, 6, "--sigma_lineage", lineage, "--high_res_prob", str(prob))
            self.assertEqual(state["stem_hits"], {"oak": 3, "pine": 3})
            order = json.loads((self.root / name / "order.json").read_text())
            self.assertEqual(["_16x16" in row["stem"] for row in order], [prob == 0] * 6)

    def test_resume_checks_contents_and_order_before_training(self):
        order = self.root / "order.json"
        flags = ("--views_dir", str(self.root), "--view_schedule", "full70_core20_anchor10",
                 "--sample_manifest_in", str(order))
        self.fit("checked", 1, *flags)
        progress = self.root / "checked/progress.jsonl"
        original = progress.read_bytes()
        for identity, path in (("dataset", self.root / "data" / ("oak" + LATENT)),
                               ("dataset", self.root / "data" / ("oak" + TE)),
                               ("views", self.root / "core" / ("oak" + TE)),
                               ("views", self.root / "anchor" / ("pine" + TE)),
                               ("model", self.root / "base.safetensors"), ("replay", order)):
            with self.subTest(path=path):
                data = path.read_bytes()
                if path == order:
                    path.write_text(json.dumps(json.loads(data)[::-1]))
                else:
                    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                with self.assertRaisesRegex(ValueError, f"input differs: {identity}"):
                    self.fit("checked", 2, *flags, "--resume", "auto")
                self.assertEqual(progress.read_bytes(), original)
                path.write_bytes(data)
        samples = [dict(latent_file=s + LATENT, text_file=s + TE) for s in ("pine", "oak")]
        (self.root / "data/dataset_manifest.json").write_text(
            json.dumps(dict(schema="moss.dataset_manifest.v1", samples=samples))
        )
        with self.assertRaisesRegex(ValueError, "input differs: dataset"):
            self.fit("checked", 2, *flags, "--resume", "auto")

    def test_bijection(self):
        for adapter, accum, kind in itertools.product(("lora", "lokr"), (1, 2), ("seeded", "manifest")):
            flags = ["--adapter", adapter, "--grad_accum", str(accum)]
            if adapter == "lokr":
                flags += [
                    "--views_dir",
                    str(self.root),
                    "--view_schedule",
                    "full70_core20_anchor10",
                    "--ema_start_step",
                    "1",
                ]
            else:
                flags += ["--sigma_lineage", "core"]
            if kind == "manifest":
                flags += ["--sample_manifest_in", str(self.root / "order.json")]
            full = self.fit("full", 6, *flags)
            self.assertEqual(full["skipped"], 0)
            self.assertEqual(full["stream_kind"], kind)
            self.assertEqual(sum(full["stem_hits"].values()), 6 * accum)
            if adapter == "lokr":
                self.assertEqual(full["ema"]["updates"], 6)
            for k in range(1, 6):
                with self.subTest(adapter=adapter, accum=accum, kind=kind, k=k):
                    self.fit("split", k, *flags)
                    result = self.fit("split", 6, *flags, "--resume", "auto")
                    for key in ("params", "optimizer", "sigma_rng", "noise_rng", "stem_hits", "ema", "skipped"):
                        torch.testing.assert_close(result[key], full[key], rtol=0, atol=0)
                    folder = self.root / "split"
                    rows = [json.loads(s) for s in (folder / "progress.jsonl").read_text().splitlines()]
                    order = json.loads((folder / "order.json").read_text())
                    self.assertEqual(order, json.loads((self.root / "full" / "order.json").read_text()))
                    for data in (rows, order):
                        self.assertEqual([r["step"] for r in data], list(range(1, 7)))
                    manifest = json.loads((folder / "run_manifest.json").read_text())
                    self.assertEqual(manifest["status"], "complete")
                    for file in folder.glob("*0006.safetensors"):
                        with safe_open(file, framework="pt") as f:
                            self.assertEqual(f.metadata()["moss_recipe_sha256"], manifest["recipe_sha256"])

    def test_preflight(self):
        with self.assertRaisesRegex(ValueError, "too short"):
            self.fit("short", 7, "--grad_accum", "2", "--sample_manifest_in", str(self.root / "order.json"))
        self.assertFalse((self.root / "short" / "progress.jsonl").exists())
        self.fit("run", 1, "--resume", "auto")
        with self.assertRaisesRegex(ValueError, "lr"):
            self.fit("run", 2, "--resume", "auto", "--lr", "0.3")
        torch.save({"args": {}}, self.root / "state.pt")
        with self.assertRaisesRegex(ValueError, "moss-train"):
            self.fit("run", 2, "--resume", str(self.root / "state.pt"))

    def test_rolling_state_and_replay(self):
        flags = ["--grad_accum", "2", "--save_state_every", "1", "--keep_state_history", "2"]
        self.fit("roll", 4, *flags)
        folder = self.root / "roll"
        snapshots = sorted(folder.glob("state_history_*.pt"))
        self.assertEqual(len(snapshots), 2)
        self.assertEqual(sorted(torch.load(path, weights_only=True)["step"] for path in snapshots), [2, 3])
        with (folder / "progress.jsonl").open("a") as log:
            log.write('{"step":5}\n{"step":')
        result = self.fit("roll", 6, *flags, "--resume", "auto")
        self.assertEqual(len((folder / "progress.jsonl").read_text().splitlines()), 6)
        replay = self.fit("replay", 6, "--grad_accum", "2", "--sample_manifest_in", str(folder / "order.json"))
        self.assertEqual(replay["manifest_index"], 12)
        torch.testing.assert_close(result["params"], replay["params"], atol=0, rtol=0)

    def test_optimizers_and_poisoned_window(self):
        for name in ("muon", "loraplus"):
            state = self.fit(name, 1, "--adapter", "lora", "--optimizer", name)
            self.assertTrue(state["optimizer"]["state"])
        path = self.root / "data" / ("oak" + LATENT)
        save_file({"latent": torch.full((4, 3, 3), float("nan"))}, path)
        result = self.fit("bad", 1, "--grad_accum", "2", "--ema_start_step", "1")
        self.assertEqual(result["skipped"], 1)
        manifest = json.loads((self.root / "bad/run_manifest.json").read_text())
        for record in (manifest, result, *manifest["checkpoints"]):
            self.assertEqual((record["skipped"], record["valid_updates"]), (1, 0))
        with safe_open(self.root / "bad" / manifest["checkpoints"][0]["file"], framework="pt") as f:
            self.assertEqual((f.metadata()["moss_skipped"], f.metadata()["moss_valid_updates"]), ("1", "0"))
        self.assertEqual(result["ema"]["updates"], 0)
        self.assertFalse(result["optimizer"]["state"])

    def test_swa_trajectory_tracks_skips_and_independent_training(self):
        clean = self.fit("clean", 2, "--save_every", "1")
        first = self.fit("skip", 1)
        update = engine.update_step
        with patch.object(engine, "update_step", lambda opt, ps, loss, norm: update(opt, ps, float("inf"), norm)):
            skipped = self.fit("skip", 2, "--resume", "auto")
        self.assertEqual(skipped["skipped"], 1)
        self.assertNotEqual(first["trajectory_sha256"], skipped["trajectory_sha256"])
        resumed = self.fit("skip", 3, "--resume", "auto")
        self.assertEqual(skipped["trajectory_sha256"], resumed["trajectory_sha256"])

        def perturb(opt, params, loss, norm):
            result = update(opt, params, loss, norm)
            with torch.no_grad():
                params[0].add_(1)
            return result

        with patch.object(engine, "update_step", perturb):
            other = self.fit("other", 2)
        self.assertEqual(other["skipped"], 0)
        self.assertTrue(any(not torch.equal(p, other["params"][k]) for k, p in clean["params"].items()))
        self.enterContext(patch.object(ckpt_cli, "MOSSConfig", return_value=self.config))
        paths = [self.root / "clean" / r["file"] for r in clean["checkpoints"]]
        ckpt_cli.swa(paths, self.root / "swa.safetensors")
        for state in (skipped, other):
            self.assertEqual(state["recipe_sha256"], clean["recipe_sha256"])
            self.assertNotEqual(state["trajectory_sha256"], clean["trajectory_sha256"])
            path = Path(state["config"]["out"]) / state["checkpoints"][-1]["file"]
            with safe_open(path, framework="pt") as f:
                self.assertEqual(f.metadata()["moss_trajectory_sha256"], state["trajectory_sha256"])
            with self.assertRaisesRegex(ValueError, "trajectory"):
                ckpt_cli.swa([paths[-1], path], self.root / "invalid.safetensors")
