import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image, ImageOps, PngImagePlugin
from safetensors import safe_open
from safetensors.torch import save_file

from moss_core import cache, data_cli
from moss_foundry.views import view_files


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"] + "<think>"

    def __call__(self, prompt, *, return_tensors, truncation, max_length):
        # Include a real EOS inside the prefix, even when EOS doubles as padding.
        ids = [1, 2, *prompt.removesuffix("<think>").encode(), 3]
        return SimpleNamespace(input_ids=torch.tensor([ids[:max_length]]))


class CausalEncoder:
    def __init__(self):
        self.calls = []

    def __call__(self, *, input_ids, use_cache, attention_mask=None):
        self.calls.append((input_ids, attention_mask, use_cache))
        positions = torch.arange(input_ids.size(1))
        visible = positions[None, None, :] <= positions[None, :, None]
        if attention_mask is not None:
            visible = visible & attention_mask[:, None, :].bool()
        values = torch.stack((input_ids, positions.expand_as(input_ids)), dim=-1).float()
        weights = visible.float() / visible.sum(-1, keepdim=True)
        return SimpleNamespace(last_hidden_state=values + weights @ values)


class Rotary(torch.nn.Module):
    def forward(self, x, position_ids):
        angles = position_ids.float().sum(0).unsqueeze(-1)
        return angles.cos().to(x), angles.sin().to(x)


class Decoder(torch.nn.Module):
    def __init__(self, layer_type):
        super().__init__()
        self.layer_type = layer_type
        self.weight = torch.nn.Parameter(torch.randn(8, 8))
        self.moves = []
        self.shapes = []

    def to(self, device):
        self.moves.append(device)
        # Simulate distinct device storage even in CPU-only CI.
        self.weight.data = self.weight.data.to(device, copy=True)
        return self

    def forward(self, x, *, position_embeddings, position_ids, attention_mask, cache_position, use_cache):
        self.shapes.append(x.shape)
        cos, sin = position_embeddings
        x = x * cos + x.flip(-1) * sin + position_ids[0, :, :, None] + cache_position[:, None]
        if attention_mask is not None:
            x = attention_mask[:, 0].to(x) @ x
        return x @ self.weight


class HybridEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(256, 8)
        self.rotary_emb = Rotary()
        types = ("linear_attention", "full_attention", "linear_attention")
        self.layers = torch.nn.ModuleList(Decoder(t) for t in types)
        self.norm = torch.nn.LayerNorm(8)

    def forward(self, input_ids, use_cache):
        x = self.embed_tokens(input_ids)
        positions = torch.arange(x.size(1))
        ids = positions.view(1, 1, -1).expand(3, 1, -1)
        rotary = self.rotary_emb(x, ids)
        mask = (positions[:, None] >= positions)[None, None]
        for layer in self.layers:
            x = layer(
                x, position_embeddings=rotary, position_ids=ids, cache_position=positions, use_cache=use_cache,
                attention_mask=None if layer.layer_type == "linear_attention" else mask,
            )
        return SimpleNamespace(last_hidden_state=self.norm(x))


class TextPaging(unittest.TestCase):
    def test_layer_major_paging(self):
        tok = Tokenizer()
        encoder = HybridEncoder().eval().requires_grad_(False)
        captions = ["long caption", "", "sky", "é"]
        images = [Path(f"{i}.png") for i in range(len(captions))]
        expected = [cache.encode_text(tok, encoder, c, 12, "cpu") for c in captions]
        pointers = [layer.weight.data_ptr() for layer in encoder.layers]
        for batch_size in (1, 16):
            args = SimpleNamespace(
                model_dir=Path("."), cache=Path("."), views_src=None, cache_empty=False, max_text_tokens=12,
                te_offload="paged", te_batch_size=batch_size, force=True,
            )
            for layer in encoder.layers:
                layer.moves.clear()
                layer.shapes.clear()
            with (
                patch.object(cache, "component_revision", return_value="synthetic"),
                patch.object(cache, "load_text", return_value=(tok, encoder)),
                patch.object(Path, "read_text", side_effect=captions),
                patch.object(cache, "save_file") as save,
            ):
                cache.cache_text(args, images, "cpu")
            for layer, ptr in zip(encoder.layers, pointers, strict=True):
                self.assertEqual(layer.moves, ["cpu"])
                self.assertEqual(layer.shapes, [(1, len(x), 8) for x in expected])
                self.assertEqual(layer.weight.data_ptr(), ptr)
            for call, reference in zip(save.call_args_list, expected, strict=True):
                actual = call.args[0]["embeds"]
                self.assertTrue(actual.is_contiguous())
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(actual, reference))

    def test_paged_windows_persist_before_next_layer_pass(self):
        tok = Tokenizer()
        encoder = HybridEncoder().eval().requires_grad_(False)
        captions = ["red", "π", "blue", "gold", ""]
        images = [Path(f"{i}.png") for i in range(len(captions))]
        expected = [cache.encode_text(tok, encoder, c, 10, "cpu") for c in captions]
        args = SimpleNamespace(model_dir=Path("."), cache=Path("."), views_src=None, cache_empty=False,
                               max_text_tokens=10, te_offload="paged", te_batch_size=1, force=True)
        encode = cache._encode_layer_major
        completed = []

        def run_window(encoder, sequences, device):
            self.assertEqual(save.call_count, sum(completed))
            self.assertLessEqual(sum(map(len, sequences)), 12)
            completed.append(len(sequences))
            return encode(encoder, sequences, device)

        with (patch.object(cache, "PAGED_WINDOW_TOKENS", 12),
              patch.object(cache, "component_revision", return_value="synthetic"),
              patch.object(cache, "load_text", return_value=(tok, encoder)),
              patch.object(Path, "read_text", side_effect=captions),
              patch.object(cache, "_encode_layer_major", side_effect=run_window),
              patch.object(cache, "save_file") as save):
            cache.cache_text(args, images, "cpu")
        self.assertEqual(completed, [2, 1, 2])
        for call, reference in zip(save.call_args_list, expected, strict=True):
            self.assertTrue(torch.equal(call.args[0]["embeds"], reference))


class Cache(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = src = Path(tmp.name)
        self.out = src / "cache"
        for component in ("tokenizer", "text_encoder", "vae"):
            (src / component).mkdir()
            (src / component / "config.json").write_text('{"version":1}')
        Image.new("RGB", (64, 64)).save(src / "tree.png")
        (src / "tree.txt").write_text("tree " * 50)
        for view, name, text in (("core", "tree", "tree " * 13), ("anchor", "_shared", "tree")):
            (src / view).mkdir()
            (src / view / (name + ".txt")).write_text(text)

    @patch("moss_core.cache.load_vae")
    @patch("moss_core.cache.load_text")
    def test_incremental(self, text, loader):
        encoder = CausalEncoder()
        text.return_value = (Tokenizer(), encoder)
        vae = loader.return_value
        vae.bn.running_mean = torch.zeros(4)
        vae.bn.running_var = torch.ones(4)
        vae.config.batch_norm_eps = 1e-5
        vae.encode.side_effect = lambda x: fake_latent(x.size(-1) // 8)

        def run(t, v, *extra):
            cache.main(
                [
                    "--model_dir",
                    str(self.src),
                    "--src",
                    str(self.src),
                    "--views_src",
                    str(self.src),
                    "--cache",
                    str(self.out),
                    *extra,
                ]
            )
            self.assertEqual((sum(len(ids) for ids, _, _ in encoder.calls), vae.encode.call_count), (t, v))
            self.assertEqual(len(encoder.calls), int(t > 0))
            encoder.calls.clear()
            vae.encode.reset_mock()

        run(3, 2, "--resolutions", "32,64")
        run(0, 0)
        self.assertEqual((text.call_count, loader.call_count), (1, 1))
        self.assertEqual(len(cache.samples_from_cache(self.out)), 1)
        self.assertTrue((self.out / "anchor" / ("_shared" + cache.TE)).exists())
        Image.new("RGB", (64, 64), "red").save(self.src / "tree.png")
        run(0, 1)
        (self.src / "tree.txt").write_text("forest")
        run(1, 1)
        run(3, 0, "--max_text_tokens", "128")
        flags = ["--max_text_tokens", "128", "--latent_dtype", "bf16"]
        run(0, 1, *flags)
        path = cache.samples_from_cache(self.out)[0].latent
        with safe_open(path, framework="pt") as f:
            meta = f.metadata()
            latent = f.get_tensor("latent").clone()
        self.assertEqual((meta["vae_dtype"], meta["latent_dtype"], latent.dtype), ("fp32", "bf16", torch.bfloat16))
        for key in ("image_sha256", "latent_dtype"):
            save_file({"latent": latent}, path, metadata={k: v for k, v in meta.items() if k != key})
            run(0, 1, *flags)
        run(3, 1, *flags, "--force")
        for component in ("tokenizer", "text_encoder", "vae"):
            (self.src / component / "config.json").write_text('{"version":2}')
            changed = (0, 1) if component == "vae" else (3, 0)
            run(*changed, *flags)
            run(0, 0, *flags)

    @patch("moss_core.cache.load_text")
    def test_force_retires_removed_anchor_source(self, load):
        load.return_value = (Tokenizer(), CausalEncoder())
        for root in (self.out, self.src / "separate"):
            flags = ["--src", str(self.src), "--model_dir", str(self.src), "--cache", str(self.out),
                     "--views_src", str(self.src), "--force"]
            if root != self.out:
                flags.extend(["--views_out", str(root)])
            with self.subTest(root=root), patch.object(cache, "cache_latents"):
                cache.main(flags)
                schedule = "full70_core20_anchor10"
                self.assertEqual(len(list(view_files(root, {"tree"}, schedule))), 2)
                source = self.src / "anchor"
                saved = source.rename(self.src / "saved")
                cache.main(flags)
                with self.assertRaisesRegex(FileNotFoundError, "anchor"):
                    list(view_files(root, {"tree"}, schedule))
                self.assertEqual(len(list(view_files(root, {"tree"}, "full80_core20"))), 1)
                saved.rename(source)
                cache.main(flags)
                self.assertEqual(len(list(view_files(root, {"tree"}, schedule))), 2)

    @patch("moss_core.cache.cache_latents")
    @patch("moss_core.cache.load_text")
    def test_force_without_views_src_retires_cached_anchor(self, load, _):
        load.return_value = (Tokenizer(), CausalEncoder())
        flags = ["--src", str(self.src), "--model_dir", str(self.src), "--cache", str(self.out)]
        schedule = "full70_core20_anchor10"
        for root in (self.out, self.src / "separate"):
            with self.subTest(root=root):
                extra = [] if root == self.out else ["--views_out", str(root)]
                cache.main([*flags, *extra, "--views_src", str(self.src)])
                cache.main([*flags, *extra])
                self.assertEqual(len(list(view_files(root, {"tree"}, schedule))), 2)
                cache.main([*flags, *extra, "--force"])
                self.assertNotIn("anchor", json.loads((root / cache.ACTIVE_VIEWS).read_text()))
                with self.assertRaises(FileNotFoundError):
                    list(view_files(root, {"tree"}, schedule))

    def test_right_padding_matches_causal_single(self):
        captions = ["long caption", "", "sky", "é"]
        tok = Tokenizer()
        for pad in (0, None):
            tok.pad_token_id = pad
            encoder = CausalEncoder()
            results = cache.encode_text_batch(tok, encoder, captions, 8, "cpu")
            ((ids, mask, use_cache),) = encoder.calls
            self.assertFalse(use_cache)
            self.assertEqual(ids.shape, (4, 8))
            for i, caption in enumerate(captions):
                expected = cache.encode_text(tok, encoder, caption, 8, "cpu")
                torch.testing.assert_close(results[i], expected, rtol=0, atol=0)
                length = len(expected)
                self.assertEqual(mask[i].tolist(), [1] * length + [0] * (8 - length))
                self.assertEqual(ids[i, :length].tolist(), encoder.calls[-1][0][0].tolist())
                self.assertEqual(ids[i, length:].tolist(), [2 if pad is None else pad] * (8 - length))
                self.assertEqual(results[i].dtype, torch.bfloat16)
                self.assertTrue(results[i].is_contiguous())

    def test_shared_caption_fanout(self):
        args = SimpleNamespace(
            model_dir=self.src,
            cache=self.out,
            views_src=self.src,
            views_out=None,
            cache_empty=False,
            max_text_tokens=32,
            te_batch_size=0,
            te_offload="auto",
            force=False,
        )
        images = [self.src / "tree.png", self.src / "lake.png"]
        paths = [self.out / (p.stem + cache.TE) for p in images]
        for image in images:
            image.with_suffix(".txt").write_text("tree")
            (self.src / "core" / (image.stem + ".txt")).write_text("tree")
            paths.append(self.out / "core" / (image.stem + cache.TE))
        paths.extend(self.out / "anchor" / (stem + cache.TE) for stem in ("_shared", "tree"))
        paths[-1].parent.mkdir(parents=True)
        save_file({"embeds": torch.zeros(1)}, paths[-1])
        encoder = CausalEncoder()
        with patch.object(cache, "load_text", return_value=(Tokenizer(), encoder)) as load:
            cache.cache_text(args, images, "cpu")
            cache.cache_text(args, images, "cpu")
            load.assert_called_once()
        self.assertEqual([len(ids) for ids, _, _ in encoder.calls], [1])
        expected = cache.encode_text(Tokenizer(), CausalEncoder(), "tree", 32, "cpu")
        for path in paths:
            with safe_open(path, framework="pt") as f:
                self.assertEqual(
                    f.metadata(),
                    dict(
                        caption="tree",
                        caption_sha256=hashlib.sha256(b"tree").hexdigest(),
                        tokenizer_sha256=cache.component_revision(self.src / "tokenizer"),
                        encoder_sha256=cache.component_revision(self.src / "text_encoder"),
                        max_text_tokens="32",
                        n_text="7",
                        prompt_tail="off",
                        encoder="Qwen3.5-9B last_hidden_state, chat template add_generation_prompt+enable_thinking",
                    ),
                )
                torch.testing.assert_close(f.get_tensor("embeds"), expected, rtol=0, atol=0)

    def test_text_batch_sizes_and_length_order(self):
        lengths = [5, 3, 15, 2, 7, 9, 4, 6, 1, 12, 13, 16, 11, 17, 14, 8, 10]
        images = [self.src / f"{n}.png" for n in lengths]
        for n, image in zip(lengths, images):
            image.with_suffix(".txt").write_text("é" * (n // 2) if n % 2 == 0 else "x" * n)
        for mode, size, counts in (
            ("auto", 0, [16, 1]),
            ("paged", 0, [8, 8, 1]),
            ("resident", 6, [6, 6, 5]),
            ("resident", 1, [1] * 17),
        ):
            args = SimpleNamespace(
                model_dir=self.src,
                cache=self.out,
                views_src=None,
                cache_empty=False,
                max_text_tokens=64,
                te_batch_size=size,
                te_offload=mode,
                force=True,
            )
            encoder = CausalEncoder()
            with (
                patch.object(cache, "hardware", return_value={"device": "cpu"}),
                patch.object(cache, "load_text", return_value=(Tokenizer(), encoder)),
            ):
                cache.cache_text(args, images, "cpu")
            self.assertEqual([len(ids) for ids, _, _ in encoder.calls], counts)
            if size != 1:
                actual = [n for _, mask, _ in encoder.calls for n in mask.sum(1).tolist()]
                self.assertEqual(actual, list(range(4, 21)))
            for n in lengths:
                with safe_open(self.out / (str(n) + cache.TE), framework="pt") as f:
                    self.assertEqual(len(f.get_tensor("embeds")), n + 3)

    def test_header_size_and_batched_latents(self):
        images = []
        self.out.mkdir()
        for orientation in range(9):
            image = self.src / f"pattern{orientation}.png"
            rgba = Image.new("RGBA", (80, 48), (30 * orientation, 50, 90, 180))
            rgba.paste((255, 0, 0, 0), (0, 8, 27, 32))
            exif = Image.Exif()
            if orientation:
                exif[274] = orientation
            rgba.save(image, exif=exif if orientation else b"")
            with Image.open(image) as src:
                self.assertEqual(cache._image_info(image)[2], ImageOps.exif_transpose(src).size)
            images.append(image)
            save_file(
                {"embeds": torch.zeros(orientation + 1, 2)},
                self.out / (image.stem + cache.TE),
                metadata=dict(
                    caption_sha256=hashlib.sha256(image.stem.encode()).hexdigest(), n_text=str(orientation + 1)
                ),
            )

        args = SimpleNamespace(
            model_dir=self.src, cache=self.out, latent_dtype="fp32", resolutions="48,96,96",
            force=False, workers=1, vae_batch_size=1
        )
        manifest = self.out / "dataset_manifest.json"
        with patch.object(cache, "load_vae") as load:
            vae = load.return_value
            vae.bn.running_mean = torch.arange(12).float()
            vae.bn.running_var = torch.ones(12)
            vae.config.batch_norm_eps = 1e-5

            def encode(x):
                self.assertEqual(x.dtype, torch.float32)
                self.assertEqual(x.shape[1], 3)
                return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: torch.nn.functional.avg_pool2d(x, 8)))

            vae.encode.side_effect = encode
            cache.cache_latents(args, images, "cpu")
            self.assertEqual([c.args[0].size(0) for c in vae.encode.call_args_list], [1] * 18)
            reference = manifest.read_bytes()
            data = json.loads(reference)
            self.assertEqual(data["schema"], "moss.dataset_manifest.v1")
            self.assertEqual(data["buckets"], {"48x32": 5, "80x48": 5, "32x48": 4, "48x80": 4})
            paths = [self.out / row["latent_file"] for row in data["samples"]]
            self.assertEqual(paths, sorted(self.out.glob("*" + cache.LATENT)))
            baseline = {}
            for path, row in zip(paths, data["samples"]):
                with safe_open(path, framework="pt") as f:
                    baseline[path] = f.get_tensor("latent").clone()
                    expected = {
                        key: str(row[key])
                        for key in ("width", "height", "image_sha256", "caption_sha256", "n_img", "n_text")
                    }
                    self.assertEqual(f.metadata(), dict(expected, latent_dtype="fp32", vae_dtype="fp32",
                                                        vae_sha256=cache.component_revision(self.src / "vae")))

            for workers, batch_size, counts in ((3, 0, [4, 1, 4, 1, 4, 4]), (1, 3, [3, 2, 3, 2, 3, 1, 3, 1])):
                vae.encode.reset_mock()
                args.workers, args.vae_batch_size, args.force = workers, batch_size, True
                cache.cache_latents(args, images, "cpu")
                self.assertEqual([c.args[0].size(0) for c in vae.encode.call_args_list], counts)
                self.assertEqual(manifest.read_bytes(), reference)
                for path in paths:
                    with safe_open(path, framework="pt") as f:
                        torch.testing.assert_close(f.get_tensor("latent"), baseline[path], rtol=0, atol=1e-6)

        args.force = False
        with (
            patch.object(Image.Image, "load", side_effect=AssertionError("loaded pixels")),
            patch.object(PngImagePlugin.PngImageFile, "load", side_effect=AssertionError("decoded PNG")),
            patch.object(Image.Image, "convert", side_effect=AssertionError("converted pixels")),
            patch.object(cache, "load_vae", side_effect=AssertionError("loaded VAE")),
        ):
            cache.cache_latents(args, images, "cpu")
        self.assertEqual(manifest.read_bytes(), reference)

        save_file({"latent": baseline[paths[0]]}, paths[0])
        with (
            patch.object(cache, "load_vae", return_value=vae),
            patch.object(cache, "_crop_pixels", wraps=cache._crop_pixels) as crop,
        ):
            cache.cache_latents(args, images, "cpu")
            crop.assert_called_once()
        self.assertEqual(manifest.read_bytes(), reference)

    def test_lint(self):
        output = io.StringIO()
        with redirect_stdout(output):
            data_cli.main(["lint", str(self.src), "--views_src", str(self.src), "--json"])
        self.assertEqual(json.loads(output.getvalue())["buckets"], {"64x64": 1})
        Image.new("RGB", (64, 64)).save(self.src / "tree.jpg")
        Image.new("RGB", (64, 64)).save(self.src / "new.png")
        (self.src / "tree.txt").write_text("")
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            data_cli.main(["lint", str(self.src)])
        errors = str(data_cli.lint(self.src)["errors"])
        for msg in ("missing caption", "empty caption", "duplicate stem"):
            self.assertIn(msg, errors)

    def test_offload(self):
        for major, gb, mode in ((8, 24, "resident"), (7, 48, "paged"), (9, 22, "paged")):
            with patch("moss_core.cache.hardware", return_value=dict(major=major, gib=gb)):
                self.assertEqual(cache.te_offload("auto"), mode)


def fake_latent(size):
    from unittest.mock import Mock

    result = Mock()
    result.latent_dist.mode.return_value = torch.ones(1, 1, size, size)
    return result
