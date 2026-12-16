import copy
import json
import os
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from moss_core.model import MOSSConfig, MOSSImageTransformer, load_transformer, rope3d, rotate, stream_fp32_


class ModelMath(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91)
        self.c = MOSSConfig(dim=32, ffn_dim=48, num_heads=2, num_layers=2,
                            text_dim=12, freq_dim=64, latent_channels=4)
        self.model = MOSSImageTransformer(self.c)

    def test_base_dimensions_and_backend(self):
        c = MOSSConfig()
        self.assertEqual((c.dim, c.ffn_dim, c.num_heads, c.head_dim, c.num_layers,
                          c.text_dim, c.freq_dim, c.latent_channels, c.rope_base),
                         (3072, 8192, 24, 128, 42, 4096, 256, 128, 10000.0))
        with torch.device("meta"):
            base = MOSSImageTransformer()
        self.assertEqual(base.layers[41].proj["qkv"].weight.shape, (9216, 3072))
        self.assertEqual(base.layers[0].proj["ffn_up_gate"].weight.shape, (16384, 3072))
        self.assertEqual(self.model.attn_backend, "sdpa")
        for key in ("FLASH_ATTN_FP16ACC", "FLASH_ATTN_FP16ACC_FWD"):
            self.assertEqual(os.environ[key], "0")

    def test_double_phase_then_float_mlp(self):
        t = torch.tensor([999.875, 742.125])
        half = self.c.freq_dim // 2
        freq = 10000 ** (-torch.arange(half, dtype=torch.float64) / half)
        phase = torch.outer(t.double(), freq)
        features = torch.cat([phase.cos(), phase.sin()], 1).float()
        rounded = torch.outer(t, freq.float())
        self.assertGreater((features[:, :half] - rounded.cos()).abs().max().item(), 1e-6)
        m = self.model
        time = m.time_embedding(features)
        mod, head = m.time_conditioning(t, 2)
        self.assertTrue(torch.equal(mod.flatten(1), m.shared_block_modulation(time)))
        self.assertTrue(torch.equal(head.flatten(1), m.video_head_modulation(time)))
        self.assertTrue(torch.equal(m.time_conditioning(t[0], 2)[0][0], mod[0]))

    def test_centered_grid_and_split_half_rotation(self):
        rope = rope3d(self.c, 2, 3, 2, "cpu")
        image = [[0, 2, h, w] for h in (-0.5, 0.5) for w in (-1, 0, 1)]
        pos = torch.tensor(image + [[0, 0, 0, 0], [0, 1, 0, 0]])
        theta = (pos[..., None] * torch.tensor([1.0, 0.01])).flatten(1)
        torch.testing.assert_close(rope[0], torch.cat([theta.sin(), theta.cos()], 1))
        x = torch.randn(1, 8, 2, 16)
        a, b = x.chunk(2, -1)
        z = torch.complex(a, b) * torch.exp(1j * theta[:, None])
        torch.testing.assert_close(rotate(x, rope), torch.cat([z.real, z.imag], -1))

    def test_block_matches_split_attention_and_gated_ffn(self):
        block = self.model.layers[0]
        x, mod = torch.randn(1, 8, 32), torch.randn(1, 6, 32)
        rope = rope3d(self.c, 2, 3, 2, "cpu")
        shift, scale, gate, shift2, scale2, gate2 = mod.chunk(6, 1)
        p = block.proj
        y = F.rms_norm(x, (32,), eps=1e-6) * (1 + scale) + shift
        q, k, v = [F.linear(y, w).view(1, 8, 2, 16) for w in p["qkv"].weight.chunk(3)]
        q, k = [rotate(F.rms_norm(t, (16,), eps=1e-6), rope).transpose(1, 2) for t in (q, k)]
        a = ((q @ k.transpose(-2, -1)) / 4).softmax(-1) @ v.transpose(1, 2)
        h = x + gate * p["o"](a.transpose(1, 2).flatten(2))
        up, g = p["ffn_up_gate"](F.rms_norm(h, (32,), eps=1e-6) * (1 + scale2) + shift2).chunk(2, -1)
        features = 100 * (up / 25).tanh() * (g / 4).tanh() * g.sigmoid()
        torch.testing.assert_close(block(x, rope, mod), h + gate2 * p["ffn_down"](features))

    def test_stream_dtypes_and_gradients(self):
        bf = self.model.bfloat16()
        fp = stream_fp32_(copy.deepcopy(bf))
        for name, p in fp.named_parameters():
            is_projection = name.startswith("layers.") and ".proj." in name
            self.assertEqual(p.dtype, torch.bfloat16 if is_projection else torch.float32)
        lat, text = torch.randn(2, 4, 3, 2), torch.randn(2, 5, 12)
        outputs, grads = [], []
        for model, dtype in ((bf, torch.bfloat16), (fp, torch.float32)):
            z = lat.clone().requires_grad_()
            y = model(z, torch.tensor([998., 201.5]), text)
            self.assertEqual(y.dtype, dtype)
            self.assertEqual(y.shape, z.shape)
            y.float().square().mean().backward()
            outputs.append(y.float().flatten())
            grads.append(z.grad.flatten())
            self.assertGreater(model.layers[0].proj["qkv"].weight.grad.norm().item(), 0)
        for pair in (outputs, grads):
            self.assertGreater(F.cosine_similarity(*pair, dim=0).item(), 0.999)
            self.assertFalse(torch.equal(*pair))

    def test_strict_single_and_indexed_split_across_shards(self):
        state = self.model.bfloat16().state_dict()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            single = root / "model.safetensors"
            save_file({"diffusion_model." + k: v for k, v in state.items()}, single)
            loaded = load_transformer(single, self.c, stream="bf16")
            torch.testing.assert_close(loaded.state_dict(), state)
            parts = {"rope.bands": torch.rand(2)}
            for key, tensor in state.items():
                if "proj.qkv." in key:
                    for letter, row in zip("qkv", tensor.chunk(3)):
                        parts[key.replace("qkv", letter)] = row.clone()
                else:
                    parts[key] = tensor
            directory = root / "transformer"
            directory.mkdir()
            mapping = {}
            for i in range(2):
                file = f"part-{i}.safetensors"
                shard = dict(list(parts.items())[i::2])
                save_file(shard, directory / file)
                mapping.update(dict.fromkeys(shard, file))
            index = directory / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": mapping}))
            fp = load_transformer(root, self.c)
            torch.testing.assert_close(fp.state_dict(), stream_fp32_(self.model).state_dict())
            for bad in ({**parts, "unknown": torch.ones(1)},
                        {k: v for k, v in parts.items() if k != "layers.1.proj.v.weight"},
                        {**parts, "layers.0.proj.qkv.weight": state["layers.0.proj.qkv.weight"]}):
                save_file(bad, single)
                with self.assertRaises(RuntimeError):
                    load_transformer(single, self.c)
