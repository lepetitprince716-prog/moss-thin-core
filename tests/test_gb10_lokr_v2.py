"""CPU equivalence of the factor-eight projections, including BF16 boundaries."""

import ast
import itertools
import os
import symtable
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from moss_core import fp8_base
from moss_core.gb10 import lokr_v2, producer_fp8
from moss_core.gb10.fast5 import situ_backward_ref


SHAPES = ((3072, 9216), (3072, 3072), (3072, 16384), (8192, 3072))


class _Ptr:
    """Flat addressing for running the actual tile/index expressions on CPU."""
    def __init__(self, tensor, pos=None):
        self.data, self.pos = tensor.view(-1), pos

    def __add__(self, offset):
        return _Ptr(self.data, offset if self.pos is None else self.pos + offset)

    def to(self, dtype):
        return _Ptr(self.data.view(dtype), self.pos)


def _load(ptr, mask=None, other=None):
    if ptr.pos is None:
        return ptr.data[0]
    data, pos = ptr.data, ptr.pos
    if data.dtype == torch.float8_e4m3fn:
        data = data.float()
    if mask is None:
        return data[pos]
    return torch.where(mask, data[torch.where(mask, pos, 0)], other)


def _store(ptr, value, mask=None):
    if ptr.pos is None:
        ptr.data[0] = value
        return
    data, pos = ptr.data, ptr.pos
    if mask is not None:
        mask = mask.expand_as(pos)
        pos, value = pos[mask], value[mask]
    if data.dtype == torch.float8_e4m3fn:
        value = value.to(data.dtype).view(torch.uint8)
        data = data.view(torch.uint8)
    data[pos] = value.to(data.dtype)


def _cpu_tiles():
    # Keep the kernel branches, strides, tile loops and reduction slots under
    # test. Only device primitives (including the independent SiTU reference)
    # are emulated; this does not test the GPU compiler or tensor cores.
    tl = SimpleNamespace(
        constexpr=int, bfloat16=torch.bfloat16, float32=torch.float32, arange=torch.arange,
        load=_load, store=_store, div_rn=torch.div, reshape=torch.reshape, permute=torch.permute,
        zeros=lambda shape, dtype: torch.zeros(shape, dtype=dtype), trans=torch.t, sum=torch.sum,
        join=lambda a, b: torch.stack((a, b), -1), minimum=min, cdiv=lambda n, d: (n + d - 1) // d,
        where=lambda cond, a, b: torch.where(cond, a, b) if torch.is_tensor(cond) else (a if cond else b),
        dot=lambda a, b, acc=0: a.float() @ b.float() + acc,
        int32=torch.int32, pointer_type=lambda t: t, max=torch.amax, clamp=torch.clamp,
        abs=lambda v: SimpleNamespace(to=lambda dtype, bitcast: v.abs().view(dtype)),
        atomic_max=lambda ptr, value, sem: ptr.data.copy_(torch.maximum(ptr.data, value)),
        atomic_add=lambda ptr, value, sem: ptr.data[ptr.pos].add_(value),
        program_id=lambda axis: tl.pid, num_programs=lambda axis: tl.grid)
    env = dict(tl=tl, _situ_grad=lambda *args: situ_backward_ref(*(v.bfloat16() for v in args)))
    names = {"_pairs", "_rows", "_block", "_axis", "_qkv_h", "_publish_peak",
             "_joint_kernel", "_epilogue",
             "_store_diagonal", "_remat_kernel", "_finish_quant"}
    for module in (lokr_v2, producer_fp8):
        tree = ast.parse(Path(module.__file__).read_text())
        tree.body = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name in names]
        for fn in tree.body:
            fn.decorator_list = []
        exec(compile(tree, module.__file__, "exec"), env)

    class Kernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                tl.grid = grid[0] if self.name in ("_remat_kernel", "_joint_kernel") else 3
                inputs = [_Ptr(t) if torch.is_tensor(t) else t for t in args]
                for tl.pid in range(tl.grid):
                    env[self.name](*inputs)
            return launch
    return Kernel, env


def _mm(a, b, step):
    out = a.new_zeros(a.size(0), b.size(1))
    for left, right in zip(a.split(step, 1), b.split(step, 0), strict=True):
        out.addmm_(left, right)
    return out


def _reference(x, dy, w1, w2, base, prev, cast):
    """Direct token-wise contractions. dW1 and dW2 stay FP32 until all rows contribute."""
    m, n = dy.size(0), w2.size(0)
    g = dy.view(m, 8, n)
    h = cast(x @ w2.T).view(m, 8, n)
    y = cast(base + cast(w1 @ h).flatten(1))
    dh = cast(w1.T @ g).flatten(0, 1)
    dw1 = torch.einsum("mpn,mqn->pq", g, h)
    dw2 = dh.T @ x
    dx = dh @ w2
    if prev is not None:
        dx += prev
    return y, dh, dw1, dw2, cast(dx)


def _forward_tiles(x, weights, base, cast):
    # Stack output columns, not input rows: all three contractions share each X tile.
    d = 128 if len(weights) == 3 else 32
    h = cast(_mm(x, torch.cat([b for _, b in weights]).T, d))
    outputs = []
    for (a, _), part, residual in zip(weights, h.chunk(len(weights), 1),
                                      base.chunk(len(weights), 1), strict=True):
        pairs = part.reshape(-1, 16, part.size(1))
        delta = cast(torch.block_diag(a, a) @ pairs).reshape_as(residual)
        outputs.append(cast(residual + delta))
    return outputs


def _reverse_tiles(x, dy, w1, w2, prev, cast, stream_dx):
    n, k = w2.shape
    if stream_dx:
        c, d = 32, 128
    else:
        c, d = (128, 32) if n == 2048 else (64, 64)
    h = cast(_mm(x, w2.T, d))
    pairs = dy.reshape(-1, 16, n)
    dh = cast(torch.block_diag(w1, w1).T @ pairs).reshape(-1, n)

    def tiles(z):
        return z.reshape(-1, 4, 16, n // c, c).transpose(2, 3)

    partial = tiles(pairs) @ tiles(h).transpose(-1, -2)
    if stream_dx:
        partial = partial.sum(2)
    total = partial.reshape(-1, 16, 16).sum(0)
    dw1 = total[:8, :8] + total[8:, 8:]
    dw2 = dh.T @ x
    if stream_dx:
        dx = torch.cat([_mm(dh, b, c) for b in w2.split(128, 1)], 1)
    else:
        dx = dh @ w2
    if prev is not None:
        dx += prev
    return dh, dw1, dw2, cast(dx)


class LoKrTiles(unittest.TestCase):
    def test_peak_excludes_padding(self):
        _, env = _cpu_tiles()
        # The final pair contains one valid token. Poison the masked lanes:
        # a reduction over the physical tile is not an amax of the operand.
        tile = torch.full((16, 64), .44140625, dtype=torch.bfloat16)
        tile[:8] = -.35546875
        peak = torch.zeros(())
        env["_publish_peak"](tile, torch.arange(16)[:, None] < 8, _Ptr(peak))
        self.compare(peak / 448, fp8_base._quantize(tile[:8])[1], True)

    def test_situ_producer_exact_peak_and_vjp(self):
        kernel, _ = _cpu_tiles()
        rng = torch.Generator().manual_seed(192)

        def sample(*shape):
            return torch.randint(-4, 5, shape, generator=rng).bfloat16() / 8

        x, w1, w2 = sample(1, 9, 3072), sample(8, 8), sample(2048, 384)
        pre, da = sample(1, 9, 16384).to(torch.float8_e4m3fn), sample(1, 9, 8192)
        scales = torch.linspace(.25, 1.5, 32)
        dy, dh = [torch.empty(pre.shape, dtype=torch.bfloat16) for _ in range(2)]
        part = torch.empty(64, 8, 8)
        edge = producer_fp8.FP8Input()
        kernel("_remat_kernel")[(32,)](x, dy, w1, w2, dh, part, pre, da, scales, edge.begin(dy),
                                        9, 384, 2048, 16384, 2048, 64, 128, 32)
        factors = scales.view(2, 16).repeat_interleave(8, 0)[:9].repeat_interleave(128, 1)
        decoded = (pre[0].float() * factors.repeat(1, 8)).bfloat16()
        expected = torch.cat(situ_backward_ref(*decoded.chunk(2, 1), da[0]), 1)
        self.compare(dy[0], expected, True)
        self.compare(dh, (w1.T @ expected.view(9, 8, -1)).reshape_as(dh), True)
        self.compare(edge.peak, dy.float().abs().amax(), True)
        with patch.object(producer_fp8, "_finish_quant", kernel("_finish_quant"), create=True):
            q, scale = edge.finish(dy)
        ref, exact = fp8_base._quantize(dy.view_as(q))
        self.compare(scale, exact, True)
        self.compare(q.view(torch.uint8), ref.view(torch.uint8), True)

    def test_qkv_remat_into_packed_columns(self):
        kernel, _ = _cpu_tiles()
        rng = torch.Generator().manual_seed(101)
        m, n = 9, 384

        def sample(*shape):
            return torch.randint(-3, 4, shape, generator=rng).bfloat16() / 8

        x, dy = sample(m, 8 * n), sample(m, 24 * n)
        w1 = [sample(8, 8) for _ in range(3)]
        w2 = [sample(n, n) for _ in range(3)]
        dh = torch.full((m * 8, 3 * n), torch.nan, dtype=x.dtype)
        part = torch.full((3, 2 * 6 * 2, 8, 8), torch.nan)
        for b, g in enumerate(dy.chunk(3, -1)):
            kernel("_remat_kernel")[(12,)](x, dy.flatten()[b * 8 * n:], w1[b], w2[b],
                                            dh.flatten()[b * n:], part[b], None, None, None, None,
                                            m, n, n, 24 * n, 3 * n, 64, 64, 64)
            h = (x.view(-1, n) @ w2[b].T).view(m, 8, n)
            expected = (w1[b].T @ g.view(m, 8, n)).view(-1, n)
            self.compare(dh.chunk(3, 1)[b], expected, True)
            self.compare(part[b].sum(0), torch.einsum("mpn,mqn->pq", g.view_as(h).float(), h.float()), True)

    def test_current_peak_recasts_the_whole_tensor(self):
        kernel, _ = _cpu_tiles()
        with patch.object(producer_fp8, "_finish_quant", kernel("_finish_quant"), create=True):
            for maximum in (7., 8., 280., 2.):
                x = torch.ones(1, 13, 1024, dtype=torch.bfloat16)
                x[0, -1, -1] = -maximum
                quant = producer_fp8.FP8Input()
                quant.begin(x).copy_(x.abs().amax())
                codes, scale = quant.finish(x)
                self.compare(scale, torch.tensor(maximum / 448), True)
                expected = (x[0].float() / scale).to(codes.dtype)
                self.assertTrue(torch.equal(codes.view(torch.uint8), expected.view(torch.uint8)))
                self.assertTrue(torch.isfinite(codes.float()).all())

    def test_down_bf16_remat(self):
        kernel, _ = _cpu_tiles()
        m, n, k = 9, 384, 1024
        rng = torch.Generator().manual_seed(22)

        def sample(*shape):
            return torch.randint(-3, 4, shape, generator=rng).bfloat16() / 8

        x, w2 = sample(m * 8, k), sample(n, k)
        g, a = sample(m, 8, n), sample(8, 8)
        out, part = torch.empty_like(g), torch.full((24, 8, 8), torch.nan)
        kernel("_remat_kernel")[(12,)](x, g, a, w2, out, part, None, None, None, None,
                                       m, k, n, n * 8, n, 64, 64, 64)
        h = (x @ w2.T).view_as(g)
        self.compare(part.sum(0), torch.einsum("mpn,mqn->pq", g.float(), h.float()), True)
        self.compare(out, a.T @ g, True)

    def test_packed_joint_and_base_scale(self):
        kernel, _ = _cpu_tiles()
        rng = torch.Generator().manual_seed(137)
        m, n = 9, 384

        def sample(*shape):
            return torch.randint(-3, 4, shape, generator=rng).bfloat16() / 8

        x, b = sample(m, 8 * n), sample(3, n, n)
        w = sample(3, 8, 8)
        tensors = list(itertools.chain.from_iterable(zip(w, b)))
        base = sample(m, 24 * n)
        y = torch.empty_like(base)
        kernel("_joint_kernel")[(2,)](x, *tensors, base, y, *([None] * 5), None, m,
                                      n, n, 24 * n, 64, 128, 128, True, False)
        scaled = torch.empty_like(y)
        multiplier = torch.tensor(.157)
        kernel("_joint_kernel")[(2,)](x, *tensors, base, scaled, *([None] * 5), multiplier, m,
                                      n, n, 24 * n, 64, 128, 128, True, False)
        for i in range(3):
            h = (x.view(-1, n) @ b[i].T).view(m, 8, n)
            self.compare(y.chunk(3, 1)[i], base.chunk(3, 1)[i] + (w[i] @ h).flatten(1), True)
            residual = (base.chunk(3, 1)[i].float() * multiplier).bfloat16()
            self.compare(scaled.chunk(3, 1)[i], residual + (w[i] @ h).flatten(1), True)

    def compare(self, got, want, bf16):
        if bf16:
            torch.testing.assert_close(got, want, atol=0, rtol=0)
        else:
            self.assertLessEqual((got - want).abs().max().item(), 1e-4)

    def projection(self, m, width, out, bf16):
        rng = torch.Generator().manual_seed(17 + m + out)
        count = 3 if out == 9216 else 1
        n, k = out // (8 * count), width // 8

        def cast(z):
            return z.bfloat16().float() if bf16 else z

        def sample(shape, bound, scale):
            # Dyadic BF16 inputs exercise halfway rounding without FP32 sum-order noise.
            if bf16:
                return torch.randint(-bound, bound + 1, shape, generator=rng).float() / scale
            return torch.randn(shape, generator=rng) * (bound / (2 * scale))

        weights = [(sample((8, 8), 48, 128), sample((n, k), 4, 128)) for _ in range(count)]
        variants = ("direct", "remat", "stream") if k == 384 else ("direct", "remat")
        totals = {mode: [(torch.zeros_like(a), torch.zeros_like(b)) for a, b in weights]
                  for mode in variants}
        # Stream groups of complete 64-row tiles to bound CPU memory for the 16384-wide case.
        for start in range(0, m, 128):
            length = min(128, m - start)
            pad = -length % 8
            x = F.pad(sample((length, width), 7, 16), (0, 0, 0, pad)).view(-1, k)
            base = F.pad(sample((length, out), 9, 16), (0, 0, 0, pad))
            dy = F.pad(sample((length, out), 4, 256), (0, 0, 0, pad))
            y = _forward_tiles(x, weights, base, cast)
            seed = sample(x.shape, 5, 256) if count == 3 else None
            dx = dict.fromkeys(variants, seed)
            for i in reversed(range(count)):
                a, b = weights[i]
                g = dy.chunk(count, -1)[i]
                if count == 3:
                    self.assertEqual(g.stride(), (9216, 1))
                ref = _reference(x, g, a, b, base.chunk(count, -1)[i], dx["direct"], cast)
                self.compare(y[i], ref[0], bf16)
                for mode in variants:
                    if mode == "direct":
                        dh, da, db, dx[mode] = ref[1:]
                    else:
                        dh, da, db, dx[mode] = _reverse_tiles(x, g, a, b, dx[mode], cast,
                                                              mode == "stream")
                        self.compare(dh, ref[1], bf16)
                        self.compare(dx[mode], ref[4], bf16)
                    ta, tb = totals[mode][i]
                    ta.add_(da)
                    tb.add_(db)
        for mode in variants[1:]:
            for got, want in zip(totals[mode], totals["direct"], strict=True):
                for a, b in zip(got, want, strict=True):
                    self.compare(cast(a), cast(b), bf16)

    def test_projection_tiles(self):
        # 9 and 137 cover full 64-row tiles and odd tail tokens across all real
        # MOSS projection widths without timing out CPU CI; opt in for full M.
        lengths = (137, 2396, 4188) if os.environ.get("MOSS_LOKR_V2_FULL_M") == "1" else (9, 137)
        for m, (width, out), bf16 in itertools.product(lengths, SHAPES, (False, True)):
            with self.subTest(m=m, width=width, out=out, bf16=bf16):
                self.projection(m, width, out, bf16)

    def test_packed_dw2_and_strided_dx(self):
        # Match the physical pitch used by the remat stores, including
        # an incomplete last token pair. No transpose copy or dX regrouping.
        rng = torch.Generator().manual_seed(98)
        m, n = 9, 384

        def random(rows, cols):
            return torch.randint(-7, 8, (rows, cols), generator=rng).bfloat16() / 8

        x = random(m * 8, n)
        dx = random(m * 8, n)
        ref_dx = dx.clone()
        dh = [random(m * 8, n) for _ in range(3)]
        packed = x.new_empty((m * 8, 3 * n))
        i = torch.arange(m * 8)[:, None]
        j = torch.arange(n)[None, :]
        for b in (2, 1, 0):
            w2 = random(n, n)
            packed.view(-1)[i * 3 * n + b * n + j] = dh[b]
            dx.addmm_(packed.chunk(3, 1)[b], w2)
            ref_dx = torch.addmm(ref_dx, dh[b], w2)
        self.compare(dx, ref_dx, True)
        self.compare(packed.T @ x, torch.cat([g.T @ x for g in dh]), True)

    def test_situ_remat_row_mapping(self):
        rng = torch.Generator().manual_seed(55)
        m, n, c = 9, 2048, 128
        pre = torch.randn(m, 8 * n, dtype=torch.bfloat16, generator=rng)
        da = torch.randn(m, 4 * n, dtype=torch.bfloat16, generator=rng)
        expected = torch.cat(situ_backward_ref(*pre.chunk(2, 1), da), 1)
        out = torch.empty_like(pre)
        for start in range(0, m * 8, 64):
            u = start // 2 + torch.arange(32)
            valid = u < m * 4
            for col in range(0, n, c):
                j = col + torch.arange(c)[None, :]
                off = ((u // 4 * 8 + u % 4) * n)[:, None] + j
                up, gate, d = [pre.new_zeros((32, c)) for _ in range(3)]
                up[valid] = pre.flatten()[off[valid]]
                gate[valid] = pre.flatten()[off[valid] + 4 * n]
                d[valid] = da.view(-1, n)[u[valid], col:col+c]
                pair = torch.stack(situ_backward_ref(up, gate, d), -1).view(8, 4, c, 2)
                dy = pair.permute(0, 3, 1, 2).reshape(64, c)
                rows = out.view(-1, n)[start:start+64, col:col+c]
                rows.copy_(dy[:len(rows)])
        self.compare(out, expected, True)

    def test_fp8_pre_situ_backward(self):
        # A CTA owns 64 factor rows and 128 columns from each of eight
        # shards. Test a tail token and a zero tile as well as a dense tile.
        rng = torch.Generator().manual_seed(71)
        m = 9
        pre = torch.randn(m, 16384, generator=rng, dtype=torch.bfloat16)
        pre[:8].view(8, 8, 2048)[:, :, :128] = 0
        da = torch.randn(m, 8192, generator=rng, dtype=torch.bfloat16)
        tiles = F.pad(pre, (0, 0, 0, 7)).view(2, 64, 16, 128).transpose(1, 2).float()
        scale = tiles.abs().amax((2, 3), keepdim=True).clamp_min(1e-12) / 448
        codes = (tiles / scale).to(torch.float8_e4m3fn)
        self.assertEqual(scale.numel(), 32)
        self.assertEqual(codes.element_size(), 1)
        decoded = (codes.float() * scale).bfloat16().transpose(1, 2).reshape(-1, 16384)[:m]
        actual, ref = [torch.cat(situ_backward_ref(*p.chunk(2, 1), da), 1).flatten().double()
                       for p in (decoded, pre)]
        self.assertGreaterEqual(F.cosine_similarity(actual, ref, dim=0).item(), .999)

    def test_kernel_signatures(self):
        path = Path(lokr_v2.__file__)
        source = path.read_text()
        tree = ast.parse(source)
        functions = {f.name: f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}
        expected = {
            "_joint_kernel": ("X A B AK BK AV BV BASE OUT ACTIVE T0 T1 PRE_SCALE PEAK BASE_SCALE "
                              "M K N SB R C D QKV SITU"),
            "_remat_kernel": "X DY W1 W2 DH PART PRE DA PRE_SCALE PEAK M K N SY SH R C D",
        }
        launches = {n.func.value.id: n for n in ast.walk(tree) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Subscript) and isinstance(n.func.value, ast.Name)}
        self.assertEqual(set(launches), set(expected))
        for name, signature in expected.items():
            fn, call = functions[name], launches[name]
            names = signature.split()
            self.assertEqual([a.arg for a in fn.args.args], names)
            self.assertEqual(len(call.args), len(names))
            options = {"num_warps", "num_stages", "enable_fp_fusion"}
            self.assertEqual({kw.arg for kw in call.keywords}, options)
            for i, arg in enumerate(fn.args.args):
                if i > names.index("M"):
                    self.assertEqual(ast.unparse(arg.annotation), "tl.constexpr")
                else:
                    self.assertIsNone(arg.annotation)
            for kw in fn.decorator_list[0].keywords:
                self.assertEqual(ast.literal_eval(kw.value), ["M"])
        allowed = {"tl", "range", "_situ_grad", *functions}
        for table in symtable.symtable(source, str(path), "exec").get_children():
            if table.get_name() in functions and functions[table.get_name()].decorator_list:
                self.assertFalse(set(table.get_globals()) - allowed)

    def test_no_early_return_in_entry_kernels(self):
        # Triton ast_to_ttir evaluates statements after `if CONSTEXPR: return`
        # even when optional pointers are None.
        gb10_dir = Path(lokr_v2.__file__).parent
        targets = {
            gb10_dir / "kron_joint.py": {"_joint"},
            gb10_dir / "lokr_v2.py": {"_joint_kernel", "_remat_kernel"},
            gb10_dir / "producer_fp8.py": {"_finish_quant"},
            gb10_dir.parent / "fp8_base.py": {"_cast", "_cast_mx", "_transpose_mx"},
            gb10_dir.parent / "nvfp4_base.py": {"_pack_nvfp4"},
        }
        for path, names in targets.items():
            tree = ast.parse(path.read_text(), str(path))
            self.assertTrue(names <= {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)})
            for fn in ast.walk(tree):
                if isinstance(fn, ast.FunctionDef) and fn.name in names:
                    returns = [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Return)]
                    self.assertEqual(returns, [], f"early return in {path.name}:{fn.name}")
