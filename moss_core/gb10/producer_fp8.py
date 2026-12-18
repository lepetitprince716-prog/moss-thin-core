"""Tensorwise E4M3 inputs from rounded BF16 producer epilogues."""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _finish_quant(X, PEAK, Q, SCALE, size, BLOCK: tl.constexpr):
        # The producer grid has completed its global maximum.
        peak = tl.load(PEAK)
        scale = tl.div_rn(tl.where(peak < 1e-12, 1e-12, peak), 448.)
        pid = tl.program_id(0)
        if pid == 0:
            tl.store(SCALE, scale)
        for offset in range(pid * BLOCK, size, tl.num_programs(0) * BLOCK):
            idx = offset + tl.arange(0, BLOCK)
            x = tl.load(X + idx, idx < size, 0.).to(tl.float32)
            tl.store(Q + idx, x / scale, idx < size)


class FP8Input:
    """One graph-local BF16 producer and its exact-peak GEMM operand."""

    def begin(self, x):
        self.peak = x.new_zeros((), dtype=torch.float32)
        return self.peak

    def finish(self, x):
        q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        scale = torch.empty_like(self.peak)
        _finish_quant[(512,)](x, self.peak, q, scale, x.numel(), 2048)
        return q.view(-1, q.size(-1)), scale
