"""Frozen projection paging around whole blocks, outside recomputation."""
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint


class HostMasters:
    """A ring of N-S device slots. One forward/backward pair is one traversal."""

    def __init__(self, model, device, blocks_to_swap):
        device = torch.device(device)
        self.n = len(model.layers)
        self.keep = self.n - blocks_to_swap
        if not 0 < self.keep <= self.n:
            raise ValueError("blocks_to_swap must leave at least one resident block")
        self.handles, self.registered = [], []
        self.stream = None
        self.ready, self.host, self.slots = {}, {}, {}
        if not blocks_to_swap:
            model.to(device)
            return
        if device.type == "cuda":
            self.stream = torch.cuda.Stream(device=device)
        # If fewer than half the blocks swap, the middle blocks never move.
        self.weights = {i: [_projection_weight(m) for m in block.proj.values()]
                        for i, block in enumerate(model.layers)
                        if i < blocks_to_swap or i >= self.keep}
        moving = {p for weights in self.weights.values() for p in weights}
        if any(p.requires_grad or p.device.type != "cpu" for p in moving):
            raise ValueError("H2D-only swapping requires frozen CPU base weights")
        for p in model.parameters():
            if p not in moving:
                p.data = p.detach().to(device)
        try:
            self._allocate(model, device)
        except BaseException:
            self.close()
            for i, flat in self.host.items():
                self._bind(i, flat)
            raise

    def _allocate(self, model, device):
        for i, weights in self.weights.items():
            flat = torch.cat([p.detach().flatten() for p in weights])
            self.host[i] = self._pin(flat) if self.stream else flat
            if i < self.keep:
                # A hybrid ring may share a slot between packed bytes and a
                # larger BF16 block. Copy only the live prefix in either case.
                size = max(sum(p.nbytes for p in self.weights[j]) for j in range(i, self.n, self.keep))
                slot = self.slots[i] = torch.empty(size, device=device, dtype=torch.uint8)
                self._bind(i, slot[:flat.nbytes].view(flat.dtype).copy_(self.host[i]))
            else:
                self._bind(i, self.host[i])
        for i, block in enumerate(model.layers):
            self.handles.append(block.register_forward_pre_hook(partial(self._before, i)))
            self.handles.append(block.register_forward_hook(partial(self._after, i)))

    def _pin(self, flat):
        try:
            status = torch.cuda.cudart().cudaHostRegister(flat.data_ptr(), flat.nbytes, 0)
            if int(status) == 0:
                self.registered.append(flat)
                return flat
        except (AttributeError, RuntimeError):
            pass
        try:
            return flat.pin_memory()
        except RuntimeError:
            return flat

    def _bind(self, i, flat):
        # Keep parameter identities. Saved transposed views see the same slot
        # and the same bytes again before the block's backward starts.
        offset = 0
        for p in self.weights[i]:
            p.data = flat.narrow(0, offset, p.numel()).view_as(p)
            offset += p.numel()

    def _swap(self, old, new):
        src = self.host[new]
        slot = self.slots[old % self.keep][:src.nbytes].view(src.dtype)
        self._bind(old, self.host[old])
        if self.stream:
            self.stream.wait_stream(torch.cuda.current_stream(slot.device))
            with torch.cuda.stream(self.stream):
                slot.copy_(src, non_blocking=True)
                self.ready[new] = self.stream.record_event()
        else:
            slot.copy_(src)
        self._bind(new, slot)

    def _before(self, i, *args):
        if i in self.ready:
            torch.cuda.current_stream(self.stream.device).wait_event(self.ready.pop(i))

    def _after(self, i, block, inputs, output):
        if output.requires_grad:
            output.register_hook(partial(self._backward, i))
        if i + self.keep < self.n:
            self._swap(i, i + self.keep)
        if i == self.n - 1 and not torch.is_grad_enabled():
            for j in reversed(range(self.keep, self.n)):
                self._swap(j, j - self.keep)

    def _backward(self, i, grad):
        if self.keep <= i + 1 < self.n:
            self._swap(i + 1, i + 1 - self.keep)
        self._before(i)
        return grad

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        try:
            if self.stream:
                self.stream.synchronize()
        finally:
            for flat in self.registered:
                torch.cuda.cudart().cudaHostUnregister(flat.data_ptr())
            self.registered.clear()


def _projection_weight(layer):
    base = getattr(layer, "base", layer)
    return base.codes if hasattr(base, "codes") else base.weight


def checkpoint_blocks(blocks):
    for block in blocks:
        block.forward = partial(checkpoint, block.forward, use_reentrant=False,
                                preserve_rng_state=False)


def checkpoint_blocks_olse(blocks):
    """Selective activation checkpointing: save SDPA (O+LSE), recompute other block ops."""
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

    sdpa_ops = set()
    for name in (
        "_scaled_dot_product_cudnn_attention",
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_efficient_attention",
        "_scaled_dot_product_attention_math",
    ):
        packet = getattr(torch.ops.aten, name, None)
        if packet is not None and hasattr(packet, "default"):
            sdpa_ops.add(packet.default)

    def policy_fn(ctx, op, *args, **kwargs):
        if op in sdpa_ops:
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    ctx_fn = partial(create_selective_checkpoint_contexts, policy_fn)
    for block in blocks:
        block.forward = partial(
            checkpoint,
            block.forward,
            use_reentrant=False,
            preserve_rng_state=False,
            context_fn=ctx_fn,
        )


def set_activation_memory_budget(budget):
    from torch._functorch import config
    if not 0 <= budget <= 1:
        raise ValueError("activation_budget must lie in [0, 1]")
    config.activation_memory_budget = budget


def compile_blocks(blocks, seq_range, *, options=None):
    low, high = seq_range

    def mark_sequence(block, inputs):
        for tensor in inputs[:2]:  # Hidden state and RoPE have the same token axis.
            torch._dynamo.mark_dynamic(tensor, 1, min=low, max=high)

    for block in blocks:
        if low != high:
            block.register_forward_pre_hook(mark_sequence)
        block.forward = torch.compile(block.forward, fullgraph=True, options=options)
