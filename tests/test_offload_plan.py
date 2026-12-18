import copy
import unittest
from unittest.mock import patch

import torch
from torch._functorch import config

from moss_core.lora import inject_lora, projections
from moss_core.model import MOSSConfig, MOSSImageTransformer, stream_fp32_
from moss_core.offload import HostMasters, checkpoint_blocks, set_activation_memory_budget


def tiny_model():
    cfg = MOSSConfig(dim=16, num_heads=2, num_layers=5, text_dim=12,
                     latent_channels=4, freq_dim=8, ffn_dim=24)
    return stream_fp32_(MOSSImageTransformer(cfg).bfloat16())


class OffloadPlan(unittest.TestCase):
    def test_constructor_rolls_back_registrations_and_hooks(self):
        for fail_at in ("slot", "hook"):
            # Use only moving projections so no real CUDA allocation precedes the ring.
            model = torch.nn.Module()
            model.layers = torch.nn.ModuleList(torch.nn.Module() for _ in range(5))
            for block in model.layers:
                block.proj = torch.nn.ModuleDict({"q": torch.nn.Linear(4, 4, bias=False).requires_grad_(False)})
            with (self.subTest(fail_at=fail_at), patch("torch.cuda.Stream"),
                  patch("torch.cuda.cudart") as cudart, patch("torch.empty") as allocate,
                  patch.object(model.layers[1], "register_forward_hook", side_effect=MemoryError("hook"))):
                runtime = cudart.return_value
                runtime.cudaHostRegister.return_value = 0
                if fail_at == "slot":
                    allocate.side_effect = torch.OutOfMemoryError("slot")
                else:
                    allocate.side_effect = lambda size, **kwargs: torch.zeros(size, dtype=torch.uint8)
                with self.assertRaisesRegex((torch.OutOfMemoryError, MemoryError), fail_at):
                    HostMasters(model, "cuda", 3)
                pins = [c.args[0] for c in runtime.cudaHostRegister.call_args_list]
                self.assertEqual(len(pins), 1 if fail_at == "slot" else 5)
                self.assertEqual([c.args[0] for c in runtime.cudaHostUnregister.call_args_list], pins)
                for block in model.layers:
                    self.assertFalse(block._forward_pre_hooks or block._forward_hooks)

    def test_residency_and_frozen_guard(self):
        model = tiny_model()
        with self.assertRaisesRegex(ValueError, "frozen"):
            HostMasters(model, "cpu", 1)
        for bad in (-1, 5, 6):
            with self.assertRaises(ValueError):
                HostMasters(model, "cpu", bad)
        inject_lora(model, 2, 2)
        pager = HostMasters(model, "cpu", 0)
        self.assertEqual(len(pager.slots), 0)
        self.assertFalse(pager.handles)
        pager.close()

    def test_reverse_walk_reuses_slots_and_preserves_gradients(self):
        torch.manual_seed(8)
        original = tiny_model()
        inject_lora(original, 3, 2)
        for _, _, _, b, _ in projections(original):
            torch.nn.init.normal_(b, std=0.2)
        for swap, checkpoint in ((1, False), (2, True), (3, False), (4, True)):
            resident, paged = copy.deepcopy(original), copy.deepcopy(original)
            pager = HostMasters(paged, "cpu", swap)
            hosts = {i: t.clone() for i, t in pager.host.items()}
            self.assertEqual(len(pager.slots), min(swap, 5 - swap))
            if checkpoint:
                checkpoint_blocks(paged.layers)
            for step in range(3):
                args = torch.randn(1, 4, 2, 3), 825., torch.randn(1, 3 + step, 12)
                with torch.no_grad():
                    self.assertTrue(torch.equal(paged(*args), resident(*args)))
                before = sum(slot._version for slot in pager.slots.values())
                outputs = []
                for model in (resident, paged):
                    model.zero_grad()
                    pred = model(*args)
                    outputs.append(pred)
                    pred.square().mean().backward()
                self.assertTrue(torch.equal(*outputs))
                # Exactly S copies in each direction of traversal, no extra reload.
                self.assertEqual(sum(t._version for t in pager.slots.values()) - before, 2 * swap)
                for i, tensor in hosts.items():
                    self.assertTrue(torch.equal(pager.host[i], tensor))
                for a, b in zip(resident.parameters(), paged.parameters()):
                    self.assertTrue(torch.equal(a, b))
                    if a.requires_grad:
                        self.assertTrue(torch.equal(a.grad, b.grad))
                        with torch.no_grad():
                            a.add_(a.grad, alpha=-0.1)
                            b.add_(b.grad, alpha=-0.1)
            pager.close()

    def test_activation_budget(self):
        old = config.activation_memory_budget
        try:
            set_activation_memory_budget(0.25)
            self.assertEqual(config.activation_memory_budget, 0.25)
            with self.assertRaises(ValueError):
                set_activation_memory_budget(1.1)
        finally:
            set_activation_memory_budget(old)
