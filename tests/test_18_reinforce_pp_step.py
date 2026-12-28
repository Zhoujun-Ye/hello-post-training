import unittest

import torch

from _rollout_checks import MultiEpochChecks
from _target import load

step = load("18_reinforce_pp_step").reinforce_pp_step


class UpdateTests(MultiEpochChecks, unittest.TestCase):
    algorithm = "reinforce_pp"
    update = staticmethod(step)

    def test_disabled_kl_skips_reference(self):
        self.ref.register_forward_pre_hook(lambda *_: self.fail("KL disabled"))
        result = self.run_batch(beta=0.)
        self.assertTrue(result["loss"].isfinite())

    def test_no_group_baseline_required(self):
        out = self.update(self.actor, self.ref, self.opt, self.prompts, lambda *_: self.scores[:, :1],
                          torch.Generator().manual_seed(3), attention_mask=torch.ones_like(self.prompts, dtype=torch.bool),
                          mini_batch_size=2, micro_batch_size=2, group_size=1, max_new_tokens=2)
        self.assertEqual(out["ids"].shape, (2, 1, 2))
