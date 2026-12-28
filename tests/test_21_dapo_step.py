import unittest

import torch

from _rollout_checks import MultiEpochChecks
from _target import load

step = load("21_dapo_step").dapo_step


class UpdateTests(MultiEpochChecks, unittest.TestCase):
    algorithm = "dapo"
    update = staticmethod(step)

    def test_empty_filter_skips_optimizer(self):
        self.scores = torch.full((2, 3), .1)
        self.opt = torch.optim.AdamW(self.actor.parameters(), lr=.1)
        result = self.run_batch()
        self.assertEqual(result["losses"].numel(), 0)
        self.assertFalse(self.opt.state)

    def test_replay_only_retained_groups_even_if_scores_tie(self):
        batches = []

        def record(_, inputs):
            if torch.is_grad_enabled():
                batches.append(inputs[0].clone())

        self.actor.register_forward_pre_hook(record)

        def verify(ids, mask):
            return {"acc": torch.tensor([[1, 1, 1], [1, 0, 1]]), "score": torch.ones(2, 3)}

        result = step(self.actor, self.opt, self.prompts, verify, torch.Generator().manual_seed(42),
                      attention_mask=torch.ones_like(self.prompts, dtype=torch.bool),
                      mini_batch_size=2, micro_batch_size=2, group_size=3, max_new_tokens=3, epochs=2)
        self.assertEqual(result["ids"].shape, (2, 3, 3))
        self.assertFalse(result["advantages"].any())
        self.assertEqual(len(batches), 2)
        for batch in batches:
            torch.testing.assert_close(batch[:, :2], self.prompts[1:].expand(3, -1))

    def test_refill_from_new_prompts_before_training(self):
        def reserve():
            yield (torch.tensor([[1, 1], [2, 2]]), lambda *_: torch.tensor([[1., 1., 1.], [0., 1., 0.]]),
                   torch.ones(2, 2, dtype=torch.bool))
            self.fail("Already filled the batch")
        result = self.run_batch(reserve=reserve(), length_window=3)
        self.assertEqual(result["prompt_ids"].tolist(), [[1, 2], [2, 2]])
        self.assertTrue(result["advantages"][1].any())
        self.assertEqual(self.prompts.tolist(), [[1, 2], [2, 1]])

    def test_length_penalty_before_standardization(self):
        self.scores = torch.tensor([[1., 0., 1.], [1., 1., 1.]])
        result = self.run_batch(length_window=3)
        scores = self.scores.detach() - result["mask"].sum(-1) / 3
        std, mean = torch.std_mean(scores, 1, correction=0, keepdim=True)
        expected = (scores - mean) / (std + 1e-6)
        self.assertTrue(expected[1].any())
        expected[1] = 0
        torch.testing.assert_close(result["advantages"][:, :, 0], expected)
        first = result["mask"][0]
        torch.testing.assert_close(result["losses"][0], -(expected[0] * first.sum(-1)).sum() / first.sum())

    def test_length_differences_cannot_rescue_all_pass_or_all_fail(self):
        self.scores = torch.tensor([[1., 1., 1.], [0., 0., 0.]])
        result = self.run_batch(length_window=3)
        self.assertFalse(result["advantages"].any())
        self.assertEqual(result["losses"].numel(), 0)

    def test_mixed_group_survives_tied_shaped_rewards(self):
        # Only full-length responses pass, so a one-token window cancels their reward.
        def verify(ids, mask):
            passed = mask.all(-1)
            self.assertTrue((passed.any(-1) & ~passed.all(-1)).any())
            return passed.float()

        result = step(self.actor, self.opt, self.prompts, verify, torch.Generator().manual_seed(42),
                      attention_mask=torch.ones_like(self.prompts, dtype=torch.bool),
                      mini_batch_size=2, micro_batch_size=2, group_size=3, max_new_tokens=3, length_window=1)
        torch.testing.assert_close(result["losses"], torch.zeros(2))
        self.assertFalse(result["advantages"].any())

    def test_invalid_penalty_window(self):
        for window in (-1, .5, 4):
            with self.assertRaises(ValueError):
                self.run_batch(length_window=window)

    def test_accuracy_is_independent_of_reward_in_both_batches(self):
        def verify(ids, mask):
            return {"acc": torch.tensor([[True, True, True], [False, True, False]]),
                    "score": torch.tensor([[1., 2., 3.], [-1., 1., -1.]])}

        reserve = [(torch.tensor([[1, 1], [2, 2]]), verify, torch.ones(2, 2, dtype=torch.bool))]
        result = step(self.actor, self.opt, self.prompts, verify, torch.Generator().manual_seed(42),
                      attention_mask=torch.ones_like(self.prompts, dtype=torch.bool),
                      mini_batch_size=2, micro_batch_size=2, group_size=3, max_new_tokens=3, reserve=reserve, length_window=3)
        self.assertEqual(result["prompt_ids"].tolist(), [[2, 2], [2, 1]])
        shaped = torch.tensor([-1., 1., -1.]) - result["mask"].sum(-1) / 3
        expected = (shaped - shaped.mean(1, True)) / (shaped.std(1, correction=0, keepdim=True) + 1e-6)
        torch.testing.assert_close(result["advantages"][:, :, 0], expected)

    def test_lazy_reserve_moves_padding_with_the_prompt(self):
        from _causal import CachedLM

        self.actor = CachedLM()
        self.opt = torch.optim.SGD(self.actor.parameters(), lr=.01)
        original = torch.ones_like(self.prompts, dtype=torch.bool)

        def reserve():
            yield (torch.tensor([[2, 1]]), lambda *_: torch.tensor([[0., 1., 0.]]),
                   torch.tensor([[False, True]]))
            self.fail("Must not consume the next prompt batch")

        out = self.run_batch(reserve=reserve(), attention_mask=original)
        self.assertTrue(original.all())
        self.assertEqual(out["attention_mask"].tolist(), [[True, True], [False, True]])
        torch.testing.assert_close(self.actor.calls[-1][2][:, :2],
                                   out["attention_mask"].repeat_interleave(3, 0))
