import unittest

import torch

from _target import load

turn_gspo_loss = load("34_agentic_objectives").turn_gspo_loss


class AgenticObjectiveTests(unittest.TestCase):
    def test_observations_and_empty_turns_do_not_change_ratios(self):
        old = torch.full((1, 5), -3., requires_grad=True)
        new = (old.detach() + torch.tensor([[4., 500., .25, .5, 20.]]).log()).requires_grad_()
        mask = torch.tensor([[True, False, True, True, False]])
        turns = torch.tensor([[0, -1, 0, 1, -1]])
        credit = torch.tensor([[1., -1., 100.]], requires_grad=True)
        loss = turn_gspo_loss(new, old, mask, turns, credit, clip_eps=.2)
        torch.testing.assert_close(loss, torch.tensor(-.1))
        loss.backward()
        torch.testing.assert_close(new.grad, torch.tensor([[-.25, 0., -.25, 0., 0.]]))
        self.assertIsNone(old.grad)
        self.assertIsNone(credit.grad)

    def test_faults_removed_before_centering_but_budget_failures_remain(self):
        old = torch.full((1, 3, 3), -2., requires_grad=True)
        ids = torch.tensor([[[0, -1, 1], [0, -1, -1], [0, 1, 2]]])
        new = old.detach().clone().requires_grad_()
        rewards = torch.tensor([[1., 0., torch.nan]], requires_grad=True)
        faults = torch.tensor([[False, False, True]])
        mt = load("34_agentic_objectives").mt_dapo_loss
        loss = mt(new, old, ids >= 0, ids, rewards, faults, .5, .2, .4)
        torch.testing.assert_close(loss, torch.tensor(-.25 / 3))
        loss.backward()
        torch.testing.assert_close(new.grad, torch.tensor([[[-.25, 0., -.5], [.5, 0., 0.], [0.]*3]]) / 3)
        self.assertIsNone(rewards.grad)
        self.assertIsNone(old.grad)

    def test_asymmetric_clip_and_no_mixed_prompts(self):
        mt = load("34_agentic_objectives").mt_dapo_loss
        old = torch.full((2, 2, 1), -2.)
        new = (old + torch.tensor([[[1.6], [.5]], [[1.], [1.]]]).log()).requires_grad_()
        ids = torch.zeros_like(new, dtype=torch.long)
        faults = torch.tensor([[False, False], [False, True]])
        args = new, old, ids >= 0, ids
        loss = mt(*args, torch.tensor([[1., -1.], [1., -1.]]), faults, 1., .2, .4)
        torch.testing.assert_close(loss, torch.tensor(-.3))
        empty = mt(*args, torch.ones(2, 2), faults, 1., .2, .4)
        self.assertEqual(empty.item(), 0.)
        empty.backward()
        torch.testing.assert_close(new.grad, torch.zeros_like(new))

    def test_group_preserves_fault_and_masks_padded_rewards(self):
        batch = {key: torch.arange(12).view(4, 3) for key in ("input_ids", "turn_ids")}
        batch.update(attention_mask=torch.ones(4, 3, dtype=torch.bool),
                     action_mask=torch.tensor([[False, True, False]]*4),
                     rewards=torch.tensor([[1., 2.], [3., 999.], [0., 1.], [4., 5.]]),
                     turn_mask=torch.tensor([[True, True], [True, False]]*2))
        faults = torch.tensor([False, True, False, False])
        group = load("34_agentic_objectives").group_trajectories(batch, 2, faults)
        self.assertEqual(group["outcomes"].tolist(), [[3., 3.], [1., 4.]])
        self.assertEqual(group["faults"].tolist(), [[False, True], [False, False]])
        torch.testing.assert_close(group["input_ids"][1, 0], batch["input_ids"][2])
