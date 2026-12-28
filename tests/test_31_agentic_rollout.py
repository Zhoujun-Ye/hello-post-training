import unittest
from unittest.mock import Mock

import torch

from _target import load

topic = load("31_agentic_rollout")


class RolloutTests(unittest.TestCase):
    def test_budget_and_validation(self):
        env = Mock()
        env.reset.return_value = (1,)
        env.step.return_value = ((2,), 0., False, False)
        with self.assertRaises(ValueError):
            topic.collect_span_batch([env], Mock(), 0)
        env.reset.assert_not_called()
        batch = topic.collect_span_batch([env], lambda _: (0,), 1)
        env.step.assert_called_once_with((0,))
        self.assertTrue(batch["truncated"].item())

    def test_role_mask_keeps_actions_only(self):
        roles = torch.tensor([[0, 1, 2, 1, 3], [0, 2, 2, 3, 3]])
        torch.testing.assert_close(topic.action_mask(roles),
                                   torch.tensor([[False, True, False, True, False], [False] * 5]))

    def test_variable_spans_keep_observations_and_boundaries(self):
        first, second = Mock(), Mock()
        first.reset.return_value = (8, 9)
        second.reset.return_value = (7,)
        first.step.side_effect = [((4,), .5, False, False), ((5, 6), 1., True, True)]
        second.step.return_value = ((3,), -1., False, True)
        policy = Mock(side_effect=[(1, 0), (0,), (2,)])
        batch = topic.collect_span_batch([first, second], policy, 2)
        self.assertEqual(policy.call_args_list[1].args[0], (8, 9, 1, 0, 4))
        self.assertEqual(batch["input_ids"][0].tolist(), [8, 9, 1, 0, 4, 0, 5, 6])
        self.assertEqual(batch["roles"][1].tolist(), [0, 1, 2, 3, 3, 3, 3, 3])
        self.assertEqual(batch["turn_ids"][0].tolist(), [-1, -1, 0, 0, -1, 1, -1, -1])
        torch.testing.assert_close(batch["attention_mask"], batch["roles"] != 3)
        torch.testing.assert_close(batch["action_mask"], batch["roles"] == 1)
        self.assertEqual(batch["turn_mask"].tolist(), [[True, True], [True, False]])
        self.assertEqual(batch["terminated"].tolist(), [True, False])
        self.assertEqual(batch["truncated"].tolist(), [False, True])
        self.assertEqual(batch["rewards"].tolist(), [[.5, 1.], [-1., 0.]])
