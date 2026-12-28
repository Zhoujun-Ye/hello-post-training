import unittest

import torch


from _target import load

class EpisodeTests(unittest.TestCase):
    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            load("32_agentic_step").agentic_batch_step(
                None, None, [], None, torch.Generator(), max_turns=0, max_action_tokens=1)

    def test_only_actions_receive_gradient_and_turns_share_credit(self):
        from _causal import TokenLM

        actor = TokenLM(5, 5)
        actor.weight.data.zero_()
        opt = torch.optim.SGD(actor.parameters(), lr=.1)

        def collect(envs, policy, max_turns):
            turns = torch.tensor([[-1, 0, 0, -1, -1, 1, -1]])
            return dict(input_ids=torch.tensor([[4, 1, 0, 2, 3, 0, 2]]),
                        attention_mask=torch.ones_like(turns, dtype=torch.bool),
                        turn_ids=turns, action_mask=turns.ge(0),
                        rewards=torch.tensor([[1., 4.]]), turn_mask=torch.tensor([[True, True]]),
                        terminated=torch.tensor([True]), truncated=torch.tensor([False]))

        _, returns, loss = load("32_agentic_step").agentic_batch_step(
            actor, opt, [None], collect, torch.Generator(), max_turns=2,
            max_action_tokens=3, gamma=.5, bootstrap=lambda _: self.fail("terminal"))
        self.assertEqual(returns.tolist(), [[3., 4.]])
        torch.testing.assert_close(loss, 10 * torch.tensor(5.).log())
        expected = torch.zeros_like(actor.weight)
        for context, target, credit in ((4, 1, 3.), (1, 0, 3.), (3, 0, 4.)):
            expected[context] = credit / 5
            expected[context, target] -= credit
        torch.testing.assert_close(actor.weight.grad, expected)

    def test_span_credit_and_truncated_bootstrap(self):
        from _causal import CachedLM

        actor = CachedLM()
        actor.table.data[0] = torch.tensor([1., 2., 3.])
        opt = torch.optim.SGD(actor.parameters(), lr=.1)

        def collect(envs, policy, max_turns):
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual(policy((2,)), (1, 0))
            self.assertEqual(policy((1,)), (0,))
            turns = torch.tensor([[-1, 0, 0, -1, 1, -1], [-1, 0, -1, -1, -1, -1]])
            return dict(input_ids=torch.tensor([[2, 1, 0, 1, 0, 2], [1, 0, 2, 0, 0, 0]]),
                        attention_mask=torch.arange(6) < torch.tensor([[6], [3]]),
                        turn_ids=turns, action_mask=turns.ge(0),
                        rewards=torch.tensor([[1., 2.], [3., 0.]]),
                        turn_mask=torch.tensor([[True, True], [True, False]]),
                        truncated=torch.tensor([False, True]), terminated=torch.tensor([True, False]))

        def bootstrap(history):
            self.assertEqual(history, (1, 0, 2))
            return 4.

        batch, returns, loss = load("32_agentic_step").agentic_batch_step(
            actor, opt, [None, None], collect, torch.Generator(), max_turns=2,
            max_action_tokens=3, gamma=.5, bootstrap=bootstrap)
        torch.testing.assert_close(returns, torch.tensor([[2., 2.], [5., 0.]]))
        self.assertFalse(loss.requires_grad)
        self.assertAlmostEqual(loss.item(), 0., places=5)
