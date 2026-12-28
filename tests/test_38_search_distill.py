import unittest

import torch
from _causal import TokenLM

from _target import load

topic = load("38_search_distill")


class SearchDistillTests(unittest.TestCase):
    def run_round(self, target, overlap=False):
        actor = TokenLM(3, 3)
        actor.weight.data.zero_()
        optimizer = torch.optim.SGD(actor.parameters(), lr=.5)
        prompts = torch.tensor([[2], [2]])
        train = torch.tensor([True, False])

        def verify(ids, mask):
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual(ids.size(0), 1)
            return ids[:, :, 0].eq(target)

        def evaluate(model, ids, attention):
            self.assertFalse(torch.is_grad_enabled())
            return model(ids, attention_mask=attention)[0, -1].softmax(-1)[1]

        return topic.sequence_distill_round(
            actor, optimizer, prompts, verify, torch.Generator().manual_seed(42),
            k=32, max_new_tokens=2, attention_mask=torch.ones_like(prompts, dtype=torch.bool),
            train=train, heldout=train if overlap else ~train, evaluate=evaluate)

    def test_independent_truth_can_disagree_with_verifier(self):
        for target in (0, 1):
            result = self.run_round(target)
            self.assertEqual(result["coverage"].item(), 1.)
            self.assertEqual(result["after"] > result["before"], target == 1)
            self.assertFalse(any(t.requires_grad for t in result.values()))

    def test_split_leakage_rejected(self):
        with self.assertRaises(ValueError):
            self.run_round(1, overlap=True)

    def test_sequence_search_filters_before_causal_imitation(self):
        actor = TokenLM(3, 3)
        actor.weight.data.zero_()
        opt = torch.optim.SGD(actor.parameters(), lr=.1)
        calls = []

        def record(_, inputs):
            if torch.is_grad_enabled():
                calls.append(inputs[0].clone())

        actor.register_forward_pre_hook(record)
        flags = torch.tensor([[True, True], [False, False], [False, True]])

        def run():
            return topic.sequence_distill_round(actor, opt, torch.tensor([[1], [0], [2], [1]]),
                                                lambda *_: flags, torch.Generator().manual_seed(42),
                                                attention_mask=torch.ones(4, 1, dtype=torch.bool), k=2, max_new_tokens=4,
                                                train=torch.tensor([True, True, True, False]),
                                                heldout=torch.tensor([False, False, False, True]),
                                                evaluate=lambda *_: torch.tensor(0.))

        result = run()
        self.assertEqual(calls[0][:, 0].tolist(), [1, 1, 2])
        self.assertAlmostEqual(result["coverage"].item(), 2/3, places=6)
        torch.testing.assert_close(result["loss"], torch.tensor(3.).log())
        weight = torch.zeros_like(actor.weight, requires_grad=True)
        expected = 0.
        for row, draw in flags.nonzero().tolist():
            seq = result["ids"][row, draw][result["mask"][row, draw]]
            prefix = torch.cat((torch.tensor([1 if row == 0 else 2]), seq[:-1]))
            expected -= weight.log_softmax(1)[prefix, seq].mean() / (2 * flags[row].sum())
        torch.testing.assert_close(actor.weight.grad, torch.autograd.grad(expected, weight)[0])
        flags.zero_()
        self.assertEqual(run()["loss"].item(), 0.)
        self.assertEqual(len(calls), 1)
