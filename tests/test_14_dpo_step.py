import unittest

import torch

from _causal import TinyLM
from _target import load

topic = load("14_dpo_step")
step = topic.dpo_step


class UpdateTests(unittest.TestCase):
    def test_shift_mask_and_exact_sgd(self):
        actor = torch.nn.Embedding(4, 4)
        actor.weight.data.zero_()
        actor.weight.grad = torch.ones_like(actor.weight)
        opt = torch.optim.SGD(actor.parameters(), lr=1.)
        ids = torch.tensor([[3, 2, 1, 0], [3, 2, 0, 3]])
        mask = torch.tensor([[False, False, True, True], [False, False, True, False]])
        expected = torch.zeros_like(actor.weight)
        ref = torch.nn.Embedding(4, 4)
        ref.weight.data.zero_()
        ref.weight.data[2, 1] = torch.tensor(2.).log()
        loss = step(actor, opt, ids[None], mask[None], beta=1.,
                    ref_scores=topic.cache_reference_scores(ref, ids[None], mask[None]))
        torch.testing.assert_close(loss, torch.tensor(3.).log())
        expected[2, 1], expected[2, 0] = 2/3, -2/3
        expected[1] = torch.tensor([.75, -.25, -.25, -.25]) * (2/3)
        self.assertIsNone(ref.weight.grad)
        self.assertFalse(loss.requires_grad)
        torch.testing.assert_close(actor.weight, expected)

    def test_same_final_token_different_prefixes(self):
        ids = torch.tensor([[[1, 2, 0, 0], [1, 1, 2, 0]],
                            [[2, 1, 0, 0], [2, 2, 1, 0]]])
        mask = torch.tensor([[[0, 1, 1, 0], [0, 1, 1, 1]]]).bool().expand_as(ids)
        model = TinyLM(outputs=3)
        opt = torch.optim.AdamW(model.parameters(), lr=.01)
        ref = TinyLM(seed=71)
        loss = step(model, opt, ids, mask, beta=.8, ref_scores=topic.cache_reference_scores(ref, ids, mask))
        self.assertTrue(all(not grad for grad, _, _ in ref.calls))
        self.assertTrue(all(p.grad is None for p in ref.parameters()))

        @torch.no_grad()
        def margin(seed):
            scorer = TinyLM(seed=seed)
            scores = []
            for row, valid in zip(ids.flatten(0, 1), mask.flatten(0, 1)):
                scores.append(sum(scorer(row[None, :t])[0, -1].log_softmax(0)[row[t]]
                                  for t in range(1, len(row)) if valid[t]))
            return torch.stack(scores).view(-1, 2) @ torch.tensor([1., -1.])
        gap = .8 * (margin(13) - margin(71))
        torch.testing.assert_close(loss, torch.nn.functional.softplus(-gap).mean())

    def test_cached_pairs_skip_reference_across_updates(self):
        topic = load("14_dpo_step")
        ids = torch.tensor([[[1, 2, 0], [1, 0, 2]]])
        mask = torch.tensor([[[False, True, True], [False, True, False]]])
        ref = TinyLM(seed=15)
        cached = topic.cache_reference_scores(ref, ids, mask)
        self.assertFalse(cached.requires_grad)
        self.assertEqual(cached.shape, (1, 2))
        self.assertEqual(len(ref.calls), 1)
        self.assertFalse(ref.calls[0][0])
        results = []
        for scores in (cached.clone(), cached.requires_grad_()):
            actor = TinyLM()
            opt = torch.optim.SGD(actor.parameters(), lr=.2)
            loss = step(actor, opt, ids, mask, ref_scores=scores)
            results.append((loss, actor.head.weight.grad))
        self.assertEqual(len(ref.calls), 1)
        self.assertIsNone(cached.grad)
        torch.testing.assert_close(*results)
