import unittest

import torch

from _target import load

topic = load("38_search_distill")


class SearchDistillTests(unittest.TestCase):
    def test_only_solved_prompts_enter_gradient_forward(self):
        features = torch.tensor([[1.], [2.], [3.]])
        train = torch.tensor([True, False, True])
        verifier = torch.tensor([[False, False], [True, True], [True, True]])
        batches = []
        def record(_, inputs):
            if torch.is_grad_enabled():
                batches.append(inputs[0].clone())
        self.policy.register_forward_pre_hook(record)
        result = topic.search_distill_round(self.policy, self.opt, features, verifier, ~verifier,
                                            train, ~train, 4, torch.Generator().manual_seed(42))
        self.assertEqual(len(batches), 1)
        torch.testing.assert_close(batches[0], features[2:])
        self.assertEqual(result["coverage"].item(), .5)
        self.assertEqual(result["accepted"].tolist(), [[False]*4, [True]*4])

    def test_prompt_balanced_imitation(self):
        logits = torch.zeros(3, 2, requires_grad=True)
        ids = torch.tensor([[0, 0, 1], [1, 0, 0], [1, 1, 1]])
        accepted = torch.tensor([[1, 1, 1], [1, 0, 0], [0, 0, 0]], dtype=torch.bool)
        loss = topic.verified_loss(logits, ids, accepted)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.tensor([[-1/12, 1/12], [.25, -.25], [0., 0.]]))
        zero = topic.verified_loss(logits, ids, torch.zeros_like(accepted))
        self.assertEqual(zero.item(), 0.)
        torch.testing.assert_close(torch.autograd.grad(zero, logits)[0], torch.zeros_like(logits))

    def setUp(self):
        self.policy = torch.nn.Linear(1, 2, bias=False)
        torch.nn.init.zeros_(self.policy.weight)
        self.opt = torch.optim.SGD(self.policy.parameters(), lr=.5, weight_decay=.1)
        self.train = torch.tensor([True, False])
        self.truth = torch.tensor([[False, True], [False, True]])

    def run_round(self, verifier, heldout):
        return topic.search_distill_round(self.policy, self.opt, torch.tensor([[1.], [2.]]),
                                          verifier, self.truth, self.train, heldout, 16,
                                          torch.Generator().manual_seed(42))

    def test_search_can_improve_proxy_and_hurt_true_accuracy(self):
        result = self.run_round(~self.truth, ~self.train)
        self.assertEqual(result["candidates"].shape, (1, 16))
        self.assertEqual(result["coverage"].item(), 1.)
        torch.testing.assert_close(result["accepted"], result["candidates"] == 0)
        self.assertEqual(result["before"].item(), .5)
        torch.testing.assert_close(result["after"], torch.sigmoid(torch.tensor(-1.)))
        self.assertTrue(all(not v.requires_grad for v in result.values()))

    def test_no_train_passes_skip_weight_decay_and_ignore_eval_verifier(self):
        with torch.no_grad():
            self.policy.weight[1, 0] = .5
        initial = self.policy.weight.detach().clone()
        result = self.run_round(torch.tensor([[False, False], [True, True]]), ~self.train)
        torch.testing.assert_close(self.policy.weight, initial)
        self.assertEqual(result["coverage"].item(), 0.)
        self.assertEqual(result["loss"].item(), 0.)
        torch.testing.assert_close(result["before"], result["after"])

    def test_split_leakage_rejected(self):
        with self.assertRaises(ValueError):
            self.run_round(self.truth, self.train)

    def test_verified_search_improves_single_draw_on_heldout_feature(self):
        result = self.run_round(self.truth, ~self.train)
        torch.testing.assert_close(result["after"], torch.sigmoid(torch.tensor(1.)))
        self.assertGreater(result["after"], result["before"])
        self.assertLess(result["after"], result["coverage"])

    def test_search_and_evaluation_do_not_build_training_graphs(self):
        modes = []
        self.policy.register_forward_pre_hook(lambda *_: modes.append(torch.is_grad_enabled()))
        self.run_round(self.truth, ~self.train)
        self.assertEqual(modes, [False, False, True, False])
        modes.clear()
        self.run_round(torch.zeros_like(self.truth), ~self.train)
        self.assertEqual(modes, [False, False, False])

    def test_sequence_search_filters_before_causal_imitation(self):
        actor = torch.nn.Embedding(3, 3)
        actor.weight.data.zero_()
        opt = torch.optim.SGD(actor.parameters(), lr=.1)
        calls = []

        def record(_, inputs):
            if torch.is_grad_enabled():
                calls.append(inputs[0].clone())

        actor.register_forward_pre_hook(record)
        flags = torch.tensor([[True, True], [False, False], [False, True]])

        def run():
            return topic.sequence_distill_round(actor, opt, torch.tensor([[1], [0], [2]]),
                                                lambda *_: flags, torch.Generator().manual_seed(42),
                                                k=2, max_new_tokens=4)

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
