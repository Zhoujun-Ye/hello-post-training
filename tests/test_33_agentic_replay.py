import unittest

import torch

from _target import load

topic = load("33_agentic_replay")


class ReplayTests(unittest.TestCase):
    def test_verified_recovery_keeps_actions_on_both_sides_of_an_observation(self):
        logs = torch.tensor([[-1., -999., -3.], [-8., -9., -10.], [-4., -9., -9.]], requires_grad=True)
        mask = torch.tensor([[True, False, True], [True, True, True], [True, False, False]])
        loss = topic.rft_loss(logs, mask, torch.tensor([True, False, True]))
        torch.testing.assert_close(loss, torch.tensor(3.))
        loss.backward()
        torch.testing.assert_close(logs.grad, torch.tensor([[-.25, 0., -.25], [0., 0., 0.], [-.5, 0., 0.]]))

    def test_replay_adds_to_online_loss_without_changing_online_gradient(self):
        online = torch.tensor(.75, requires_grad=True)
        replay = torch.tensor([[-3.]], requires_grad=True)
        loss = topic.hybrid_replay_loss(online, replay, torch.tensor([[True]]), torch.tensor([True]), weight=.5)
        torch.testing.assert_close(loss, torch.tensor(2.25))
        loss.backward()
        torch.testing.assert_close(online.grad, torch.tensor(1.))
        torch.testing.assert_close(replay.grad, torch.tensor([[-.5]]))

    def test_fifo_filters_before_sampling_and_replay(self):
        class Model(torch.nn.Embedding):
            def forward(self, ids, *, attention_mask):
                calls.append(ids.clone())
                return super().forward(ids)

        calls, buffer = [], []
        actor = Model(6, 6)
        actor.weight.data.zero_()
        opt = torch.optim.SGD(actor.parameters(), lr=.2)
        batch = dict(input_ids=torch.tensor([[1, 2, 3], [2, 3, 4], [4, 5, 0]]),
                     action_mask=torch.tensor([[False, True, False]]*3),
                     attention_mask=torch.tensor([[True, True, True]]*2 + [[True, True, False]]))

        def update(flags, capacity):
            return topic.replay_update(actor, opt, buffer, batch, torch.tensor(flags),
                                       torch.Generator(), capacity=capacity, sample_size=1)

        self.assertEqual(update([False]*3, 2).item(), 0.)
        self.assertEqual(calls, [])
        loss = update([True, False, True], 2)
        torch.testing.assert_close(loss, torch.tensor(6.).log())
        self.assertEqual([pair[0].tolist() for pair in buffer], [[1, 2, 3], [4, 5]])
        batch["input_ids"].zero_()
        update([False]*3, 1)
        self.assertEqual(calls[-1].tolist(), [[4]])
        self.assertEqual(len(buffer), 1)
        self.assertTrue(actor.weight.grad[4].any())
