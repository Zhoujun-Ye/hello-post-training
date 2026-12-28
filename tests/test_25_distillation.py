import math
import unittest

import torch

from _target import load

topic = load("25_distillation")


class DistillationTests(unittest.TestCase):
    def test_exact_reverse_kl_and_frozen_teacher(self):
        student = torch.tensor([[[math.log(3), 0.], [0., 4.]]], requires_grad=True)
        teacher = torch.zeros_like(student, requires_grad=True)
        loss = topic.opd_reverse_kl(student, teacher, torch.tensor([[True, False]]))
        torch.testing.assert_close(loss, torch.tensor(.13081204))
        loss.backward()
        torch.testing.assert_close(student.grad, torch.tensor([[[.2059898, -.2059898], [0., 0.]]]))
        self.assertIsNone(teacher.grad)

    def test_sampled_reverse_kl_score_gradient(self):
        student = torch.tensor([[[math.log(3), 0.], [0., 4.]]], requires_grad=True)
        teacher = torch.zeros_like(student, requires_grad=True)
        mask = torch.tensor([[True, False]])
        loss = topic.opd_reverse_kl(student, teacher, mask, ids=torch.tensor([[1, 0]]))
        gap = math.log(.25 / .5)
        torch.testing.assert_close(loss, torch.tensor(gap))
        loss.backward()
        expected = torch.tensor([[[-.75, .75], [0., 0.]]]) * gap
        torch.testing.assert_close(student.grad, expected)
        self.assertIsNone(teacher.grad)

    def test_route_before_scoring_and_restore_row_order(self):
        ids = torch.tensor([[9, 1, 3], [9, 1, 3], [7, 4, 2]])
        old = torch.tensor([[-2., torch.nan], [-2., -3.], [-3., -5.]], requires_grad=True)
        mask = torch.tensor([[True, False], [True, True], [True, True]])
        calls = {}

        def scorer(d):
            def score(batch):
                self.assertFalse(torch.is_grad_enabled())
                self.assertNotIn(d, calls)
                calls[d] = batch.tolist()
                return -batch[:, 1:].float() - d
            return score

        teachers = [scorer(d) for d in range(3)]
        out = topic.mopd_token_advantages(old, ids, teachers, torch.tensor([2, 0, 2]), mask)
        self.assertEqual(set(calls), {0, 2})
        self.assertEqual(calls[0], ids[[1]].tolist())
        self.assertCountEqual(calls[2], ids[[0, 2]].tolist())
        torch.testing.assert_close(out, torch.tensor([[-1., 0.], [1., 0.], [-3., 1.]]))
        self.assertFalse(out.requires_grad)

    def test_sampled_opd_gap_is_local_and_frozen(self):
        old = torch.tensor([[-1., -2., -4.]], requires_grad=True)
        teacher = torch.tensor([[-3., -6., -2.]], requires_grad=True)
        out = topic.opd_token_advantages(old, teacher, torch.tensor([[True, False, True]]))
        torch.testing.assert_close(out, torch.tensor([[-2., 0., 2.]]))
        self.assertFalse(out.requires_grad)

    def test_matching_first_action_can_lead_to_future_disagreement(self):
        old = torch.tensor([[-1., torch.nan, -1., -2.]], requires_grad=True)
        teacher = torch.tensor([[-1., torch.nan, -4., -1.]], requires_grad=True)
        mask = torch.tensor([[True, False, True, True]])
        local = topic.opd_token_advantages(old, teacher, mask)
        sequence = topic.opd_sequence_advantages(old, teacher, mask)
        torch.testing.assert_close(local, torch.tensor([[0., 0., -3., 1.]]))
        torch.testing.assert_close(sequence, torch.tensor([[-2., 0., -2., 1.]]))
        self.assertFalse(sequence.requires_grad)

    def test_hybrid_can_distinguish_two_failed_answers(self):
        outcome = torch.zeros(2, requires_grad=True)
        local = torch.tensor([[1., torch.nan], [-2., 1.]], requires_grad=True)
        mask = torch.tensor([[True, False], [True, True]])
        hybrid = topic.hybrid_advantages(outcome, local, mask, .5)
        self.assertFalse(hybrid.requires_grad)
        torch.testing.assert_close(hybrid, torch.tensor([[.5, 0.], [-1., .5]]))
        torch.testing.assert_close(topic.hybrid_advantages(outcome+1, local, mask, .5), hybrid + mask)
