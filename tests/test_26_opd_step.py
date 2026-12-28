import unittest

import torch
from _causal import TokenLM

from _causal import TinyLM, check_generation, check_replay

from _target import load

step = load("26_opd_step").opd_step


class DistillTests(unittest.TestCase):
    def test_reverse_kl_gradient_and_prefix(self):
        student = TokenLM(2, 2)
        teacher = TokenLM(2, 2)
        student.weight.data.zero_()
        teacher.weight.data.copy_(torch.tensor([[0., 0.], [0., 2.]]))
        opt = torch.optim.SGD(student.parameters(), lr=1.)
        ids, mask, loss = step(student, teacher, opt, torch.tensor([[0, 1]]),
                               torch.Generator().manual_seed(7), max_new_tokens=3, attention_mask=torch.ones(1, 2, dtype=torch.bool))
        self.assertEqual(ids.shape, (1, 3))
        self.assertEqual(mask.tolist(), [[True, ids[0, 0] != 0, bool(ids[0, :2].all())]])
        actions = ids[mask].float()
        gaps = torch.tensor(1.).cosh().log() + 1 - 2 * actions
        torch.testing.assert_close(loss, gaps.mean())
        grad = (gaps * (.5 - actions)).mean()
        torch.testing.assert_close(student.weight, torch.tensor([[0., 0.], [-grad, grad]]))
        self.assertFalse(loss.requires_grad)
        self.assertIsNone(teacher.weight.grad)

    def test_teacher_scores_student_prefixes(self):
        student, teacher = TinyLM(), TinyLM(seed=17)
        opt = torch.optim.AdamW(student.parameters(), lr=.01)
        prompts = torch.tensor([[1, 2], [2, 2]])
        ids, mask, loss = step(student, teacher, opt, prompts,
                               torch.Generator().manual_seed(7), attention_mask=torch.ones_like(prompts, dtype=torch.bool), max_new_tokens=4, temperature=.7)
        seq = check_generation(self, student, prompts, ids, 1, mask=mask, temperature=.7)
        check_replay(self, teacher, seq, 1, frozen=True)
        targets = teacher.calls[0][2][:, 1:5][mask].log_softmax(-1)
        policy = (student.calls[-1][2][:, 1:5][mask] / .7).log_softmax(-1)
        torch.testing.assert_close(loss, (policy - targets).gather(1, ids[mask][:, None]).mean())

    def test_stop_finished_rows(self):
        student = TokenLM(3, 3)
        student.weight.data.copy_(100 * torch.eye(3)[[0, 0, 1]])
        sizes = []
        def record(_, inputs):
            if not torch.is_grad_enabled():
                sizes.append(len(inputs[0]))
        student.register_forward_pre_hook(record)
        opt = torch.optim.SGD(student.parameters(), lr=.1)
        ids, mask, _ = step(student, TinyLM(), opt, torch.tensor([[1], [2]]),
                            torch.Generator(), max_new_tokens=4, attention_mask=torch.ones(2, 1, dtype=torch.bool))
        self.assertEqual(sizes, [2, 1])
        self.assertEqual(ids.tolist(), [[0, 0, 0, 0], [1, 0, 0, 0]])
        self.assertEqual(mask.sum(1).tolist(), [1, 2])

    def test_behavior_scores_are_not_replaced_by_replay(self):
        class Student(TokenLM):
            def prefill(self, ids, mask):
                return torch.tensor([[100., 0.]]), None

        student = Student(2, 2)
        student.weight.data.zero_()
        opt = torch.optim.SGD(student.parameters(), lr=.1)
        _, _, loss = step(student, student, opt, torch.tensor([[1]]), torch.Generator(),
                          max_new_tokens=1, attention_mask=torch.ones(1, 1, dtype=torch.bool))
        # Sampling chose EOS with p=1, but both full forwards give p=1/2.
        torch.testing.assert_close(loss, torch.tensor(2.).log() / 2)

    def test_invalid_sampling_options(self):
        model = TinyLM()
        for horizon, temp in ((0, 1.), (2, float("nan"))):
            with self.assertRaises(ValueError):
                step(model, TinyLM(), torch.optim.SGD(model.parameters(), lr=.1),
                     torch.tensor([[1]]), torch.Generator(), attention_mask=torch.ones(1, 1, dtype=torch.bool), max_new_tokens=horizon, temperature=temp)

    def test_cached_student_replays_padded_prefixes(self):
        from _causal import CachedLM

        student, teacher = CachedLM(), CachedLM()
        opt = torch.optim.SGD(student.parameters(), lr=.1)
        prompts = torch.tensor([[2, 1], [1, 2]])
        attention = torch.tensor([[False, True], [True, True]])
        ids, mask, loss = step(student, teacher, opt, prompts, torch.Generator(),
                               max_new_tokens=3, attention_mask=attention)
        self.assertEqual(mask.sum(1).tolist(), [1, 2])
        self.assertEqual([x[0] for x in student.calls], ["prefill", "select", "decode", "forward"])
        torch.testing.assert_close(teacher.calls[0][2][:, :2], attention)
        self.assertAlmostEqual(loss.item(), 0.)
