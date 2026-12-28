import torch
from _causal import TokenLM

from _causal import TinyLM, check_generation, check_replay


class RolloutChecks:
    @property
    def loss_key(self):
        return "loss" if self.algorithm in ("grpo", "rloo", "reinforce_pp") else "losses"

    def setUp(self):
        self.actor = TokenLM(3, 3)
        self.actor.weight.data.zero_()
        self.ref = TokenLM(3, 3)
        self.ref.weight.data.zero_()
        self.opt = torch.optim.SGD(self.actor.parameters(), lr=.9)
        self.scores = torch.tensor([[1., 3., 2.], [4., 4., 4.]], requires_grad=True)
        self.prompts = torch.tensor([[1, 2], [2, 1]])

    def batch_options(self, options):
        options.setdefault("attention_mask", torch.ones_like(self.prompts, dtype=torch.bool))
        if self.algorithm not in ("reinforce", "rloo"):
            options.setdefault("mini_batch_size", len(self.prompts))
            options.setdefault("micro_batch_size", len(self.prompts))

    def run_batch(self, **kwargs):
        calls = []

        def verify(ids, mask):
            calls.append((ids.clone(), mask.clone()))
            return self.scores

        extra = [self.ref] if self.algorithm == 'reinforce_pp' else []
        self.batch_options(kwargs)
        result = self.update(self.actor, *extra, self.opt, self.prompts, verify,
                             torch.Generator().manual_seed(42), group_size=3,
                             max_new_tokens=3, **kwargs)
        self.assertEqual(len(calls), 1)
        for key, value in zip(('ids', 'mask'), calls[0]):
            if "reserve" not in kwargs:
                torch.testing.assert_close(result[key], value)
        self.assertFalse(any(t.requires_grad for t in result.values()))
        self.assertIsNone(self.scores.grad)
        self.assertTrue(all(p.grad is None for p in self.ref.parameters()))
        return result

    def test_rollout_credit_and_sgd(self):
        # Build an independent scalar-per-trajectory oracle.
        algo = self.algorithm
        gen = torch.Generator().manual_seed(42)
        ids = torch.zeros(6, 3, dtype=torch.long)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        alive = torch.ones(6, dtype=torch.bool)
        for t in range(3):
            if not alive.any():
                break
            mask[:, t] = alive
            probs = torch.full((int(alive.sum()), 3), 1/3)
            ids[alive, t] = torch.multinomial(probs, 1, generator=gen).squeeze(1)
            alive = ids[:, t].ne(0)
        ids, mask = ids.view(2, 3, 3), mask.view(2, 3, 3)
        scores = self.scores.detach()
        credit = scores - scores.mean(1, keepdim=True)
        if algo == 'reinforce':
            credit = scores
        elif algo == 'rloo':
            credit = credit * 1.5
        elif algo != 'dr_grpo':
            credit = credit / (scores.std(1, correction=0, keepdim=True) + 1e-6)
        credit = credit.unsqueeze(-1).expand_as(ids).clone()
        if algo == 'reinforce_pp':
            self.ref.weight.data[:, 0] = torch.tensor(2.).log()
            ref_probs = torch.tensor([.5, .25, .25])
            for b, g, t in mask.nonzero().tolist():
                future = ids[b, g, t:mask[b, g].sum()]
                credit[b, g, t] = scores[b, g] + .1 * (3 * ref_probs[future]).log().sum()
            valid = credit[mask]
            credit = (credit - valid.mean()) / (valid.std(correction=0) + 1e-6)
        credit[~mask] = 0
        self.actor.weight.grad = torch.ones_like(self.actor.weight)
        result = self.run_batch()
        torch.testing.assert_close(result['ids'], ids)
        torch.testing.assert_close(result['mask'], mask)
        torch.testing.assert_close(result['advantages'], credit)
        torch.testing.assert_close(result['old_log_probs'], -torch.tensor(3.).log() * mask)

        weight = torch.zeros(3, 3, requires_grad=True)
        epochs = 1 if algo in ('reinforce', 'rloo') else 2
        self.assertEqual(result[self.loss_key].shape, () if self.loss_key == "loss" else (epochs,))
        for epoch in range(epochs):
            lp = weight.log_softmax(1)
            loss = 0.
            for b in range(2):
                for g in range(3):
                    size = int(mask[b, g].sum())
                    actions = ids[b, g, :size]
                    states = torch.cat((self.prompts[b, -1:], actions[:-1]))
                    logp = lp[states, actions]
                    adv = credit[b, g, :size]
                    ratio = 3 * logp.exp()
                    if algo in ('reinforce', 'rloo'):
                        loss -= (adv * logp).sum() / 6
                    elif algo == 'cispo':
                        loss -= (adv * logp * ratio.detach().clamp_max(1.2)).sum() / mask.sum()
                    else:
                        if algo == 'gspo':
                            ratio = ratio.prod().pow(1 / size)
                        low, high = {'dapo': (.8, 1.28), 'gspo': (.9997, 1.0004)}.get(algo, (.8, 1.2))
                        gain = torch.minimum(adv * ratio, adv * ratio.clamp(low, high))
                        denom = {'dr_grpo': 18, 'dapo': mask[0].sum()}.get(algo, 6 * size)
                        loss -= gain.sum() / denom
            if self.loss_key == "loss":
                if epoch == epochs - 1:
                    torch.testing.assert_close(result["loss"], loss.detach())
            else:
                torch.testing.assert_close(result["losses"][epoch], loss.detach())
            weight = weight - .9 * torch.autograd.grad(loss, weight)[0]
        torch.testing.assert_close(self.actor.weight, weight)

    def test_autoregressive_prefix_and_eos(self):
        self.actor.weight.data[2, 1] = 100
        self.actor.weight.data[1, 0] = 100
        sizes = []
        def record(_, inputs):
            if not torch.is_grad_enabled():
                sizes.append(len(inputs[0]))
        self.actor.register_forward_pre_hook(record)
        result = self.run_batch()
        self.assertEqual(sizes, [6, 3])
        self.assertFalse(result['ids'][~result['mask']].any())
        self.assertEqual(result['ids'][0, :, :2].tolist(), [[1, 0]] * 3)
        self.assertEqual(result['mask'].sum(-1).tolist(), [[2]*3, [1]*3])

    def test_reject_invalid_counts_before_sampling(self):
        extra = [self.ref] if self.algorithm == 'reinforce_pp' else []
        minimum = 1 if self.algorithm in ("reinforce", "reinforce_pp") else 2
        options = [dict(group_size=minimum-1, max_new_tokens=2), dict(group_size=2, max_new_tokens=0),
                   dict(group_size=2, max_new_tokens=1, temperature=0.)]
        if self.algorithm not in ('reinforce', 'rloo'):
            options.append(dict(group_size=2, max_new_tokens=1, epochs=0))
        for kwargs in options:
            with self.assertRaises(ValueError):
                self.batch_options(kwargs)
                self.update(self.actor, *extra, self.opt, self.prompts, self.fail,
                            torch.Generator(), **kwargs)

    def test_teacher_forced_updates_on_sampled_context(self):
        self.actor = TinyLM()
        self.ref = TinyLM(seed=17)
        self.opt = torch.optim.AdamW(self.actor.parameters(), lr=.01)
        batch = self.run_batch()
        epochs = 1 if self.algorithm in ('reinforce', 'rloo') else 2
        seq = check_generation(self, self.actor, self.prompts.repeat_interleave(3, 0),
                               batch['ids'], epochs, batch['old_log_probs'], batch['mask'],
                               replay_rows=slice(0, 3) if self.algorithm == "dapo" else None)
        if self.algorithm == 'reinforce_pp':
            check_replay(self, self.ref, seq, 1, frozen=True)

    def test_temperature_and_low_precision(self):
        # Scaling raw logits and temperature together preserves the policy.
        base = torch.tensor([[0., 1., -1.], [.25, 0., .5], [-1., .25, 0.]])
        results = []
        for scale in (1., .5):
            self.actor = TokenLM.from_pretrained((base * scale).bfloat16(), freeze=False)
            self.ref = TokenLM.from_pretrained((base.flip(1) * scale).bfloat16())
            self.opt = torch.optim.SGD(self.actor.parameters(), lr=0.)
            result = self.run_batch(temperature=scale)
            self.assertEqual(result["old_log_probs"].dtype, torch.float32)
            self.assertEqual(result[self.loss_key].dtype, torch.float32)
            results.append((result, self.actor.weight.grad.float() * scale))
        for key in ("ids", "old_log_probs", "advantages", self.loss_key):
            torch.testing.assert_close(results[0][0][key], results[1][0][key])
        torch.testing.assert_close(results[0][1], results[1][1])

    def test_bad_verifier_cannot_corrupt_optimizer(self):
        self.scores = self.scores.detach().clone()
        self.scores[0, 1] = float("nan")
        self.opt = torch.optim.AdamW(self.actor.parameters())
        with self.assertRaises(ValueError):
            self.run_batch()
        self.assertFalse(self.opt.state)

    def test_optimizer_step_count_and_loss_output(self):
        fixed = self.algorithm in ("reinforce", "rloo")
        steps = []
        self.opt.register_step_post_hook(lambda *_: steps.append(1))
        result = self.run_batch(**({} if fixed else {"epochs": 3}))
        self.assertEqual(len(steps), 1 if fixed else 3)
        if self.loss_key == "loss":
            self.assertNotIn("losses", result)
            self.assertEqual(result["loss"].shape, ())
            self.assertFalse(result["loss"].requires_grad)
        else:
            self.assertEqual(result["losses"].shape, (len(steps),))

    def test_left_padding_and_cache_compaction(self):
        from _causal import CachedLM

        self.actor, self.ref = CachedLM(), CachedLM()
        self.opt = torch.optim.SGD(self.actor.parameters(), lr=.1)
        self.prompts = torch.tensor([[2, 1], [1, 2]])
        attention = torch.tensor([[False, True], [True, True]])
        result = self.run_batch(attention_mask=attention)
        calls = self.actor.calls
        self.assertEqual([x[0] for x in calls[:3]], ["prefill", "select", "decode"])
        torch.testing.assert_close(calls[0][2], attention.repeat_interleave(3, 0))
        self.assertEqual(calls[1][1].tolist(), [3, 4, 5])
        self.assertEqual(calls[2][1].shape, (3, 1))
        self.assertEqual(result["mask"].sum(-1).tolist(), [[1]*3, [2]*3])
        expected = torch.cat((attention.repeat_interleave(3, 0), result["mask"].flatten(0, 1)), 1)
        if self.algorithm == "dapo":
            expected = expected[:3]
        torch.testing.assert_close(calls[-1][2], expected[:, :calls[-1][1].size(1)])


class MultiEpochChecks(RolloutChecks):
    def test_micro_batches_preserve_objective_and_partial_steps(self):
        self.prompts = torch.tensor([[1, 2], [2, 1], [1, 1]])
        self.scores = torch.tensor([[1., 2., 0.], [2., 1., 1.], [0., 2., 1.]])
        results = []
        for micro in (2, 1):
            self.actor = TokenLM(3, 3)
            self.actor.weight.data.zero_()
            self.opt = torch.optim.SGD(self.actor.parameters(), lr=.1)
            steps, sizes = [], []

            def record(_, inputs):
                if torch.is_grad_enabled():
                    sizes.append(len(inputs[0]))

            self.actor.register_forward_pre_hook(record)
            self.opt.register_step_post_hook(lambda *_: steps.append(1))
            result = self.run_batch(epochs=2, mini_batch_size=2, micro_batch_size=micro, shuffle=True)
            self.assertEqual(len(steps), 4)
            self.assertEqual(sizes, [6, 3]*2 if micro == 2 else [3]*6)
            results.append((self.actor.weight.detach(), result[self.loss_key]))
        torch.testing.assert_close(results[0], results[1])
