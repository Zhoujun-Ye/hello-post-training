"""Small context-sensitive causal model for training-path checks."""
import torch
from torch import nn


class TokenLM(nn.Embedding):
    """Bigram policy: the last token is a sufficient state."""

    def forward(self, ids, *, attention_mask):
        return super().forward(ids)

    def prefill(self, ids, mask):
        return self(ids, attention_mask=mask)[:, -1], ids[:, -1:]

    def decode(self, ids, mask, cache):
        return self(ids, attention_mask=mask[:, -1:])[:, -1], ids

    def select_cache(self, cache, indices):
        return cache[indices]


class TinyLM(nn.Module):
    def __init__(self, outputs=3, seed=13):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.embed = nn.Embedding(3, 6)
            self.rnn = nn.GRU(6, 8, batch_first=True)
            self.head = nn.Linear(8, outputs)
        self.calls = []

    def prefill(self, ids, mask):
        hidden, state = self.rnn(self.embed(ids))
        logits = self.head(hidden)
        self.calls.append((torch.is_grad_enabled(), ids.clone(), logits.detach()))
        return logits[:, -1], (ids, state)

    def decode(self, ids, mask, cache):
        prefix, state = cache
        hidden, state = self.rnn(self.embed(ids), state)
        logits = self.head(hidden)
        prefix = torch.cat((prefix, ids), 1)
        self.calls.append((torch.is_grad_enabled(), prefix.clone(), logits.detach()))
        return logits[:, -1], (prefix, state)

    def select_cache(self, cache, indices):
        return cache[0][indices], cache[1][:, indices]

    def forward(self, ids, *, attention_mask=None):
        hidden, _ = self.rnn(self.embed(ids))
        logits = self.head(hidden)
        self.calls.append((torch.is_grad_enabled(), ids.detach().clone(), logits.detach()))
        return logits


def check_replay(case, model, seq, updates, *, frozen=False):
    # Both full inputs with sliced logits and pre-shifted inputs are valid.
    calls = [ids for grad, ids, _ in model.calls if grad != frozen]
    case.assertEqual(len(calls), updates)
    if frozen:
        case.assertTrue(all(not grad for grad, _, _ in model.calls))
    for ids in calls:
        case.assertIn(ids.size(1), (seq.size(1), seq.size(1) - 1))
        torch.testing.assert_close(ids, seq[:, :ids.size(1)])


def check_generation(case, model, prompts, ids, updates, old=None, mask=None, temperature=1., replay_rows=None):
    response = ids.reshape(prompts.size(0), -1)
    seq = torch.cat((prompts, response), dim=1)
    valid = torch.ones_like(response, dtype=torch.bool)
    valid[:, 1:] = response[:, :-1].ne(0).cumprod(1).bool()
    case.assertFalse(response[~valid].any())
    if mask is not None:
        torch.testing.assert_close(mask, valid.reshape_as(ids))
    expected = torch.zeros_like(response, dtype=torch.float32)
    steps = int(valid.sum(1).max())
    case.assertEqual(len(model.calls), steps + updates)
    for t in range(steps):
        grad, prefix, logits = model.calls[t]
        case.assertFalse(grad, "generation must not build an autograd graph")
        active = valid[:, t]
        torch.testing.assert_close(prefix, seq[active, :prompts.size(1) + t])
        logp = (logits[:, -1] / temperature).log_softmax(-1)
        expected[active, t] = logp.gather(1, response[active, t:t+1]).squeeze(1)
    if old is not None:
        torch.testing.assert_close(old, expected.reshape_as(ids))
    check_replay(case, model, seq if replay_rows is None else seq[replay_rows], updates)
    return seq


class CachedLM(nn.Module):
    """Tiny causal attention with explicit key/value cache and deterministic EOS timing."""
    def __init__(self):
        super().__init__()
        self.table = nn.Parameter(torch.tensor([[0., 0., 0.], [90., 0., 0.], [0., 90., 0.]]))
        self.calls = []

    def attend(self, ids, attention, past=None):
        x = torch.nn.functional.one_hot(ids, 3).float()
        keys, values = x, x @ self.table
        if past is not None:
            keys = torch.cat((past[0], keys), 1)
            values = torch.cat((past[1], values), 1)
        length = keys.size(1)
        causal = torch.ones(length, length, dtype=torch.bool).tril()[-ids.size(1):]
        valid = causal & attention[:, None, :]
        scores = (x @ keys.transpose(1, 2)).masked_fill(~valid, -1e9)
        return x @ self.table + .01 * (scores.softmax(-1) @ values), (keys, values)

    def forward(self, ids, *, attention_mask):
        self.calls.append(("forward", ids.clone(), attention_mask.clone()))
        return self.attend(ids, attention_mask)[0]

    def prefill(self, ids, mask):
        self.calls.append(("prefill", ids.clone(), mask.clone()))
        logits, cache = self.attend(ids, mask)
        return logits[:, -1], cache

    def decode(self, ids, mask, cache):
        self.calls.append(("decode", ids.clone(), mask.clone()))
        logits, cache = self.attend(ids, mask, cache)
        return logits[:, -1], cache

    def select_cache(self, cache, indices):
        self.calls.append(("select", indices.clone()))
        return tuple(t.index_select(0, indices) for t in cache)
