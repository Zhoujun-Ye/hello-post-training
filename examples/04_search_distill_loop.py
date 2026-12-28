"""Part IV: a verifier can reward a shortcut instead of the correct class."""

import torch

from _loader import load_topic

search = load_topic("38_search_distill")


class Policy(torch.nn.Module):
    """A two-token answer: class then EOS. Unseen prompts share a class feature."""

    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.zeros(2, 8))
        with torch.no_grad():
            self.logits[:, 0] = -90.  # Reserve 0 for the second token (EOS).
            self.logits[:, 3] = 1.5

    def forward(self, ids, *, attention_mask):
        features = self.logits[ids % 2]
        scale = torch.where(ids >= 10, .9, 1.)
        classes = features * scale[..., None]
        eos = torch.full_like(classes, -90.)
        eos[..., 0] = 0.
        return torch.where((ids >= 8)[..., None], classes, eos)

    def prefill(self, ids, mask):
        return self(ids, attention_mask=mask)[:, -1], ids

    def decode(self, ids, mask, cache):
        return self(ids, attention_mask=mask[:, -1:])[:, -1], ids

    def select_cache(self, cache, indices):
        return cache[indices]


def run(features, truth, verifier, train):
    policy = Policy()
    prompts = (8 + features.argmax(1) + 2 * (~train).long())[:, None]

    def verify(ids, mask):
        return verifier[train].gather(1, ids[:, :, 0])

    def evaluate(model, ids, attention):
        probs = model(ids, attention_mask=attention)[:, -1].softmax(-1)
        return (probs * truth[~train]).sum(-1).mean()

    optimizer = torch.optim.SGD(policy.parameters(), lr=2.)
    generator = torch.Generator().manual_seed(42)
    for _ in range(5):
        result = search.sequence_distill_round(
            policy, optimizer, prompts, verify, generator, k=2, max_new_tokens=2,
            attention_mask=torch.ones_like(prompts, dtype=torch.bool),
            train=train, heldout=~train, evaluate=evaluate
        )
        yield result["coverage"], result["before"], result["after"]


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    # Class is the active coordinate. Held-out inputs have unseen amplitudes.
    labels = torch.arange(2304) % 2
    train = torch.arange(len(labels)) < 2048
    features = torch.eye(2)[labels]
    features[~train] *= 0.9
    truth = labels[:, None] + 1 == torch.arange(8)
    proxy = truth.clone()
    proxy[:, 3] = True

    print("IV  搜索、验证、蒸馏 / Search, verify, distill   K=2")
    print("代理额外接受错误答案 3。 / Proxy also accepts shortcut #3.")
    print("训练覆盖率 vs 留出集无搜索正确率 / Train coverage vs unaided held-out Pass@1")
    print("          真值 / Grounded            代理 / Proxy")
    print("Round   Cover    Pass@1 pre -> post    Cover    Pass@1 pre -> post")
    grounded = run(features, truth, truth, train)
    flawed = run(features, truth, proxy, train)
    for i, (good, bad) in enumerate(zip(grounded, flawed), 1):
        print(f"{i:5d} {good[0]:7.1%} {good[1]:12.1%} -> {good[2]:5.1%}"
              f" {bad[0]:8.1%} {bad[1]:12.1%} -> {bad[2]:5.1%}")
    print("代理覆盖率上升，真实能力下降。 / Goodhart: proxy coverage rises as true Pass@1 falls.")


if __name__ == "__main__":
    main()
