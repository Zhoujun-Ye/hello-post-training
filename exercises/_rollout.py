"""练习与参考答案共用的工具，无需实现。 / Ready-to-use helpers, not an exercise."""

import torch
import torch.nn.functional as F


def check_prompts(prompts, attention):
    if prompts.ndim != 2 or not prompts.size(1):
        raise ValueError("Expected nonempty prompts [B,P]")
    if attention is None or attention.shape != prompts.shape or attention.dtype != torch.bool:
        raise ValueError("Expected boolean attention_mask matching prompts")
    if not attention[:, -1].all() or (attention[:, :-1] & ~attention[:, 1:]).any():
        raise ValueError("Use left padding and at least one prompt token")


@torch.no_grad()
def generate(model, prompts, attention, horizon, temperature, generator, groups=None):
    """无梯度采样，返回回答、有效位和旧对数概率。 / Sample without gradients.

    Pass left-padded prompts and a boolean attention mask [B,P]. Returns
    (ids, mask, old_log_probs) of shape [B,T] or [B,groups,T] for T=horizon.
    EOS 0 counts as valid; subsequent padding is masked and zeroed.
    """
    check_prompts(prompts, attention)
    batch, width = prompts.shape
    if groups is not None:
        prompts = prompts.repeat_interleave(groups, 0)
        attention = attention.repeat_interleave(groups, 0)
    seq = F.pad(prompts, (0, horizon))
    ids = seq[:, width:]
    mask = torch.zeros_like(ids, dtype=torch.bool)
    old = torch.zeros_like(ids, dtype=torch.float32)
    active = torch.arange(len(seq), device=seq.device)
    for t in range(horizon):
        if not active.numel():
            break
        attn = torch.cat((attention[active], mask[active, :t]), 1)
        if t == 0:
            logits, cache = model.prefill(prompts, attn)
        else:
            logits, cache = model.decode(ids[active, t-1:t], attn, cache)
        logp = (logits.float() / temperature).log_softmax(-1)
        draw = torch.multinomial(logp.exp(), 1, generator=generator)
        ids[active, t] = draw[:, 0]
        mask[active, t] = True
        old[active, t] = logp.gather(1, draw)[:, 0]
        # Cache rows are local to this step, not original batch indices.
        live = draw[:, 0] != 0
        active = active[live]
        if t + 1 < horizon and active.numel() and len(active) < len(live):
            cache = model.select_cache(cache, live.nonzero().flatten())
    if groups is None:
        return ids, mask, old
    return tuple(x.reshape(batch, groups, horizon) for x in (ids, mask, old))


def replay(model, prompts, attention, ids, mask, *, final=False):
    """对齐回答位置，保留梯度。 / Return raw model outputs aligned to responses.

    Groups flatten into the batch dimension. Use final=True for T+1 critic
    values, including the value after the last token, instead of T outputs.
    """
    width = prompts.size(1)
    if ids.ndim == 3:
        prompts = prompts.repeat_interleave(ids.size(1), 0)
        attention = attention.repeat_interleave(ids.size(1), 0)
    seq = torch.cat((prompts, ids.reshape(len(prompts), -1)), 1)
    end = None if final else -1
    attention = torch.cat((attention, mask.reshape(len(prompts), -1)), 1)[:, :end]
    return model(seq[:, :end], attention_mask=attention)[:, width-1:].float()


def score(model, prompts, attention, ids, mask, temperature):
    """回放固定回答，返回逐词元对数概率。 / Rescore selected tokens at temperature.

    Output matches ids, with zeros outside mask. Use torch.no_grad() for
    frozen scores; by default gradients flow through the model.
    """
    logits = replay(model, prompts, attention, ids, mask) / temperature
    logits = logits.masked_fill(~mask.reshape(*logits.shape[:2], 1), 0)
    selected = logits.log_softmax(-1).gather(-1, ids.reshape(*logits.shape[:2], 1))
    return selected.reshape_as(ids).masked_fill(~mask, 0)


def optimize(optimizer, numerator, mass, epochs, mini, micro, shuffle, generator):
    """按提示分批并累积梯度。 / Run updates and return detached epoch losses.

    numerator(ix) returns a differentiable scalar sum for prompt indices ix.
    mass[i] is prompt i's contribution to the denominator. Each mini-batch
    takes one step, dividing all micro-batch sums by the same mini-batch mass.
    Each epoch reports the sum of pre-step numerators divided by total mass.
    """
    if any(not isinstance(x, int) or x < 1 for x in (mini, micro)):
        raise ValueError("Expected positive batch sizes")
    if not len(mass):
        return mass.new_empty(0, dtype=torch.float32)
    history = []
    for _ in range(epochs):
        order = (torch.randperm(len(mass), generator=generator, device=mass.device)
                 if shuffle else torch.arange(len(mass), device=mass.device))
        total = mass.new_zeros((), dtype=torch.float32)
        for rows in order.split(mini):
            optimizer.zero_grad(set_to_none=True)
            denom = mass[rows].sum()
            for ix in rows.split(micro):
                loss_sum = numerator(ix)
                (loss_sum / denom).backward()
                total += loss_sum.detach()
            optimizer.step()
        history.append(total / mass.sum())
    return torch.stack(history)
