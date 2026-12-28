"""Shared model adapters for the CPU training steps; no algorithm-specific objectives."""

import torch
import torch.nn.functional as F


def check_prompts(prompts, attention):
    if prompts.ndim != 2 or not prompts.size(1):
        raise ValueError("Expected nonempty prompts [B,P]")
    if attention is not None:
        if attention.shape != prompts.shape or attention.dtype != torch.bool:
            raise ValueError("Expected boolean attention_mask matching prompts")
        if not attention[:, -1].all() or (attention[:, :-1] & ~attention[:, 1:]).any():
            raise ValueError("Use left padding and at least one prompt token")


def forward(model, ids, attention):
    if attention is None:
        return model(ids)
    return model(ids, attention_mask=attention)


@torch.no_grad()
def generate(model, prompts, attention, horizon, temperature, generator, use_cache, groups=None):
    check_prompts(prompts, attention)
    batch, width = prompts.shape
    if groups is not None:
        prompts = prompts.repeat_interleave(groups, 0)
        if attention is not None:
            attention = attention.repeat_interleave(groups, 0)
    seq = F.pad(prompts, (0, horizon))
    ids = seq[:, width:]
    mask = torch.zeros_like(ids, dtype=torch.bool)
    old = torch.zeros_like(ids, dtype=torch.float32)
    active = torch.arange(len(seq), device=seq.device)
    for t in range(horizon):
        if not active.numel():
            break
        attn = None if attention is None else torch.cat((attention[active], mask[active, :t]), 1)
        if not use_cache:
            logits = forward(model, seq[active, :width + t], attn)[:, -1]
        elif t == 0:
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
        if use_cache and t + 1 < horizon and active.numel() and len(active) < len(live):
            cache = model.select_cache(cache, live.nonzero().flatten())
    if groups is None:
        return ids, mask, old
    return tuple(x.reshape(batch, groups, horizon) for x in (ids, mask, old))


def replay(model, prompts, attention, ids, mask, *, final=False):
    """Align causal outputs with response tokens; optionally include the next value."""
    width = prompts.size(1)
    if ids.ndim == 3:
        prompts = prompts.repeat_interleave(ids.size(1), 0)
        if attention is not None:
            attention = attention.repeat_interleave(ids.size(1), 0)
    seq = torch.cat((prompts, ids.reshape(len(prompts), -1)), 1)
    end = None if final else -1
    if attention is not None:
        attention = torch.cat((attention, mask.reshape(len(prompts), -1)), 1)[:, :end]
    return forward(model, seq[:, :end], attention)[:, width-1:].float()


def score(model, prompts, attention, ids, mask, temperature):
    logits = replay(model, prompts, attention, ids, mask) / temperature
    logits = logits.masked_fill(~mask.reshape(*logits.shape[:2], 1), 0)
    selected = logits.log_softmax(-1).gather(-1, ids.reshape(*logits.shape[:2], 1))
    return selected.reshape_as(ids).masked_fill(~mask, 0)


def optimize(optimizer, numerator, mass, epochs, mini, micro, shuffle, generator):
    """Accumulate summed losses against one denominator per prompt mini-batch."""
    if any(x is not None and x < 1 for x in (mini, micro)):
        raise ValueError("Expected positive batch sizes")
    if not len(mass):
        return mass.new_empty(0, dtype=torch.float32)
    mini = mini or len(mass)
    history = []
    for _ in range(epochs):
        order = (torch.randperm(len(mass), generator=generator, device=mass.device)
                 if shuffle else torch.arange(len(mass), device=mass.device))
        total = mass.new_zeros((), dtype=torch.float32)
        for rows in order.split(mini):
            optimizer.zero_grad(set_to_none=True)
            denom = mass[rows].sum()
            for ix in rows.split(micro or mini):
                loss_sum = numerator(ix)
                (loss_sum / denom).backward()
                total += loss_sum.detach()
            optimizer.step()
        history.append(total / mass.sum())
    return torch.stack(history)
