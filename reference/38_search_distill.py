"""38. 搜索、验证与蒸馏 / Search, Verification and Distillation
Tutorial ZH: ../docs/zh/part4-rsi/ch28_rsi_search_distill_evolution.md
Tutorial EN: ../docs/en/part4-rsi/ch28_rsi_search_distill_evolution.md
"""

import torch

from exercises._rollout import generate, score


def sequence_distill_round(actor, optimizer, prompts, verify, generator, *, k, max_new_tokens,
                           attention_mask, train, heldout, evaluate):
    """自回归搜索和筛选式 SFT。 / Autoregressive search followed by verified SFT.
    调用 generate(..., groups=k) 为每道训练题采样，温度 1。用 score 只回放通过验证的回答。
    Use generate at temperature 1 with left-padded prompts [N,P], bool attention_mask [N,P],
    positive k and T=max_new_tokens.
    Call verify(ids, mask) once under no_grad for bool [B,k]. Replay accepted sequences only.
    Mean response-token NLL per draw, then mean over passes per prompt, then over solved prompts.
    Keep duplicates. Skip gradient forward and step on no passes; loss then scalar zero.
    返回脱图字典 / Detached dict ids and mask [B,k,T], accepted [B,k], scalar loss and coverage.
    训练与留出掩码必须非空且互斥。仅对 B 道训练题搜索。独立评估无搜索表现。
    Require disjoint, nonempty bool train and heldout [N]. Search only B training prompts.
    Before and after training, under no_grad call evaluate(actor, heldout_prompts, heldout_mask)
    for scalar unaided Pass@1. Return detached before and after; never use them in training.
    """
    if k < 1 or max_new_tokens < 1:
        raise ValueError("Expected positive budgets")
    if train.shape != (len(prompts),) or heldout.shape != train.shape or (
        train.dtype != torch.bool or heldout.dtype != torch.bool
        or (train & heldout).any() or not train.any() or not heldout.any()
    ):
        raise ValueError("Expected nonempty disjoint splits")
    evaluation = prompts[heldout], attention_mask[heldout]
    prompts, attention_mask = prompts[train], attention_mask[train]
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        before = evaluate(actor, *evaluation).detach().clone()
        ids, mask, _ = generate(actor, prompts, attention_mask, max_new_tokens,
                                1., generator, k)
        accepted = verify(ids, mask)
        if accepted.dtype != torch.bool or accepted.shape != ids.shape[:2]:
            raise ValueError("Expected boolean verification [B,k]")
    counts = accepted.sum(1)
    solved = counts > 0
    loss = torch.tensor(0.)
    if solved.any():
        rows = accepted.nonzero()[:, 0]
        attn = attention_mask[rows]
        valid = mask[accepted]
        logp = score(actor, prompts[rows], attn, ids[accepted], valid, 1.)
        nll = -logp.sum(1) / valid.sum(1)
        loss = (nll / counts[rows]).sum() / solved.sum()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        after = evaluate(actor, *evaluation).detach()
    return dict(before=before, after=after, ids=ids, mask=mask, accepted=accepted, loss=loss.detach(),
                coverage=solved.float().mean())
