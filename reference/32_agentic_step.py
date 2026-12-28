"""32. 多轮 REINFORCE 更新 / Multi-Turn REINFORCE Update

Tutorial ZH: [第 19 章](../docs/zh/part3-agentic-rl/ch19_agentic_environments.md)
Tutorial EN: [Chapter 19](../docs/en/part3-agentic-rl/ch19_agentic_environments.md)

概览 / Overview
传入第 31 题的采集器，在变长轨迹上训练。
Inject the collector from 31 and train on variable-length episodes.

测试 / Test
    POSTTRAINLAB_TARGET=exercises bash run-test 32
    POSTTRAINLAB_TARGET=reference bash run-test 32
"""

import torch


def agentic_batch_step(actor, optimizer, envs, collect, generator, *,
                       max_turns, max_action_tokens, gamma=1., bootstrap=None):
    """变长多轨迹更新。 / Train on variable-length multi-turn episodes.
    传入 31 的 collect_span_batch 作为 collect。每轮自回归生成至 EOS 0 或动作长度上限。
    Use collect(envs, policy, max_turns) under no_grad. Sample one token at a time via
    multinomial with generator. Include 0 as end of action, not end of episode.
    Only for truncated histories, bootstrap(history_tuple) supplies a scalar continuation
    (default zero). Discount once per turn. Zero padded returns. Reject nonpositive limits.
    按轮广播回报，仅在动作位训练，先按轨迹求和再按批平均。
    Replay once with attention_mask= and causal shift. Minimize the batch mean of
    -sum(action log-prob * turn return). Step once. Return batch, detached [B,K] returns and loss.
    """
    if min(max_turns, max_action_tokens) < 1:
        raise ValueError("Expected positive budgets")

    def policy(history):
        action = []
        for _ in range(max_action_tokens):
            prefix = torch.tensor([history + tuple(action)])
            logits = actor(prefix, attention_mask=torch.ones_like(prefix, dtype=torch.bool))
            token = torch.multinomial(logits[0, -1].float().softmax(-1), 1, generator=generator).item()
            action.append(token)
            if token == 0:
                break
        return tuple(action)

    with torch.no_grad():
        batch = collect(envs, policy, max_turns)
        ids, attention = batch["input_ids"], batch["attention_mask"]
        returns = torch.zeros_like(batch["rewards"])
        carry = returns.new_zeros(len(envs))
        if bootstrap is not None:
            for i in batch["truncated"].nonzero().flatten():
                carry[i] = bootstrap(tuple(ids[i, attention[i]].tolist()))
        for t in reversed(range(returns.size(1))):
            valid = batch["turn_mask"][:, t]
            carry = torch.where(valid, batch["rewards"][:, t] + gamma * carry, carry)
            returns[valid, t] = carry[valid]

    optimizer.zero_grad(set_to_none=True)
    valid = batch["action_mask"][:, 1:]
    logits = actor(ids[:, :-1], attention_mask=attention[:, :-1])[valid].float()
    logp = logits.log_softmax(-1).gather(1, ids[:, 1:][valid].unsqueeze(1)).squeeze(1)
    credit = returns.gather(1, batch["turn_ids"][:, 1:].clamp_min(0))
    loss = -(logp * credit[valid]).sum() / len(envs)
    loss.backward()
    optimizer.step()
    return batch, returns, loss.detach()
