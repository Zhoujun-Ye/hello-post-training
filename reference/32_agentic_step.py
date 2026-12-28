"""32. 多轮 REINFORCE 更新 / Multi-Turn REINFORCE Update

Tutorial ZH: [第 19 章](../docs/zh/part3-agentic-rl/ch19_agentic_environments.md)
Tutorial EN: [Chapter 19](../docs/en/part3-agentic-rl/ch19_agentic_environments.md)

概览 / Overview
独立完成一条轨迹的采样与训练，不导入其他练习。
Collect and train on one episode in a standalone implementation. Do not import other exercises.

测试 / Test
    POSTTRAINLAB_TARGET=exercises bash run-test 32
    POSTTRAINLAB_TARGET=reference bash run-test 32
"""

import torch
import torch.nn.functional as F


def agentic_step(actor, optimizer, env, generator, *, max_turns, gamma=1.):
    """在给定 CPU 环境中执行一次 REINFORCE 更新。 / Run one REINFORCE episode on CPU.

    公式与步骤 / Formula & Steps:
        无梯度采样：重置一次取得初始观测 ID，每轮输入完整交替历史，从末位分布抽一个动作。
        Collect without gradients. Reset once for an observation ID. Feed the full alternating
        history each turn and sample via torch.multinomial(probs, 1, generator=generator).
        env.step(int_action) -> (observation_id, reward, terminated, truncated).
        保留末次观测。固定整段历史，用一次可导的教师强制前向计算动作分数，不重新采样。
        观测只作为后续动作的上下文，不作为训练目标。
        Keep the final observation. Teacher-force the fixed sequence in one differentiable
        forward. Observations condition later actions but are never prediction targets.
        从后向前算回报，最小化负加权和；反传前清空梯度，优化器只执行一次。
        G_t = reward_t + gamma * G_(t+1); minimize -sum_t G_t log p(action_t | history_t).
        Clear gradients before backward and step the optimizer once.

    参数与形状 / Args & Shapes:
        actor 是确定性因果模型，optimizer 更新其参数；env 提供观测，generator 控制采样。
        Causal actor: IDs [1,L] -> logits [1,L,V], dropout disabled. max_turns is the action
        budget; gamma is the scalar discount (default 1).

    返回 / Returns:
        实际执行 K 轮，返回脱离计算图的历史、回报和更新前损失。
        Detached tuple for K turns: history [1,2K+1], returns [K], scalar pre-step loss.

    约束与边界 / Rules & Edge Cases:
        max_turns < 1 抛出 ValueError。任一标志或预算耗尽即停。动作 0 不是 EOS，截断也用零自举。
        Raise ValueError for max_turns < 1. Stop on either flag or after max_turns actions,
        whichever comes first. Action 0 is ordinary, not EOS. Bootstrap with zero even at truncation.
        即使输出为半精度，概率、分数和损失也用单精度。
        Compute probabilities, scores and loss in float32 even for fp16/bf16 logits.

    提示 / Hint:
        观测位置预测下一动作。 / In the shifted sequence, position 2t predicts action 2t+1.
    """
    if max_turns < 1:
        raise ValueError("Expected a positive turn budget")
    history = torch.tensor([[env.reset()]])
    rewards = []
    with torch.no_grad():
        for _ in range(max_turns):
            probs = actor(history)[:, -1].float().softmax(-1)
            action = torch.multinomial(probs, 1, generator=generator).item()
            obs, reward, done, truncated = env.step(action)
            history = torch.cat((history, torch.tensor([[action, obs]])), dim=1)
            rewards.append(reward)
            if done or truncated:
                break
    optimizer.zero_grad(set_to_none=True)
    # Even positions predict the following odd-position action IDs.
    logits = actor(history[:, :-1])[0, ::2].float()
    logp = logits.log_softmax(-1).gather(1, history[0, 1::2, None]).squeeze(1)
    returns = logp.new_empty(len(rewards))
    # This episode estimator uses zero bootstrap even at a time limit.
    future = 0.
    for i in reversed(range(len(rewards))):
        future = rewards[i] + gamma * future
        returns[i] = future
    loss = -(logp * returns).sum()
    loss.backward()
    optimizer.step()
    return history, returns, loss.detach()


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
