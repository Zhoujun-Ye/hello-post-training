"""4. 一次策略梯度更新 / One REINFORCE Step

教程 / Tutorial:
    中文: docs/zh/part1-foundations/ch03_policy_gradient_baselines.md
    English: docs/en/part1-foundations/ch03_policy_gradient_baselines.md

背景 / Overview:
    先采样，再用固定回答重放并求梯度。独立实现，不导入其他练习。
    Sample first, then replay fixed responses for gradients. Work independently without importing other exercises.

验证 / Test:
    POSTTRAINLAB_TARGET=reference bash run-test 4
"""

import math

import torch

from exercises._rollout import generate, score


def reinforce_step(actor, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1.,
              attention_mask):
    """采集一批回答并更新一次。 / Collect one rollout batch and take exactly one optimizer step.

    公式与步骤 / Formula & Steps:
        1. 用 generate(..., groups=group_size) 为每条提示采样 G 条回答。
           Keep the returned ids, mask and old log-probs [B,G,T] fixed during updates.
        2. 评分一次，冻结采样统计量。 / Call verify(ids, mask) once.
           Freeze rollout statistics, including old log-probs recorded at generation time.
        3. 调用 score 回放固定回答。 / Use score for current log-probs without resampling.
        4. 将原始分数作为优势广播到有效位置，不减基线。对 B*G 条回答取平均。
           反传前清梯度，最小化下式并更新一次。
           Broadcast each raw score as its response's advantage without a baseline.
           Average over all B*G responses. Clear gradients before backward and step once:
           L = -mean_over_responses(reward * sum_valid_t log_prob_t).

    已提供的工具 / Provided helpers (._rollout)
        generate 处理左填充、缓存和 EOS；score 回放固定回答，返回可导的逐词元 log-prob。
        Pass a left-padding bool attention_mask [B,P] to generate and score.
        generate includes EOS 0 and masks later padding. Use no_grad for frozen scores.

    参数与形状 / Args & Shapes:
        - actor: 确定性因果模型，关闭 dropout / deterministic causal model, dropout off; IDs -> logits [N,L,V] (N = current batch size)
        - optimizer: 策略优化器 / actor optimizer
        - prompt_ids: [B, P] 整数提示 / integer prompt IDs
        - verify: 接收回答和布尔掩码 / response IDs and bool mask [B, G, T] -> detached float scores [B, G]
        - generator: 采样随机数生成器 / sampling RNG
        - group_size: int 每个提示的回答数 / responses per prompt G
        - max_new_tokens: int 采样上限 / sampling limit T
        - temperature: float 温度，默认 1.0 / policy temperature, default 1.0

    返回 / Returns:
        字典中所有张量均不带梯度。 / Dict of detached tensors:
        - ids, mask, old_log_probs, advantages: [B, G, T]，仅含回答，mask 为 bool。
          屏蔽位置均为零。
          Responses only; bool mask. Zero masked entries.
        - losses: [1] 更新前的损失 / pre-step loss.

    约束与边界 / Rules & Edge Cases:
        采样前若 G < 1、T < 1 或温度非有限或非正，抛出 ValueError；更新前拒绝非有限分数。
        Raise ValueError before sampling for G < 1, T < 1 or nonfinite/nonpositive
        temperature, and before updating for any nonfinite used verifier score.
        采样和重放均将 logits 除以温度；不得重采样或通过生成过程反传。
        Divide policy logits by temperature in both passes. Never resample or
        backpropagate through generation.
        即使模型输出 FP16/BF16，概率、对数概率、分数和损失也用 FP32。
        Compute probabilities, log-probs, scores and losses in float32 even for FP16/BF16 outputs.

    提示 / Hint:
        区分采样时的记录与重放时的计算图。 / Which pass records history and which builds the gradient graph?
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected positive finite temperature")
    if group_size < 1 or max_new_tokens < 1:
        raise ValueError("Expected group_size >= 1 and positive max_new_tokens")

    with torch.no_grad():
        ids, mask, old = generate(actor, prompt_ids, attention_mask, max_new_tokens,
                                  temperature, generator, group_size)
        scores = verify(ids, mask).detach().float()
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite verifier score")
        credit = scores.unsqueeze(-1)
        advantages = credit.expand_as(old).masked_fill(~mask, 0)

    optimizer.zero_grad(set_to_none=True)
    # Replay builds a fresh gradient path through the fixed actions.
    new = score(actor, prompt_ids, attention_mask, ids, mask, temperature)
    loss = -(new.sum(-1) * scores).mean()
    loss.backward()
    optimizer.step()
    return dict(ids=ids, mask=mask, old_log_probs=old, advantages=advantages,
                losses=loss.detach().view(1))
