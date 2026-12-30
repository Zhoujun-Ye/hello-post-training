"""18. REINFORCE++ 训练步 / REINFORCE++ Update Step

Tutorial ZH: ../docs/zh/part2-post-training/ch09_grpo.md
Tutorial EN: ../docs/en/part2-post-training/ch09_grpo.md

概览 / Overview
    用未来奖励之和为每个词元分配不同的优势。
    Assign token-specific advantages using cumulative future rewards.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 18
验证参考解 / Check solution: POSTTRAINLAB_TARGET=reference bash run-test 18
"""

import math

import torch

from exercises._rollout import generate, optimize, score


def reinforce_pp_step(actor, reference, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1., epochs=2, clip_eps=.2, beta=.1,
              attention_mask,
              mini_batch_size, micro_batch_size, shuffle=False):
    """采样一次，固定回答，每轮做 REINFORCE++ 更新。
    Collect one rollout and run REINFORCE++ updates on the same responses.

    公式与步骤 / Formula & Steps
        1. 用 generate(..., groups=group_size) 为每条提示采样 G 条回答。
           Keep the returned ids, mask and old log-probs [B,G,T] fixed during updates.
        2. 评分一次，冻结生成时记录的旧对数概率。 / Score once and freeze generation-time log-probs. 逐词元扣除 beta * k1，在末个有效词元加评分。
           对全批有效词元的无折扣回报减均值，除以总体标准差加 1e-6。
           Apply -beta * k1 per token with sampled k1 = log p_old - log p_ref.
           Add the score at the last valid token. Sum rewards from each token to
           the end without discounting. Center returns across all valid tokens
           and divide by population std + 1e-6.
        3. 调用 score 回放固定回答。 / Use score for current log-probs without resampling.
        4. 逐词元最小化 PPO 裁剪收益的负值。Minimize negative clipped PPO gain
           per token: -min(r*A, clip(r, 1-clip_eps, 1+clip_eps)*A), where A is
           the advantage and r = exp(current log-prob - old log-prob).
           先平均回答内有效词元，再平均回答。Average valid tokens within each
           response, then average across responses.

    已提供的工具 / Provided helpers (._rollout)
        generate 处理左填充、缓存和 EOS；score 回放固定回答，返回可导的逐词元 log-prob。
        Pass a left-padding bool attention_mask [B,P] to generate and score.
        generate includes EOS 0 and masks later padding. Use no_grad for frozen scores.

    分批更新 / Batched updates
        只需定义 numerator(ix) 返回所选提示的可导损失之和，mass[i] 给出每条提示对分母的贡献。
        Call optimize(optimizer, numerator, mass, epochs, mini_batch_size,
        micro_batch_size, shuffle, generator). Both sizes count prompts and must be positive.
        optimize handles shuffling, gradient accumulation and steps. Supply a scalar loss
        sum per micro-batch and a per-prompt denominator vector; keep rollout statistics fixed.

    分批更新 / Batched updates
        mini_batch_size、micro_batch_size 均为必填正整数，以提示为单位。组不拆散，优势和旧概率固定。
        Positive sizes count prompts. Shuffle once per epoch via
        randperm with generator if shuffle=True. Keep prompt groups together and statistics frozen.
        每个 mini-batch 清梯度一次，逐 micro-batch 反传，按整个 mini-batch 的分母归一化后更新一次。
        Accumulate micro-batch sums divided by the mini-batch denominator, then step once.
        Each epoch reports total pre-step numerators / total mass, including partial batches.

    参数与形状 / Args & Shapes
        prompt_ids [B,P]：非空提示 / nonempty prompts.
        G = group_size (>= 1), T = max_new_tokens. generator：采样随机源 / sampling RNG.
        actor, reference (冻结 / frozen):
        因果模型输出 / causal model outputs: logits [N,L,V] (N = current batch size).
        optimizer 只更新 actor。The optimizer updates only the actor.
        仅调用一次 / Call verify(ids, mask) once on responses [B,G,T]
        for detached float32 scores [B,G] (评分不带梯度).

    返回 / Returns
        脱离计算图的字典 / Dict of detached tensors:
        ids (仅回答 / responses only), mask (bool), old_log_probs, advantages:
        [B,G,T]. 屏蔽处清零。Zero masked entries.
        loss：只返回最后一轮的加权标量，不返回损失向量。
        Return only the final weighted epoch loss, not a vector of shape [epochs].

    约束与边界 / Rules & Edge Cases
        beta=0 时跳过参考模型（可传 None）。 / Skip reference (may be None) for beta=0.
        直接调用已导入的工具。 / Use the supplied helpers.
        关闭 dropout；即使模型输出 fp16/bf16，概率、评分和损失也用 float32。
        Assume deterministic forwards (dropout off). Compute probabilities,
        scores and losses in float32 even for fp16/bf16 outputs.
        采样与回放时 logits 均除以 temperature，参考模型同温度。
        Divide logits by temperature for sampling and replay (reference too).
        采样前检查参数，以下情况抛出 ValueError：
        Before sampling raise ValueError for group_size < 1, max_new_tokens < 1,
        epochs < 1, or nonfinite/nonpositive temperature.
        更新前拒绝非有限评分。Raise ValueError before updating for nonfinite scores.

    提示 / Hint
        G=1 仍可跨词元白化。Whitening across tokens works even with one response per prompt.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected positive finite temperature")
    if group_size < 1 or max_new_tokens < 1 or epochs < 1:
        raise ValueError("Expected group_size >= 1 and positive max_new_tokens and epochs")

    with torch.no_grad():
        ids, mask, old = generate(actor, prompt_ids, attention_mask, max_new_tokens,
                                  temperature, generator, group_size)
        scores = verify(ids, mask).detach().float()
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite verifier score")
        # The sampled k1 penalty belongs to the frozen rollout, not the replay loss.
        rewards = torch.zeros_like(old)
        if beta != 0:
            rewards = -beta * (old - score(reference, prompt_ids, attention_mask, ids, mask, temperature))
        rewards.scatter_add_(-1, mask.sum(-1, keepdim=True) - 1, scores[..., None])
        returns = rewards.flip(-1).cumsum(-1).flip(-1)
        # Pool valid tokens across prompts; padding must not change the scale.
        std, mean = torch.std_mean(returns[mask], correction=0)
        credit = (returns - mean) / (std + 1e-6)
        advantages = credit.expand_as(old).masked_fill(~mask, 0)

    def numerator(ix):
        attn = attention_mask[ix]
        valid = mask[ix]
        new = score(actor, prompt_ids[ix], attn, ids[ix], valid, temperature)
        previous = old[ix]
        adv = advantages[ix]
        ratio = (new - previous).exp()
        clipped = ratio.clamp(1 - clip_eps, 1 + clip_eps)
        gain = torch.minimum(ratio * adv, clipped * adv)
        return -(gain.sum(-1) / valid.sum(-1)).sum()

    mass = mask.new_full((len(mask),), group_size, dtype=torch.long)
    losses = optimize(optimizer, numerator, mass, epochs,
                      mini_batch_size, micro_batch_size, shuffle, generator)
    return dict(ids=ids, mask=mask, old_log_probs=old, advantages=advantages, loss=losses[-1])
