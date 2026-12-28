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

from ._rollout import generate, optimize, score


def reinforce_pp_step(actor, reference, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1., epochs=2, clip_eps=.2, beta=.1,
              attention_mask=None, use_cache=False,
              mini_batch_size=None, micro_batch_size=None, shuffle=False):
    """采样一次，固定回答，每轮做 REINFORCE++ 更新。
    Collect one rollout and run REINFORCE++ updates on the same responses.

    公式与步骤 / Formula & Steps
        1. 每条提示连续复制 G 次，无梯度自回归采样最多 T 步。
           Repeat each prompt G times in prompt-major order. Sample without gradients for up to T steps.
           每步按原顺序仅对未结束行前向并抽样，全结束即停。EOS 0 有效，其后补零且掩码为假。
           Forward and sample only unfinished rows in original order. Stop when none remain.
           Keep EOS 0; pad later positions to T with zeros and a false mask. Use
           torch.multinomial(probs, 1, generator=generator).
        2. 评分一次，冻结生成时记录的旧对数概率。 / Score once and freeze generation-time log-probs. 逐词元扣除 beta * k1，在末个有效词元加评分。
           对全批有效词元的无折扣回报减均值，除以总体标准差加 1e-6。
           Apply -beta * k1 per token with sampled k1 = log p_old - log p_ref.
           Add the score at the last valid token. Sum rewards from each token to
           the end without discounting. Center returns across all valid tokens
           and divide by population std + 1e-6.
        3. 每个 micro-batch 用完整前缀批量教师强制回放，位置 P-1+t 预测回答词元 t。
           Per micro-batch, teacher-force the fixed prompt and response in one
           differentiable batched actor forward. Preserve full prefixes: position
           P-1+t predicts response token t. 不重采样，梯度不经过生成过程。
           Do not resample or backpropagate through generation.
        4. 逐词元最小化 PPO 裁剪收益的负值。Minimize negative clipped PPO gain
           per token: -min(r*A, clip(r, 1-clip_eps, 1+clip_eps)*A), where A is
           the advantage and r = exp(current log-prob - old log-prob).
           先平均回答内有效词元，再平均回答。Average valid tokens within each
           response, then average across responses.
           每次每个 mini-batch 开始时清空梯度。Clear gradients per mini-batch.

    生成与回放 / Generation and replay
        attention_mask: 可选布尔左填充掩码 [B,P]，每行至少一个有效词元。回放拼接回答掩码。
        If supplied, pass the left-padding mask extended with valid response positions as
        attention_mask= to every full forward, sliced to the input width. Reject empty or gapped prompts.
        use_cache=True 时先预填充，之后仅输入最新词元，按存活行同步缩减缓存。
        Cached generation: prefill(ids, mask), then decode(last_ids [N,1], mask, cache)
        return (next_logits [N,V], cache). Mask covers the whole prefix or is None.
        On shrinkage use select_cache(cache, local_indices) before decoding. Never cache replay.

    分批更新 / Batched updates
        mini_batch_size、micro_batch_size 均以提示为单位，默认整批。组不拆散，优势和旧概率固定。
        Positive sizes count prompts. Default to one full batch. Shuffle once per epoch via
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
        独立实现，不导入其他练习。Implement without importing other exercises.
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
                                  temperature, generator, use_cache, group_size)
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
        attn = None if attention_mask is None else attention_mask[ix]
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
