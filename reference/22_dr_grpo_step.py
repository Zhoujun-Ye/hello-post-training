"""22. Dr. GRPO 固定分母更新 / Dr. GRPO with a Fixed Denominator

Tutorial ZH: [第 10 章](../docs/zh/part2-post-training/ch10_dapo_drgrpo.md)
Tutorial EN: [Chapter 10](../docs/en/part2-post-training/ch10_dapo_drgrpo.md)

概览：组内奖励只减均值，损失按预算长度归一化。
Overview: Center rewards without rescaling and normalize by the token budget.
独立实现，不导入其他练习。 / Standalone: do not import other exercises.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 22
参考解 / Solution: POSTTRAINLAB_TARGET=reference bash run-test 22
"""

import math

import torch

from exercises._rollout import generate, optimize, score


def dr_grpo_step(actor, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1., epochs=2, clip_eps=.2,
              attention_mask,
              mini_batch_size, micro_batch_size, shuffle=False):
    """采样后用固定回答训练 Dr. GRPO。 / Train Dr. GRPO on a fixed rollout batch.

    公式与步骤 / Formula & Steps
        1. 用 generate(..., groups=group_size) 为每条提示采样 G 条回答。
           Keep the returned ids, mask and old log-probs [B,G,T] fixed during updates.
        2. 每批只调用一次验证器。 / Call verify(ids, mask) once per batch on responses [B,G,T].
           组内只减均值。 / Center without scaling: A = score - group mean.
           将回答优势广播到有效词元。 / Broadcast each response advantage to its valid tokens.
        3. 调用 score 回放固定回答。 / Use score for current log-probs without resampling.
           按词元对称裁剪，有效增益之和除以固定预算，而非有效词元数。
           Use symmetric token clipping: r = exp(new - old), c = clip(r, 1-clip_eps, 1+clip_eps).
           Loss = -sum_valid(min(r*A, c*A)) / (B*G*T), irrespective of early stops.
        4. 每个 mini-batch 更新一次。 / Step once per mini-batch.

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
        prompt_ids: 提示 / prompts [B,P]; G = group_size; T = max_new_tokens.
        actor: 确定性因果模型（关闭 dropout） / deterministic causal model (dropout off),
        ids -> logits [N,L,V] (N = current batch size). optimizer 更新 actor；generator 控制采样。
        optimizer updates the actor; generator drives sampling.
        new, old: 回放与生成时的词元对数概率 / replay and rollout token log-probs [B,G,T].
        验证器返回浮点分数 [B,G]，分数不参与反传。
        Detach the verifier's float scores [B,G].

    返回 / Returns
        字典内张量均脱离计算图。 / Return a dict of detached tensors:
        - ids (仅回答 / responses only), mask (bool), old_log_probs, advantages: [B,G,T].
          屏蔽位置清零。 / Zero masked entries.
        - losses: 每轮加权损失 / weighted losses [epochs].

    约束与边界 / Rules & Edge Cases
        采样前要求 G >= 2、T >= 1、epochs >= 1，温度必须为有限正数。
        验证器使用的分数必须有限。违反要求时抛出 ValueError。
        Before sampling, raise ValueError for G < 2, T < 1, epochs < 1, nonfinite or
        nonpositive temperature.
        Before updating, raise ValueError for nonfinite used verifier scores.
        模型可输出 fp16/bf16；概率、分数、损失用 float32。采样与回放均用 logits 除以温度。
        Even with fp16/bf16 outputs, compute probabilities, scores and losses in float32.
        Divide policy logits by temperature in both sampling and replay.

    提示 / Hint
        生成时即固定旧对数概率，冻结采样统计量。不要重新采样或通过生成过程反传。
        Freeze rollout statistics, including generation-time old log-probs, before any updates.
        Never resample between epochs or backpropagate through generation.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected positive finite temperature")
    if group_size < 2 or max_new_tokens < 1 or epochs < 1:
        raise ValueError("Expected group_size >= 2 and positive max_new_tokens and epochs")

    with torch.no_grad():
        ids, mask, old = generate(actor, prompt_ids, attention_mask, max_new_tokens,
                                  temperature, generator, group_size)
        scores = verify(ids, mask).detach().float()
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite verifier score")
        _, mean = torch.std_mean(scores, dim=1, correction=0, keepdim=True)
        centered = scores - mean
        credit = centered.unsqueeze(-1)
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
        return -gain[valid].sum()

    mass = mask.new_full((len(mask),), group_size * max_new_tokens, dtype=torch.long)
    losses = optimize(optimizer, numerator, mass, epochs,
                      mini_batch_size, micro_batch_size, shuffle, generator)
    result = dict(ids=ids, mask=mask, old_log_probs=old, advantages=advantages, losses=losses)
    return result
