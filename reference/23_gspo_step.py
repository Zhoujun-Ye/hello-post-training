"""23. GSPO 序列级更新 / Sequence-Level GSPO

Tutorial ZH: [第 11 章](../docs/zh/part2-post-training/ch11_gspo.md)
Tutorial EN: [Chapter 11](../docs/en/part2-post-training/ch11_gspo.md)

概览：每条回答只裁剪一个比率，长短回答权重相同。
Overview: Clip one ratio per response so long and short answers count equally.
独立实现，不导入其他练习。 / Standalone: do not import other exercises.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 23
参考解 / Solution: POSTTRAINLAB_TARGET=reference bash run-test 23
"""

import math

import torch

from ._rollout import generate, optimize, score


def gspo_step(actor, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1., epochs=2, clip_eps=(3e-4, 4e-4),
              attention_mask=None, use_cache=False,
              mini_batch_size=None, micro_batch_size=None, shuffle=False):
    """采样后用固定回答训练 GSPO。 / Train GSPO on a fixed rollout batch.

    公式与步骤 / Formula & Steps
        1. 每条提示连续复制 G 次，无梯度自回归采样最多 T 步。
           Repeat each prompt G times in prompt-major order. Sample without gradients for up to T steps.
           每步按原顺序仅对未结束行前向并抽样，全结束即停。EOS 0 有效，其后补零且掩码为假。
           Forward and sample only unfinished rows in original order. Stop when none remain.
           Keep EOS 0; pad later positions to T with zeros and a false mask. Use
           torch.multinomial(probs, 1, generator=generator).
        2. 每批只调用一次验证器。 / Call verify(ids, mask) once per batch on responses [B,G,T].
           按提示用总体标准差标准化。 / Per prompt: A = (score - mean) / (population std + 1e-6).
           将回答优势广播到有效词元。 / Broadcast each response advantage to its valid tokens.
        3. 每个 micro-batch 用完整提示和固定回答做一次可微批量前向，位置 P-1+t 预测回答词元 t。
           Per micro-batch, teacher-force the fixed prompt + response in one differentiable
           batched forward. Preserve the full prefix: position P-1+t predicts response token t.
           每条回答先对有效对数比率取平均，再取指数并裁剪。按回答等权平均。
           Use one ratio per sequence: r = exp(mean_valid(new - old)), c = clip(r, 1-low, 1+high).
           Loss = -mean_sequences(min(r*A, c*A)). clip_eps 可用论文的上下容差或对称标量。
           Use the paper's (low, high) tolerances (3e-4, 4e-4) or a symmetric scalar.
        4. 每个 mini-batch 更新一次。 / Step once per mini-batch.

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
                                  temperature, generator, use_cache, group_size)
        scores = verify(ids, mask).detach().float()
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite verifier score")
        std, mean = torch.std_mean(scores, dim=1, correction=0, keepdim=True)
        credit = ((scores - mean) / (std + 1e-6)).unsqueeze(-1)
        advantages = credit.expand_as(old).masked_fill(~mask, 0)

    def numerator(ix):
        attn = None if attention_mask is None else attention_mask[ix]
        valid = mask[ix]
        new = score(actor, prompt_ids[ix], attn, ids[ix], valid, temperature)
        previous = old[ix]
        low, high = clip_eps if isinstance(clip_eps, tuple) else (clip_eps, clip_eps)
        ratio = ((new - previous).sum(-1) / valid.sum(-1)).exp()
        clipped = ratio.clamp(1 - low, 1 + high)
        adv = credit[ix].squeeze(-1)
        return -torch.minimum(ratio * adv, clipped * adv).sum()

    mass = mask.new_full((len(mask),), group_size, dtype=torch.long)
    losses = optimize(optimizer, numerator, mass, epochs,
                      mini_batch_size, micro_batch_size, shuffle, generator)
    result = dict(ids=ids, mask=mask, old_log_probs=old, advantages=advantages, losses=losses)
    return result
