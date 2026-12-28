"""21. DAPO 动态采样 / DAPO Dynamic Sampling

Tutorial ZH: [第 10 章](../docs/zh/part2-post-training/ch10_dapo_drgrpo.md)
Tutorial EN: [Chapter 10](../docs/en/part2-post-training/ch10_dapo_drgrpo.md)

概览：先筛组再调整奖励，最后按有效词元平均损失。
Overview: Filter groups before shaping rewards, then average over active tokens.
独立实现，不导入其他练习。 / Standalone: do not import other exercises.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 21
"""

import torch
import torch.nn.functional as F


def dapo_step(actor, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1., epochs=2, eps_low=.2, eps_high=.28,
              reserve=(), length_window=0,
              attention_mask=None, use_cache=False,
              mini_batch_size=None, micro_batch_size=None, shuffle=False):
    """采样后用固定回答训练 DAPO。 / Train DAPO on a fixed rollout batch.

    公式与步骤 / Formula & Steps
        1. 每条提示连续复制 G 次，无梯度自回归采样最多 T 步。
           Repeat each prompt G times in prompt-major order. Sample without gradients for up to T steps.
           每步按原顺序仅对未结束行前向并抽样，全结束即停。EOS 0 有效，其后补零且掩码为假。
           Forward and sample only unfinished rows in original order. Stop when none remain.
           Keep EOS 0; pad later positions to T with zeros and a false mask. Use
           torch.multinomial(probs, 1, generator=generator).
        2. 每批只调用一次验证器。 / Call verify(ids, mask) once per batch on responses [B,G,T].
           先筛组并补位，再加长度惩罚。调整后分数相同的合格组仍计入。
           Filter and refill before shaping. For W = length_window in [1,T], add
           clamp((T-W-valid_length)/W, -1, 0) to raw scores, never to the filter metric.
           W = 0 关闭惩罚 / disables the penalty. Keep groups even if shaped scores tie.
           按提示用总体标准差标准化。 / Per prompt: A = (score - mean) / (population std + 1e-6).
           将回答优势广播到有效词元。 / Broadcast each response advantage to its valid tokens.
        3. 每个 micro-batch 用完整提示和固定回答做一次可微批量前向，位置 P-1+t 预测回答词元 t。
           Per micro-batch, teacher-force the fixed prompt + response in one differentiable
           batched forward. Preserve the full prefix: position P-1+t predicts response token t.
           仅对保留组的有效词元做非对称 PPO 裁剪并平均损失。
           Use asymmetric PPO on retained valid tokens only: r = exp(new - old),
           c = clip(r, 1-eps_low, 1+eps_high), loss = -mean_active(min(r*A, c*A)).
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
        reserve 可为惰性迭代器；有填充时每批提供 (prompts, verifier, attention_mask)。
        Accept lazy reserve triples with matching width. Move masks with prompts; return the
        resulting attention_mask when supplied. Never request a batch after all slots fill.

    参数与形状 / Args & Shapes
        prompt_ids: 提示 / prompts [B,P]; G = group_size; T = max_new_tokens.
        actor: 确定性因果模型（关闭 dropout） / deterministic causal model (dropout off),
        ids -> logits [N,L,V] (N = current batch size). optimizer 更新 actor；generator 控制采样。
        optimizer updates the actor; generator drives sampling.
        new, old: 回放与生成时的词元对数概率 / replay and rollout token log-probs [B,G,T].
        字典含二值 acc 与原始 score，均为 [B,G]（论文中答对 +1，否则 -1）。
        初始批和候补批都只按 acc 筛选，保留有对有错的组。若只返回一个原始分数张量，
        则它同时用于奖励和筛选，只保留组内分数不全相等的组。
        For a dict, use binary acc alone to keep mixed groups in every batch; use raw score
        for reward (paper: +1 correct, -1 otherwise). Both are [B,G]. A single raw tensor
        [B,G] supplies both reward and the nonconstant-group filter.

        reserve: 有限的 (prompts, verifier) 候补批，宽度同为 P。按顺序用合格组补空位，
        凑够 B 组或耗尽即停。未补齐的位置保留原行，优势为零。不修改输入提示。
        Refill rejected slots in order from finite (prompts, verifier) batches of width P.
        Each verifier scores its batch once with its own B. Stop drawing as soon as B groups
        survive or reserve runs out. Keep unfilled original rows with zero advantages;
        leave the input prompts unchanged.

    返回 / Returns
        字典内张量均脱离计算图。 / Return a dict of detached tensors:
        - ids (仅回答 / responses only), mask (bool), old_log_probs, advantages: [B,G,T].
          屏蔽位置清零。 / Zero masked entries.
        - losses: 每轮加权损失 / weighted losses [epochs].
        - prompt_ids: 补位后提示 / resulting prompts [B,P].
        若无组保留，跳过所有更新。 / If none survive, skip all steps and return losses of shape [0].

    约束与边界 / Rules & Edge Cases
        先筛组再训练：未补齐的组不进入可微前向，返回值仍保留原槽位。
        Only retained groups enter the gradient forward. Preserve all slots in the returned batch.
        采样前要求 G >= 2、T >= 1、epochs >= 1，温度必须为有限正数。W 只能为 0 或落在 [1,T]。
        验证器各字段必须有限，字典的 acc 只能取 0 或 1。违反要求时抛出 ValueError。
        Before sampling, raise ValueError for G < 2, T < 1, epochs < 1, nonfinite or
        nonpositive temperature, or W neither zero nor in [1,T].
        Before updating, raise ValueError for nonfinite verifier fields or nonbinary dict acc.
        模型可输出 fp16/bf16；概率、分数、损失用 float32。采样与回放均用 logits 除以温度。
        Even with fp16/bf16 outputs, compute probabilities, scores and losses in float32.
        Divide policy logits by temperature in both sampling and replay.

    提示 / Hint
        生成时即固定旧对数概率，冻结采样统计量。不要重新采样或通过生成过程反传。
        Freeze rollout statistics, including generation-time old log-probs, before any updates.
        Never resample between epochs or backpropagate through generation.
    """
    raise NotImplementedError("TODO 21: implement the entire update")
