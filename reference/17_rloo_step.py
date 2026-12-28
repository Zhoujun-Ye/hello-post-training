"""17. RLOO 训练步 / RLOO Update Step

Tutorial ZH: ../docs/zh/part2-post-training/ch09_grpo.md
Tutorial EN: ../docs/en/part2-post-training/ch09_grpo.md

概览 / Overview
    用同组其他回答的平均分衡量每个回答的表现。
    Evaluate each response against the mean score of its peers.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 17
验证参考解 / Check solution: POSTTRAINLAB_TARGET=reference bash run-test 17
"""

import math

import torch

from ._rollout import generate, score


def rloo_step(actor, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1.,
              attention_mask=None, use_cache=False):
    """在线采样一次，只做一次 RLOO 更新。Collect one on-policy batch and take exactly one RLOO step.

    公式与步骤 / Formula & Steps
        1. 每条提示连续复制 G 次，无梯度自回归采样最多 T 步。
           Repeat each prompt G times in prompt-major order. Sample without gradients for up to T steps.
           每步按原顺序仅对未结束行前向并抽样，全结束即停。EOS 0 有效，其后补零且掩码为假。
           Forward and sample only unfinished rows in original order. Stop when none remain.
           Keep EOS 0; pad later positions to T with zeros and a false mask. Use
           torch.multinomial(probs, 1, generator=generator).
        2. 评分一次，冻结生成时记录的旧对数概率。 / Score once and freeze generation-time log-probs. 每个评分减去同组其他 G-1 个评分的均值，将优势广播给有效词元。
           Subtract the mean score of the other G-1 responses from each score.
           Broadcast this fixed response advantage over its valid tokens.
        3. 每次更新用完整前缀批量教师强制回放，位置 P-1+t 预测回答词元 t。
           For each step, teacher-force the fixed prompt and response in one
           differentiable batched actor forward. Preserve full prefixes: position
           P-1+t predicts response token t. 不重采样，梯度不经过生成过程。
           Do not resample or backpropagate through generation.
        4. 最小化优势乘序列对数概率的负均值，不裁剪。
           Minimize the negative mean over B*G responses of advantage times
           summed valid token log-probability, without clipping.
           每次每个 mini-batch 开始时清空梯度。Clear gradients per mini-batch.

    生成与回放 / Generation and replay
        attention_mask: 可选布尔左填充掩码 [B,P]，每行至少一个有效词元。回放拼接回答掩码。
        If supplied, pass the left-padding mask extended with valid response positions as
        attention_mask= to every full forward, sliced to the input width. Reject empty or gapped prompts.
        use_cache=True 时先预填充，之后仅输入最新词元，按存活行同步缩减缓存。
        Cached generation: prefill(ids, mask), then decode(last_ids [N,1], mask, cache)
        return (next_logits [N,V], cache). Mask covers the whole prefix or is None.
        On shrinkage use select_cache(cache, local_indices) before decoding. Never cache replay.

    参数与形状 / Args & Shapes
        prompt_ids [B,P]：非空提示 / nonempty prompts.
        G = group_size (>= 2), T = max_new_tokens. generator：采样随机源 / sampling RNG.
        actor:
        因果模型输出 / causal model outputs: logits [N,L,V] (N = current batch size).
        optimizer 只更新 actor。The optimizer updates only the actor.
        仅调用一次 / Call verify(ids, mask) once on responses [B,G,T]
        for detached float32 scores [B,G] (评分不带梯度).

    返回 / Returns
        脱离计算图的字典 / Dict of detached tensors:
        ids (仅回答 / responses only), mask (bool), old_log_probs, advantages:
        [B,G,T]. 屏蔽处清零。Zero masked entries.
        loss：更新前的标量损失。Scalar loss before the optimizer step.

    约束与边界 / Rules & Edge Cases
        独立实现，不导入其他练习。Implement without importing other exercises.
        关闭 dropout；即使模型输出 fp16/bf16，概率、评分和损失也用 float32。
        Assume deterministic forwards (dropout off). Compute probabilities,
        scores and losses in float32 even for fp16/bf16 outputs.
        采样与回放时 logits 均除以 temperature。
        Divide logits by temperature for sampling and replay.
        采样前检查参数，以下情况抛出 ValueError：
        Before sampling raise ValueError for group_size < 2, max_new_tokens < 1,
        or nonfinite/nonpositive temperature.
        更新前拒绝非有限评分。Raise ValueError before updating for nonfinite scores.

    提示 / Hint
        不要按回答长度归一化。Use a sequence sum, not a length-normalized score.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected positive finite temperature")
    if group_size < 2 or max_new_tokens < 1:
        raise ValueError("Expected group_size >= 2 and positive max_new_tokens")

    with torch.no_grad():
        ids, mask, old = generate(actor, prompt_ids, attention_mask, max_new_tokens,
                                  temperature, generator, use_cache, group_size)
        scores = verify(ids, mask).detach().float()
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite verifier score")
        _, mean = torch.std_mean(scores, dim=1, correction=0, keepdim=True)
        centered = scores - mean
        # G/(G-1) converts deviation from the full mean to leave-one-out credit.
        credit = (centered * group_size / (group_size - 1)).unsqueeze(-1)
        advantages = credit.expand_as(old).masked_fill(~mask, 0)

    optimizer.zero_grad(set_to_none=True)
    new = score(actor, prompt_ids, attention_mask, ids, mask, temperature)
    # Sum log-probs because the action is the entire response.
    loss = -(new * advantages).sum(-1).mean()
    loss.backward()
    optimizer.step()
    return {
        "ids": ids,
        "mask": mask,
        "old_log_probs": old,
        "advantages": advantages,
        "loss": loss.detach(),
    }
