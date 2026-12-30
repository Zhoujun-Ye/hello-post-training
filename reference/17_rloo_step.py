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

from exercises._rollout import generate, score


def rloo_step(actor, optimizer, prompt_ids, verify, generator, *,
              group_size, max_new_tokens, temperature=1.,
              attention_mask):
    """在线采样一次，只做一次 RLOO 更新。Collect one on-policy batch and take exactly one RLOO step.

    公式与步骤 / Formula & Steps
        1. 用 generate(..., groups=group_size) 为每条提示采样 G 条回答。
           Keep the returned ids, mask and old log-probs [B,G,T] fixed during updates.
        2. 评分一次，冻结生成时记录的旧对数概率。 / Score once and freeze generation-time log-probs. 每个评分减去同组其他 G-1 个评分的均值，将优势广播给有效词元。
           Subtract the mean score of the other G-1 responses from each score.
           Broadcast this fixed response advantage over its valid tokens.
        3. 调用 score 回放固定回答。 / Use score for current log-probs without resampling.
        4. 最小化优势乘序列对数概率的负均值，不裁剪。
           Minimize the negative mean over B*G responses of advantage times
           summed valid token log-probability, without clipping.

    已提供的工具 / Provided helpers (._rollout)
        generate 处理左填充、缓存和 EOS；score 回放固定回答，返回可导的逐词元 log-prob。
        Pass a left-padding bool attention_mask [B,P] to generate and score.
        generate includes EOS 0 and masks later padding. Use no_grad for frozen scores.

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
        直接调用已导入的工具。 / Use the supplied helpers.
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
                                  temperature, generator, group_size)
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
