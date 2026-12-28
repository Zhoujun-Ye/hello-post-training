"""26. 在策略蒸馏更新 / On-Policy Distillation Step

Tutorial ZH: [第 13 章](../docs/zh/part2-post-training/ch13_opd.md)
Tutorial EN: [Chapter 13](../docs/en/part2-post-training/ch13_opd.md)

概览：学生生成回答，教师在相同前缀上为采样动作打分。
Overview: The student generates responses; the teacher scores those actions in context.
独立实现，不导入其他练习。 / Standalone: do not import other exercises.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 26
参考解 / Solution: POSTTRAINLAB_TARGET=reference bash run-test 26
"""

import math
import torch

from ._rollout import generate, score


def opd_step(student, teacher, optimizer, prompt_ids, generator, *, max_new_tokens, temperature=1.,
              attention_mask=None, use_cache=False, use_rollout_log_probs=False):
    """用学生前缀做一次局部反向 KL 更新。 / Make one local reverse-KL update on student prefixes.

    公式与步骤 / Formula & Steps
        1. 学生无梯度自回归采样最多 T 步。 / Sample from the student without gradients for up to T steps.
           每步按原顺序仅对未结束行前向并抽样，全结束即停。EOS 0 有效，其后补零且掩码为假。
           Forward and sample only unfinished rows in original order. Stop when none remain.
           Keep EOS 0; pad later positions to T with zeros and a false mask. Use
           torch.multinomial(probs, 1, generator=generator).
        2. 保留完整前缀，学生对固定提示和回答做一次可微批量前向。教师在相同前缀上无梯度打分。
           Teacher-force the fixed prompt + response in one differentiable batched student
           forward. Score the same full prefixes with the teacher under no_grad.
           位置 P-1+t 预测回答词元 t。 / Position P-1+t predicts response token t.
        3. 如 25a，按采样编号取学生与教师对数概率 s、t，冻结优势，仅对有效词元求平均。
           As in 25a, gather student and teacher log-probs s and t at sampled ids.
           Frozen advantage A = t - old; ratio = exp(s - old). Default old = s.detach().
           最小化 / Minimize mean_valid(-ratio * A).
        4. 反传前清空梯度，只更新学生。 / Clear gradients before backward; step the student optimizer once.

    生成与回放 / Generation and replay
        attention_mask: 可选布尔左填充掩码 [B,P]，每行至少一个有效词元。回放拼接回答掩码。
        If supplied, pass the left-padding mask extended with valid response positions as
        attention_mask= to every full forward, sliced to the input width. Reject empty or gapped prompts.
        use_cache=True 时先预填充，之后仅输入最新词元，按存活行同步缩减缓存。
        Cached generation: prefill(ids, mask), then decode(last_ids [N,1], mask, cache)
        return (next_logits [N,V], cache). Mask covers the whole prefix or is None.
        On shrinkage use select_cache(cache, local_indices) before decoding. Never cache replay.
        use_rollout_log_probs=True 时用生成时记录的学生对数概率作旧值。
        Use frozen generation-time log-probs instead of detached replay when requested.

    参数与形状 / Args & Shapes
        prompt_ids: 提示 / prompts [B,P]; T = max_new_tokens; generator: 采样随机源 / sampling RNG.
        student, teacher: 确定性因果模型，关闭 dropout / deterministic causal models with dropout off.
        两者均输出 / Both return logits [N,L,V] (N = current batch size).

    返回 / Returns
        脱离计算图的三元组 / Detached (ids, mask, loss): 回答 / response ids and bool mask [B,T],
        更新前标量损失，可为负。 / Scalar pre-step estimate, which can be negative.

    约束与边界 / Rules & Edge Cases
        T < 1 或温度非正、非有限时抛出 ValueError。
        Raise ValueError for max_new_tokens < 1 or nonpositive/nonfinite temperature.
        采样与回放都只将学生 logits 除以温度，教师温度始终为 1。
        Divide only student logits by temperature in sampling and replay; teacher temperature is 1.
        即使模型输出 fp16/bf16，概率、分数和损失仍用 float32。
        Compute probabilities, scores and losses in float32 even for fp16/bf16 outputs.

    提示 / Hint
        不要重采样或通过生成过程反传。默认比率数值为 1，梯度却来自它。
        Never resample or backpropagate through generation. The default unit ratio carries the gradient.
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")

    ids, mask, sampled = generate(student, prompt_ids, attention_mask, max_new_tokens,
                                  temperature, generator, use_cache)
    with torch.no_grad():
        teacher_log_probs = score(teacher, prompt_ids, attention_mask, ids, mask, 1.)
    new_log_probs = score(student, prompt_ids, attention_mask, ids, mask, temperature)
    old_log_probs = sampled if use_rollout_log_probs else new_log_probs.detach()
    advantages = (teacher_log_probs - old_log_probs).masked_fill(~mask, 0.0) # [B, T]

    ratio = (new_log_probs - old_log_probs).exp() # [B, T]
    policy_loss_per_token = -ratio * advantages # [B, T]
    loss = policy_loss_per_token.sum() / mask.sum() # scalar

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return ids, mask, loss.detach()
