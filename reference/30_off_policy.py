"""30. 策略滞后与离策略校正 / Policy Lag and Off-Policy Correction

Tutorial ZH: [第 17 章](../docs/zh/part2-post-training/ch17_rl_systems_infra.md)
Tutorial EN: [Chapter 17](../docs/en/part2-post-training/ch17_rl_systems_infra.md)

概览 / Overview
区分参数更新和采样引擎造成的偏差，再分别应用 PPO 裁剪和 TIS 校正。
Separate policy drift from rollout engine mismatch before applying PPO clipping and TIS.

测试 / Test
    POSTTRAINLAB_TARGET=exercises bash run-test 30
    POSTTRAINLAB_TARGET=reference bash run-test 30
"""

import math

import torch

from ._rollout import generate, score


def _clipped_gain(log_ratio, advantages, eps_low, eps_high):
    """比较裁剪前后的收益。 / Compare raw and clipped gains.

    公式与步骤 / Formula & Steps:
        取两种收益的较小值。 / Take the minimum of r*A and clipped_r*A, with r = exp(log_ratio).

    参数与形状 / Args & Shapes:
        对数比与优势逐项对应。 / Matching log_ratio and advantages tensors; scalar eps_low, eps_high.

    返回 / Returns:
        逐项收益。 / Elementwise gain with the input shape.

    约束与边界 / Rules & Edge Cases:
        上下界可不对称。 / Bounds 1-eps_low and 1+eps_high may be asymmetric.

    提示 / Hint:
        先乘带符号优势再比较。 / Compare after multiplying by the signed advantage.
    """
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - eps_low, 1 + eps_high)
    return torch.minimum(ratio * advantages, clipped * advantages)


def log_ratio_parts(new, old, rollout, mask):
    """拆分所选动作的对数概率比。 / Decompose the log ratio for each selected action.

    公式与步骤 / Formula & Steps:
        以冻结快照为界，把当前策略与行为策略的差拆成两段。
        Split new - rollout at the frozen snapshot: lag = new - old, engine = old - rollout.

    参数与形状 / Args & Shapes:
        [B,T]：new、old、rollout 是当前策略、训练快照、实际采样引擎的动作对数概率；
        mask 是布尔动作掩码。
        All [B,T]: selected log-probs for learner, frozen snapshot and behavior engine,
        respectively, plus a bool action mask.

    返回 / Returns:
        两个 [B,T] 张量，依次为策略滞后和引擎偏差。 / Two [B,T] tensors: (lag, engine).

    约束与边界 / Rules & Edge Cases:
        仅 lag 对 new 可导，engine 脱离计算图。无效位即使为 NaN 也要输出零。
        Only lag tracks new. Detach engine and zero both outputs at invalid positions, even for NaNs.

    提示 / Hint:
        用两项之和检查有效位。 / Their sum must recover the full log ratio on valid tokens.
    """
    lag = (new - old.detach()).masked_fill(~mask, 0)
    engine = (old.detach() - rollout.detach()).masked_fill(~mask, 0)
    return lag, engine


def corrected_ppo_loss(new, old, rollout, mask, advantages, clip_eps, cap):
    """用逐词元 TIS 权重校正 PPO 损失。 / Correct PPO loss with token-level TIS weights.

    公式与步骤 / Formula & Steps:
        令 r = exp(lag)，w = min(exp(engine), cap)。只对 r 做 PPO 裁剪。
        For advantage A, use gain = min(r*A, clip(r, 1-clip_eps, 1+clip_eps)*A).
        Apply the upper-capped engine weight w to this gain, not to r before clipping.

    参数与形状 / Args & Shapes:
        [B,T]：三组动作对数概率、布尔动作掩码和优势；两个标量均为正。
        new, old, rollout, bool mask and advantages are [B,T]; clip_eps and cap are positive scalars.

    返回 / Returns:
        有效词元上的加权收益负均值。 / Scalar negative mean of w * gain over valid tokens.

    约束与边界 / Rules & Edge Cases:
        仅 new 接收梯度；忽略掩码外的 NaN。无有效动作时返回可导零。
        Only new gets gradients. Ignore masked NaNs; return a differentiable zero if no action is valid.

    提示 / Hint:
        回顾练习 29：权重不求导，分母是有效词元数而非权重之和。 / As in Exercise 29, detach TIS weights.
        Divide by the valid token count, not the sum of weights.
    """
    if not mask.any():
        return new[mask].sum()
    lag, engine = log_ratio_parts(new, old, rollout, mask)
    # Cap in log space before exponentiating; PPO clips only the lag.
    weights = engine.clamp(max=math.log(cap)).exp()
    gain = _clipped_gain(lag[mask], advantages.detach()[mask], clip_eps, clip_eps)
    return -(weights[mask] * gain).mean()


def off_policy_step(actor, engine, optimizer, prompt_ids, verify, generator, *,
                    attention_mask, max_new_tokens, epochs=2, cap=2., clip_eps=.2):
    """离策略更新。 / Run a corrected rollout and learner update.
    用独立采样引擎生成一次，更新前用训练模型冻结重算一次，每轮重新计分并更新。
    Left-padded prompts and bool attention_mask [B,P]. Use cached decoding as in 04. Under no_grad sample the engine at temperature 1 with the
    given generator, active rows only, EOS 0 included then zero padding to T=max_new_tokens.
    Call verify(ids, mask) once for [B] scores, broadcast over valid tokens as advantages.
    Rescore once with the initial actor under no_grad. Freeze both sets of log-probs.
    Each pass rescore with gradients and step on corrected_ppo_loss; never resample.
    返回脱图字典 / Detached dict: ids, mask, rollout, old, advantages [B,T], losses [epochs].
    Reject nonpositive horizon, epochs, cap or clip_eps before sampling.
    """
    if min(max_new_tokens, epochs, cap, clip_eps) <= 0:
        raise ValueError("Expected positive horizon, passes, cap and clip")
    with torch.no_grad():
        ids, mask, rollout = generate(engine, prompt_ids, attention_mask, max_new_tokens, 1., generator)
        rewards = verify(ids, mask).float()
        if not torch.isfinite(rewards).all():
            raise ValueError("Nonfinite score")
        advantages = rewards[:, None].expand_as(mask).masked_fill(~mask, 0)
        old = score(actor, prompt_ids, attention_mask, ids, mask, 1.)
    losses = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        new = score(actor, prompt_ids, attention_mask, ids, mask, 1.)
        loss = corrected_ppo_loss(new, old, rollout, mask, advantages, clip_eps, cap)
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    return dict(ids=ids, mask=mask, rollout=rollout, old=old, advantages=advantages,
                losses=torch.stack(losses))
