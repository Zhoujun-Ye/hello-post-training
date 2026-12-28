"""11. PPO 训练步 / PPO Update Step

Tutorial ZH: ../docs/zh/part2-post-training/ch07_ppo.md
Tutorial EN: ../docs/en/part2-post-training/ch07_ppo.md

概览 / Overview
    用同一批在线采样数据训练策略和价值模型。
    Train the policy and critic on one fixed batch of on-policy responses.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 11
验证参考解 / Check solution: POSTTRAINLAB_TARGET=reference bash run-test 11
"""
from typing import Callable

import math

import torch
from torch import Generator, Tensor, nn
from torch.optim import Optimizer

from ._rollout import generate, optimize, replay, score


def ppo_step(actor: nn.Module, critic: nn.Module, reference: nn.Module | None, optimizer: Optimizer,
             prompt_ids: Tensor, verify: Callable[[Tensor, Tensor], Tensor], generator: Generator,
             *, max_new_tokens: int, temperature: float = 1., bootstrap_truncated: bool = False,
             epochs: int = 2, beta: float = .1, gamma: float = 1., lam: float = .95,
             clip_eps: float = .2, value_coef: float = .5, entropy_coef: float = .01,
              attention_mask=None, use_cache=False,
              mini_batch_size=None, micro_batch_size=None, shuffle=False) -> dict[str, Tensor]:
    """采样一次，在固定数据上做多轮 PPO 更新。
    Collect one rollout and perform multiple passes of PPO updates on it.

    公式与步骤 / Formula & Steps
        1. 无梯度自回归采样最多 T 步，冻结所选词元的旧对数概率和前缀价值。
           Sample autoregressively without gradients for up to T steps. Freeze selected
           log-probs at generation time and snapshot prefix values before updating.
        2. 每个有效词元扣除 beta * k1，在末个有效位置加终局评分。
           Use sampled k1 = log p_old - log p_ref. Add the terminal score only
           at the last valid token, on top of the per-token penalty -beta * k1.
        3. 用折扣 gamma 和迹衰减 lam 反向计算 GAE。价值目标用原始优势，策略用白化优势。
           对全批有效词元减均值，除以总体标准差加 1e-8。
           Compute GAE backwards with discount gamma and trace decay lam. Freeze
           targets = old values + raw GAE. Center actor advantages over all valid
           tokens and divide by population std + 1e-8.
        4. 每轮保留完整前缀，批量教师强制回放固定回答；每个 mini-batch 开始时清空梯度。
           Each time, teacher-force the fixed prompt and response in one differentiable
           batched forward per trainable model. Preserve full prefixes; never resample
           or backpropagate through generation. Clear gradients once per mini-batch.
        5. 对有效词元取均值，策略和价值共用 clip_eps，熵覆盖整个词表。
           策略取裁剪前后较小的收益，价值损失取裁剪前后较大平方误差的一半。
           Minimize clipped PPO policy loss + value_coef * clipped value loss
           - entropy_coef * full-vocabulary entropy over valid tokens. Take the smaller
           of clipped and unclipped policy gains. Use clip_eps
           around ratio 1 and around old values; take half the larger of the
           unclipped and clipped squared value errors.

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
        因果模型 / Causal outputs: actor and frozen reference logits [N,L,V] (N = current batch size),
        critic prefix values [B,L,1]. optimizer 同时更新 / owns actor and critic.
        T = max_new_tokens. 每步按原顺序仅对未结束行前向并抽样，全结束即停。EOS 0 有效，其后补零且掩码为假。
        Forward and sample only unfinished rows in original order. Stop when none remain.
        Keep EOS 0; pad later positions to T with zeros and a false mask. Use
        torch.multinomial(probs, 1, generator=generator).
        仅调用一次 / Call verify(ids, mask) once for scores [B].

    返回 / Returns
        脱离计算图的字典 / Dict of detached tensors:
        [B,T] ids (仅回答 / responses only), mask (bool), old_log_probs, rewards,
        advantages (白化 / whitened), targets; [epochs] losses (每轮加权 / weighted per epoch).
        填充处清零。Zero masked rollout entries.

    约束与边界 / Rules & Edge Cases
        beta=0 时跳过参考模型（可传 None），entropy_coef=0 时跳过熵计算。
        Skip reference (may be None) for beta=0 and skip entropy for entropy_coef=0.
        独立实现，不导入前题答案。Implement from scratch without earlier solutions.
        保留首个 EOS (0)，屏蔽后续词元；默认到达上限即终止，终止时自举值为零。
        Include the first EOS (0), mask padding. By default the horizon is
        terminal. All terminals, including EOS at the horizon, bootstrap from zero.
        若 bootstrap_truncated=True 且无 EOS，忽略评分，用最后一个词元之后的冻结价值自举。
        Only with bootstrap_truncated=True and no EOS, ignore the score and
        bootstrap from the frozen critic AFTER the final token.
        采样和回放时策略与参考 logits 均除以 temperature；关闭 dropout。
        Divide both policies' logits by temperature for sampling and replay.
        即使模型输出 fp16/bf16，概率、评分和损失也用 float32。
        Assume deterministic forwards (dropout off). Compute probabilities,
        scores and losses in float32 even for fp16/bf16 outputs.
        以下情况抛出 ValueError / Raise ValueError for max_new_tokens < 1,
        epochs < 1, or nonfinite/nonpositive temperature. 更新前拒绝非有限的有效评分。
        Raise ValueError before updating for any nonfinite score actually used.

    提示 / Hint
        位置 P-1+t 预测回答词元 t。Position P-1+t predicts response token t.
        单个有效词元的白化优势为零。A singleton has zero whitened advantage.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected positive finite temperature")
    if epochs < 1 or max_new_tokens < 1:
        raise ValueError("Expected positive epochs and horizon")

    with torch.no_grad():
        ids, mask, old = generate(actor, prompt_ids, attention_mask, max_new_tokens,
                                  temperature, generator, use_cache)
        snapshot = replay(critic, prompt_ids, attention_mask, ids, mask, final=True)[..., 0]
        values = snapshot[:, :-1].masked_fill(~mask, 0)
        truncated = ~ids.eq(0).any(1) & bootstrap_truncated
        scores = verify(ids, mask).float().masked_fill(truncated, 0)
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite verifier score")
        rewards = torch.zeros_like(old)
        if beta != 0:
            ref = score(reference, prompt_ids, attention_mask, ids, mask, temperature)
            rewards = -beta * (old - ref)
        rewards.scatter_add_(1, mask.sum(1, keepdim=True) - 1, scores[:, None])

        raw = torch.zeros_like(values)
        # Only unfinished rows carry the post-token value into the final GAE residual.
        next_value = snapshot[:, -1].masked_fill(~truncated, 0)
        trace = 0.
        for t in reversed(range(max_new_tokens)):
            delta = rewards[:, t] + gamma * next_value - values[:, t]
            trace = delta + gamma * lam * trace
            raw[:, t] = trace
            next_value = values[:, t]
        # Whitening changes units, so form value targets before scaling actor credit.
        targets = values + raw
        std, mean = torch.std_mean(raw[mask], correction=0)
        advantages = ((raw - mean) / (std + 1e-8)).masked_fill(~mask, 0)

    def numerator(ix):
        attn = None if attention_mask is None else attention_mask[ix]
        args = prompt_ids[ix], attn, ids[ix], mask[ix]
        valid = mask[ix]
        logits = replay(actor, *args)[valid] / temperature
        logp = logits.log_softmax(-1)
        new = logp.gather(1, ids[ix][valid].unsqueeze(1)).squeeze(1)
        ratio = (new - old[ix][valid]).exp()
        credit = advantages[ix][valid]
        policy = -torch.minimum(ratio * credit, ratio.clamp(1-clip_eps, 1+clip_eps) * credit).sum()
        current = replay(critic, *args)[..., 0][valid]
        previous = values[ix][valid]
        target = targets[ix][valid]
        clipped = previous + (current - previous).clamp(-clip_eps, clip_eps)
        value = .5 * torch.maximum((current - target).square(), (clipped - target).square()).sum()
        loss = policy + value_coef * value
        if entropy_coef != 0:
            entropy = -(logp.exp() * logp.masked_fill(logp.isneginf(), 0)).sum()
            loss = loss - entropy_coef * entropy
        return loss

    losses = optimize(optimizer, numerator, mask.sum(1), epochs,
                      mini_batch_size, micro_batch_size, shuffle, generator)
    return dict(ids=ids, mask=mask, old_log_probs=old, rewards=rewards,
                advantages=advantages, targets=targets, losses=losses)
