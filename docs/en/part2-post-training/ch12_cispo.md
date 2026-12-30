[简体中文](../../zh/part2-post-training/ch12_cispo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 12 · CISPO: Clip the Weight, Keep the Gradient

> [!NOTE]
> **Core Question**: How can the same cap stop PPO but leave CISPO learning?
>
> **Learning Goals**: Trace both gradients, predict the effect of each advantage sign and implement replay.
>
> **Prerequisites & Exercises**: Chapters 7, 9 and 11; Exercise 24, with a review of 20.
>
> **Est. Time**: 35 minutes.

## 1. Motivation & Core Intuition

You are reading a training trace for a geometry problem. Only one of ten proofs draws a parallel line through the vertex. It passes. After one update, the probability of the token for “parallel” in that prefix jumps from 0.1 to 0.2. You replay the very same proof. Does that position still push the probability up?

With PPO-Clip, the answer depends on whether the objective has reached its flat branch. Clipped Importance Sampling Policy Optimization (CISPO), introduced in MiniMax-M1, makes a different choice: **cap the weight of the action while keeping its log-probability differentiable**.

Put the batch loss aside. Move the new log-probability a little to the right and watch what changes at this one position.

## 2. Visual Intuition & Worked Example

![Figure 08: RLVR objectives, with a detached clipped weight in the CISPO row](../../../assets/figures/fig08_rlvr_family_compare.svg)

Start one row from the bottom. GSPO uses a geometric mean to make one clipping decision for the response. In the CISPO row, zoom back in to one token. The `sg` wraps only the weight. Exercise 24 uses the valid action count for the figure's normalization constant.

Suppose this proof scores 1 and the other nine score 0. The group mean is 0.1 and the population standard deviation is 0.3. Ignoring the tiny numerical stabilizer, our advantage is $(1-0.1)/0.3=3$. Set the upper bound to 1.2. Compare the two objectives we would **maximize**:

```math
\begin{aligned}
r &= 0.2/0.1=2,\qquad w=\min(2,1.2)=1.2,\\
J_{\mathrm{PPO}} &= \min(2\cdot3,1.2\cdot3)=3.6,\\
J_{\mathrm{CISPO}} &= \mathrm{sg}(1.2)\cdot3\cdot\log 0.2.
\end{aligned}
```

PPO takes the smaller value, 3.6. Increase the probability slightly and the smaller value is still 3.6. CISPO **multiplies** the new log-probability by 3.6. That makes 3.6 the slope.

| Advantage | Selected PPO value | PPO slope in new log-probability | CISPO backward coefficient |
|---|---|---|---|
| 3 | 3.6 | 0 | 3.6 |
| −3 | −6 | −6 | −3.6 |

Now flip the sign. PPO takes the more negative value, −6, on the branch where the ratio still has a derivative. CISPO also softens this oversized correction in the opposite direction.

## 3. Mathematical Formulation & Algorithm

### Follow the Product Rule Through Stop-Gradient

Let $h_{it}=(x_i,y_{i,\lt t})$ and $\ell_{it}=\log\pi_\theta(y_{it}\mid h_{it})$. Freeze the old policy and advantages. Suppressing indices, set $a=1-\epsilon_{\mathrm{low}}$ and $b=1+\epsilon_{\mathrm{high}}$:

```math
r=e^{\ell-\ell_{\mathrm{old}}},\qquad w=\min(b,\max(a,r)),\qquad
J_{\mathrm{PPO}}=\min(rA,wA).
```

PPO uses $\nabla_\theta r=r\nabla_\theta\ell$ on its live branch. CISPO uses the objective below instead. The mask $m$ selects actions; $\mathrm{sg}$ returns its input unchanged but has zero backward derivative.

```math
J_{\mathrm{CISPO}}=\mathbb{E}\left[
\frac{\sum_{i,t}m_{it}\mathrm{sg}(w_{it})A_i\ell_{it}}
{\sum_{i,t}m_{it}}\right].
```

```math
\nabla_\theta J_{it}
=A_i\ell_{it}\underbrace{\nabla_\theta\mathrm{sg}(w_{it})}_{0}
+w_{it}A_i\nabla_\theta\ell_{it}.
```

The first term vanishes. The second explains the hand calculation. Each forward pass recomputes $w$ from the latest $r$, but this backward pass treats $w$ as constant. A finite difference that recomputes the weight on both sides will not generally reproduce that stop-gradient.

### Reading the Six Clipping Cases

With matched bounds, these are the multipliers of $A\nabla_\theta\ell$ (using the interior convention at equality).

| $A$ | $r$ | PPO-Clip | CISPO |
|---|---|---|---|
| $\gt 0$ | $r\lt a$ | $r$ | $a$ |
| $\gt 0$ | $a\le r\le b$ | $r$ | $r$ |
| $\gt 0$ | $r\gt b$ | 0 | $b$ |
| $\lt 0$ | $r\lt a$ | 0 | $a$ |
| $\lt 0$ | $a\le r\le b$ | $r$ | $r$ |
| $\lt 0$ | $r\gt b$ | $r$ | $b$ |

Read the sign first. With positive advantage the minimum selects the smaller ratio. Multiplication by a negative advantage reverses that ordering. CISPO never makes this branch choice.

With $a\gt 0$, clipping never cuts the gradient path for a nonzero advantage. MiniMax-M1 and the exercises use only an upper cap, equivalent to $a=0$, so tiny ratios stay tiny.

### Sample Once, Update Several Times

In this pseudocode each row index selects a whole prompt group. The old scores and advantages live outside both loops. Only replay scores change as the model updates. The minus sign turns ascent into a loss for gradient descent.

```python
ids, mask, old = rollout_without_grad()
scores = verify(ids, mask)
A = (scores - group_mean(scores)) / (population_std(scores) + 1e-6)
for epoch in range(epochs):
    for batch in prompt_batches(ids):
        optimizer.zero_grad()
        count = mask[batch].sum()
        for rows in micro_batches(batch):
            new = replay_log_probs(ids[rows])
            w = (new - old[rows]).exp().clamp_max(max_ratio).detach()
            gain = w * A[rows, :, None] * new
            loss = -gain[mask[rows]].sum() / count
            loss.backward()
        optimizer.step()
```

## 4. From Math to Code & Engineering Details

Split a mini-batch into two micro-batches with 2 and 8 valid actions. If their mean losses are 1 and 3, the correct result is $(2\cdot1+8\cdot3)/10=2.6$. Averaging the two means gives 2. Check this denominator before debugging clipping.

> [!WARNING]
> Without detach, differentiating $rA\ell$ inside the interval adds $rA\ell\nabla_\theta\ell$, potentially reversing the direction. Detaching the whole product cuts the very path you want.

> [!NOTE]
> When the policies match and the interval contains 1, the first policy gradients agree, not necessarily the loss values. Later steps can keep moving the probability. The cap bounds neither the actual ratio nor the full gradient norm.

> [!TIP]
> Ask which policies are compared and what is clipped. DAPO widens PPO's upper tolerance; GSPO clips a length-normalized sequence ratio; CISPO freezes a current-to-old weight. TIS in [Chapter 17.3](ch17c_rl_mismatch_sandboxes.md) corrects a different pair: training and inference engines at the same snapshot.

## 5. Hands-On Exercises & Self-Check

- Primary [24_cispo_step.py](../../../exercises/24_cispo_step.py) · [Tests](../../../tests/test_24_cispo_step.py) · [Reference](../../../reference/24_cispo_step.py)
- Revisit [20_rlvr_variants.py](../../../exercises/20_rlvr_variants.py) · [Tests](../../../tests/test_20_rlvr_variants.py) · [Reference](../../../reference/20_rlvr_variants.py)

### Implementation Checklist

1. **Validate.** Implement `cispo_step` independently with dropout off. Both `prompt_ids` and the required boolean `attention_mask` are `[B,P]`. Allow left padding only; reject empty or gapped prompts. Before sampling require `group_size` (G) at least 2, `max_new_tokens` (T) and `epochs` (default 2) at least 1, and finite positive `temperature` (default 1), or raise `ValueError`.
2. **Use cached generation.** Repeat each prompt and mask G times consecutively. Under `no_grad`, call `prefill`, then `decode` with only the latest IDs `[N,1]` and the entire prefix mask. On shrinkage call `select_cache` with local survivor indices first. Forward and sample only unfinished rows in order via `torch.multinomial(probs, 1, generator=generator)`. Keep the first EOS 0, zero-pad to T with a false mask and stop when all finish. Freeze generation-time `old_log_probs`.
3. **Fix advantages.** Call `verify(ids, mask)` once on responses `[B,G,T]`. Raise `ValueError` before updating for nonfinite `[B,G]` scores. Center per prompt, divide by population standard deviation plus `1e-6`, detach and broadcast to valid tokens.
4. **Replay.** Make one differentiable forward per micro-batch on fixed prompts and responses, without caching or resampling. Concatenate both masks, slice to input width and pass as `attention_mask=`. Read zero-based token t at `P-1+t`. Divide logits by the same temperature in both passes and use FP32 for probabilities, scores and losses.

- Exercise 20's `cispo_loss` takes `[N,T]` token inputs; only `new` gets gradients. Compare `informative_groups`, `dapo_loss`, `dr_grpo_loss`, `gspo_loss` and `overlong_penalty` to locate filtering, normalization and length penalties.

Required positive integers `mini_batch_size` and `micro_batch_size` count prompts. Keep groups intact. `shuffle` defaults to false; when enabled use one `randperm` per epoch with the supplied generator. Clear gradients and step once per mini-batch. In each chunk compute `w = exp(new - old).clamp_max(max_ratio).detach()` (default cap 1.2, no floor). Backpropagate the sum of `-w * A * new` over valid tokens divided by the entire mini-batch's valid token count. Only the explicit `new` carries gradients.

Return a detached dictionary: response-only `ids`, boolean `mask`, `old_log_probs` and `advantages` have shape `[B,G,T]` with masked entries zero. Each entry in `losses [epochs]` divides the epoch's total pre-step numerator by its total valid tokens, including partial batches.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 24
POSTTRAINLAB_TARGET=exercises bash run-test 20
```

### Self-Check

1. Why might a first-epoch slope test miss a clipping bug?

<details>
<summary>Show answer</summary>

When replay matches generation, $r=1$ and clipping has not engaged. Try $r=2$ with positive advantage: the PPO slope is zero and the CISPO slope is $1.2A$. Also test inside the interval to catch gradients flowing through the weight.

</details>

2. For $A\lt 0,r=0.1$, how would a floor of 0.8 differ from an upper cap alone?

<details>
<summary>Show answer</summary>

The floor gives $0.8A$ instead of $0.1A$ under a 1.2 cap alone. Both push down on the log-probability; the floor makes that signal eight times stronger.

</details>

## 6. Summary & Further Reading

- The advantage sign determines which side of the PPO minimum goes flat.
- CISPO freezes the clipped weight and differentiates the explicit log-probability.
- Keep rollout records fixed and normalize accumulated gradients over all valid actions in the mini-batch.

Our parallel line can receive a gradient again. But the verifier only approved the proof as a whole. Which step actually deserved encouragement? Chapter 13 asks a teacher to read the proof as the student wrote it.

**Further reading**

[MiniMax-M1](https://arxiv.org/html/2506.13585) · [MiniMax-M2.5](https://huggingface.co/MiniMaxAI/MiniMax-M2.5) · [Algorithm Index](../../../ALGORITHMS.md)

---

[Previous: 11](ch11_gspo.md) · [Tutorial Index](../README.md) · [Next: 13](ch13_opd.md)
