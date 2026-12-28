[简体中文](../../zh/part2-post-training/ch07_ppo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 07 · PPO: How Far Can We Reuse a Rollout?

> [!NOTE]
> **Core Question**: When we reuse an answer, what can a probability ratio correct and what does it miss?
>
> **Learning Goals**: Predict the clipping branch, distinguish KL values from gradients and build both training targets from GAE.
>
> **Prerequisites & Exercises**: Chapters 03–06; Exercises 09–12.
>
> **Est. Time**: 55 minutes.

## 1. Why This Matters: A Concrete Scenario

You have just run a full test suite on a batch of long code completions. A second update would save a round of testing. But the updated model may now start with a different algorithm, one whose prefixes never appeared in the batch.

Long answers are expensive to generate. Proximal Policy Optimization (PPO) takes several steps on one batch. After the first step those answers no longer come from the current policy. **What can a probability ratio correct, and what would only a fresh rollout reveal?**

## 2. Visual Intuition & Worked Example

![Figure 05: PPO plateaus for opposite advantage signs and the separate reference KL](../../../assets/figures/fig05_ppo_clipping_kl.svg)

Choose the panel by advantage sign, then move along the horizontal axis. The table gives slopes with respect to the ratio $r$, not model parameters. The KL below the panels uses a different comparison policy.

A token sampled at probability 0.10 now has probability 0.13, so $r=1.3$. With tolerance 0.2, PPO takes the smaller of raw and clipped gains. Cover the last column and predict which updates survive:

| $r$ | $A$ | $rA$ | $\mathrm{clip}(r,0.8,1.2)A$ | Local slope |
|---|---|---|---|---|
| 1.3 | 2 | 2.6 | 2.4 | 0 |
| 1.3 | -2 | -2.6 | -2.4 | -2 |
| 0.7 | 2 | 1.4 | 1.6 | 2 |
| 0.7 | -2 | -1.4 | -1.6 | 0 |

All four are outside the band; only two are flat. When a bad action becomes too likely, we still need a corrective gradient. Clipping the ratio alone would erase it.

## 3. Core Math & Algorithm Breakdown

### Why is the local correction strongest at the start?

Write $b=\pi_{\theta_{\mathrm{old}}}$ for the frozen rollout policy and $p=\pi_\theta$ for the learner. At prefix $s_t=(x,y_{\lt t})$, if $b$ covers the support of $p$, multiply and divide by $b$ inside the action sum:

```math
r_t=\frac{p(y_t\mid s_t)}{b(y_t\mid s_t)},\qquad
\mathbb{E}_{p}[f]=\mathbb{E}_{b}[r_tf],\qquad
\nabla_\theta r_t=r_t\nabla_\theta\log p(y_t\mid s_t).
```

With a frozen advantage as $f$, the unclipped surrogate gives a ratio-weighted score estimate. Initially $r_t=1$, but correct time weighting and an advantage estimate without gradient bias still matter.

Consider a **new** trajectory with a fixed initial distribution and zero terminal value. Discounted old TD residuals telescope: intermediate values cancel, leaving new return minus old initial value. Writing $\bar{A}(s)=\sum_a p(a\mid s)A^b(s,a)$ gives

```math
J(p)-J(b)=\mathbb{E}_{p}\left[\sum_{t=0}^{T-1}\gamma^t A^b(s_t,a_t)\right],
\quad
L_b=\sum_t\gamma^t\mathbb{E}_{s\sim d_t^b}[\bar{A}(s)].
```

```math
J(p)-J(b)-L_b=\sum_t\gamma^t\sum_s(d_t^p(s)-d_t^b(s))\bar{A}(s).
```

Both factors vanish at the rollout policy, so for smooth finite-horizon policies with exact advantages the error is locally second order. If newly common prefixes have worse local advantages, the old batch can be optimistic. There is no observed ratio to clip on a missing prefix.

### One-sided clipping and the joint objective

```math
F(r,A)=\min(rA,\mathrm{clip}(r,1-\epsilon,1+\epsilon)A).
```

Positive advantages give $A\min(r,1+\epsilon)$; negative ones reverse the inequality and give $A\max(r,1-\epsilon)$. The plateau gradient is zero, the active gradient is $rA\nabla_\theta\log p$, and the generalized gradient at a kink is their convex hull. This lower-bounds the unclipped sample gain, not the true return.

The textbook reward-level KL version maximizes this valid-token mean, with $V^{\star}$ denoting a frozen regression target here:

```math
\mathbb{E}_{t}[F(r_t,\hat{A}_{t})-c_1(V_\phi(s_t)-V_t^{\star})^2+c_2\mathcal{H}(p_t)],
\qquad V_t^{\star}=V_t^{\mathrm{old}}+A_t^{\mathrm{raw}}.
```

The exercises additionally clip the critic: set $v_c=v_0+\mathrm{clip}(v-v_0,-\epsilon,\epsilon)$ and minimize $\frac{1}{2}\max((v-V^{\star})^2,(v_c-V^{\star})^2)$. Taking the smaller gain and larger error both discount apparent improvements.

Full-vocabulary entropy $\mathcal{H}(p)=-\sum_v p(v)\log p(v)$ encourages exploration. Write $g=\nabla_\theta\log p$. Since $\mathbb{E}_ {p}[g]=\nabla_\theta 1=0$, the product rule gives $\nabla_\theta\mathcal{H}=-\mathrm{Cov}_ p(\log p,g)$. Entropy is task-blind; too much can dilute successful trajectories.

### k1/k2/k3 Estimator: Right value, right gradient?

The reference $q=\pi_{\mathrm{ref}}$ stays fixed across batches. At a fixed prefix with shared positive support, set $u=q/p$ and $\ell=-\log u$:

```math
k_1=\ell,\qquad k_2=\frac{1}{2}\ell^2,\qquad k_3=u-1-\log u.
```

A draw of $k_1$ can be negative; $k_2$ is a local quadratic approximation. Since $\log u\le u-1$ and $\mathbb{E}_ {p}[u]=1$, $k_3$ is nonnegative and, like $k_1$, unbiased for the value of $D_{\mathrm{KL}}(p \parallel q)$. Yet with the draw fixed, $\nabla_\theta u=-ug$, hence

```math
\mathbb{E}_{p}[\nabla_\theta k_3]=\mathbb{E}_{p}[(1-u)g]=-\mathbb{E}_{q}[g]
=\nabla_\theta D_{\mathrm{KL}}(q \parallel p).
```

```math
\nabla_\theta D_{\mathrm{KL}}(p \parallel q)=\mathbb{E}_p[(\ell+1)g]=\mathbb{E}_p[\ell g].
```

The difference is whether the sampling probabilities are differentiated. Adding $\beta k_3$ directly to the loss gives the first expected gradient on fresh draws. Subtracting $\beta\log(b/q)$ from rollout rewards and freezing them uses a log-ratio as a score weight at collection. Later epochs need reweighting to estimate current action expectations.

```text
ids, mask, log_b = cached_sample(actor, prompts, attention_mask)
v0 = freeze(prefix_values(critic, prompts, ids, mask, attention_mask))
reward = zeros_like(log_b)
if beta != 0:
    log_ref = frozen_reference_scores(prompts, ids, mask, attention_mask)
    reward = -beta * (log_b - log_ref)
add_scores_on_terminal_rows(reward, mask)
raw = masked_GAE(reward, v0, gamma, lambda, bootstrap)
target = freeze(v0 + raw)
A = freeze(whiten_valid(raw, eps=1e-8))
repeat epochs:
    for batch in prompt_batches:
        zero_grad()
        for chunk in split(batch):
            log_p, v, entropy = replay(chunk, compute_entropy=(c2 != 0))
            gain = F(exp(log_p - chunk.log_b), chunk.A)
            loss = -gain + c1 * clipped_value_loss(v, chunk.v0, chunk.target) - c2 * entropy
            backward(sum_valid(loss, chunk.mask) / count_valid(batch.mask))
        step()
```

| Comparison | What stays fixed? | Role in Exercise 11 |
|---|---|---|
| Current vs. rollout policy | Old log-probs for the whole rollout | Ratio for policy clipping |
| Rollout vs. reference policy | Both frozen when shaping rewards | k1 feeds GAE without a direct gradient |
| Current vs. old value | Old values and targets for the whole rollout | Clip around old values, measure error against targets |

## 4. Engineering Insights & Common Pitfalls

Use the four rows in Section 2 as a logging check: 4/4 are outside, but only 2/4 are flat. If both diagnostics read 1, check whether you discarded the raw ratio before multiplying by the advantage.

> [!WARNING]
> Clipping removes only a direct incentive. Other tokens, shared parameters and regularizers can still move probabilities. Track outside-band and flattened fractions separately; neither enforces a hard trust region.

> [!TIP]
> Build critic targets before whitening actor advantages with the valid-token population standard deviation. Match temperatures for sampling, replay and reference scoring. Freeze old log-probs for the batch, not just one epoch.

## 5. Hands-On Exercises & Self-Check

- [09_ppo.py](../../../exercises/09_ppo.py) · [Tests](../../../tests/test_09_ppo.py) · [Reference](../../../reference/09_ppo.py)
  `ppo_policy_loss`, `ppo_value_loss`, `masked_entropy`, `clip_fractions`
- [10_kl_estimators.py](../../../exercises/10_kl_estimators.py) · [Tests](../../../tests/test_10_kl_estimators.py) · [Reference](../../../reference/10_kl_estimators.py)
  `sampled_kl`, `shape_token_rewards`
- [11_ppo_step.py](../../../exercises/11_ppo_step.py) · [Tests](../../../tests/test_11_ppo_step.py) · [Reference](../../../reference/11_ppo_step.py)
  `ppo_step`
- [12_kl_gradients.py](../../../exercises/12_kl_gradients.py) · [Tests](../../../tests/test_12_kl_gradients.py) · [Reference](../../../reference/12_kl_gradients.py)
  `kl_objectives`, `reward_kl_surrogate`

### Implementation Checklist

**09, 10 and 12 · Check values and gradients separately.**

- 09: Take the negative mean of the smaller policy gain over N valid items and half the valid mean of the larger squared value error. Differentiate only current predictions. Exclude padding before vocabulary entropy; forbidden tokens have zero contribution and gradient. `clip_fractions` returns detached strict outside-band and flattened fractions, both over N. Zero advantage never counts as flattened.
- 10: Return detached `[B,T]` k1 and k3. Use `expm1` to preserve FP64 accuracy for small gaps. Subtract the KL penalty per token and add the score only at the last valid position. Detach rewards too. Allow gapped masks, ignore empty-row scores and zero even nonfinite padding.
- 12: Enumerate `[B,V]` logits, summing over vocabulary then averaging rows. Return forward KL, reverse KL and k3 with frozen outer sampling weights, in order. Always freeze the reference. In the reward surrogate freeze both sampling weights and `log q - log p` rewards; differentiate only the `log p` multiplying the reward.

### 11 · From One Rollout to Multiple PPO Epochs

**Inputs.** Implement each step independently with dropout off. Both `prompt_ids` and the required boolean `attention_mask` have shape `[B,P]`. Allow only left padding; reject empty or gapped prompts. Before sampling, raise `ValueError` unless `max_new_tokens` (T) is at least 1 and `temperature` (default 1) is finite and positive.

**Cached generation is required.** Under `no_grad`, call `prefill(ids, mask)`, then `decode(last_ids, mask, cache)` with only the newest IDs `[N,1]` and the full-prefix mask. Both return next logits `[N,V]` and a cache. Forward and sample only unfinished rows in order using `torch.multinomial(probs, 1, generator=generator)`. When rows finish, shrink with `select_cache(cache, local_indices)` using indices local to the current batch before decoding. Count the first EOS 0, then zero-pad to T with a false mask. Stop when all finish. Freeze the selected log-probabilities recorded during generation.

**Rewards and targets.** Sample one answer per prompt. Call `verify(ids, mask)` once for `[B]` scores and raise `ValueError` before updating for any nonfinite score actually used. Freeze prefix values. Subtract `beta` (default 0.1) times k1 (old minus reference log-probability) per token, matching reference temperature. Skip the reference (may be `None`) for `beta=0`. By default even the horizon is terminal: add the score at the final valid token and bootstrap from zero. Only with `bootstrap_truncated=True` and no EOS, ignore the score and bootstrap from the frozen value **after** the final token. EOS at the limit is still terminal.

Compute GAE backward (`gamma=1`, `lam=0.95`). Freeze old values plus raw GAE as targets. Whiten only actor advantages over the entire rollout's valid tokens by centering and dividing by population standard deviation plus `1e-8`. A singleton gives zero whitened advantage.

**Replay without a cache.** Keep prompts and responses fixed. Never resample or differentiate through generation. For every full forward, concatenate prompt and response masks, slice to input width and pass as `attention_mask=`. Position `P-1+t` predicts zero-based response token t. Divide policy logits by the same temperature in both passes. Compute probabilities, log-probabilities, scores and losses in FP32.

**Batched updates.** Before sampling require `epochs` (default 2) at least 1 and both mandatory sizes `mini_batch_size` and `micro_batch_size` to be positive integers counting prompts; otherwise raise `ValueError`. With `shuffle=True` (default false), use one `randperm` per epoch with the supplied generator. Keep old scores, advantages and value targets fixed. Clear gradients once per mini-batch. Per micro-batch make one differentiable batched teacher-forced forward per trainable model. Backpropagate each chunk sum divided by the same mini-batch denominator, then step once. For each epoch divide the sum of pre-step numerators by total mass, including partial batches.

One optimizer owns actor and critic. Both clips use `clip_eps=0.2`. Minimize policy loss plus value loss scaled by `value_coef=0.5` minus full-vocabulary entropy scaled by `entropy_coef=0.01`. Skip entropy at zero coefficient. Divide by the mini-batch's valid tokens: chunks of 2 and 6 tokens both divide by 8.

**Return a detached dictionary.** Response-only `ids`, boolean `mask`, `old_log_probs`, `rewards`, whitened `advantages` and `targets` are `[B,T]`, with masked entries zero. `losses` holds the weighted loss per epoch, shape `[epochs]`.

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 9
bash run-test 10
bash run-test 11
bash run-test 12
```

### Self-Check

1. Why does $r=1.3,A=-2$ retain a gradient without guaranteeing reentry into the band?

<details>
<summary>Show answer</summary>

The smaller gain is $-2.6$, with slope $-2$ in $r$. It favors a decrease, but the step size, shared parameters and other losses determine the next ratio. Nothing projects it into the interval.

</details>

2. In enumerated $k_3$, what changes if you freeze the denominator $p$ as well as the outer sampling weights?

<details>
<summary>Show answer</summary>

With only the outer weights frozen, $q/p$ still differentiates through the policy, yielding the gradient of $D_{\mathrm{KL}}(q\parallel p)$. Freezing the denominator removes the last gradient path without changing the value.

</details>

## 6. Summary & Further Reading

- An action ratio corrects a conditional distribution, not missing prefixes.
- Both the advantage sign and the direction of drift determine the plateau.
- Use raw GAE for value targets and whitened advantages for the actor. Freeze rollout statistics across epochs.

What if all you have is a set of labeled pairs? Chapter 08 derives DPO from a KL-regularized objective without online generation or a critic.

**Further reading**

[PPO](https://arxiv.org/abs/1707.06347) · [Truly Proximal Policy Optimization](https://arxiv.org/abs/1903.07940) · [Algorithm Index](../../../ALGORITHMS.md)

---

[Previous: 06](ch06_sft_midtraining.md) · [Tutorial Index](../README.md) · [Next: 08](ch08_dpo.md)
