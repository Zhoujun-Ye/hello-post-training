[简体中文](../../zh/part2-post-training/ch07_ppo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 07 · PPO: Reusing Rollouts with a Clipped Objective

> [!NOTE]
> **Core Question**: When we reuse an answer, what can a probability ratio correct and what does it miss?
>
> **Learning Goals**: Predict the clipping branch, distinguish KL values from gradients and build both training targets from GAE.
>
> **Prerequisites & Exercises**: Chapters 03–06; Exercises 09–12.
>
> **Est. Time**: 55 minutes.

## 1. Motivation & Core Intuition

You have just run a full test suite on a batch of long code completions. A second update would save a round of testing. But the updated model may now start with a different algorithm, one whose prefixes never appeared in the batch.

Long answers are expensive to generate. Proximal Policy Optimization (PPO) takes several steps on one batch. After the first step those answers no longer come from the current policy. **What can a probability ratio correct, and what would only a fresh rollout reveal?**

Suppose the original model writes a loop nine times out of ten and uses recursion once. After an update it chooses recursion four times out of ten. Consider two questions. Given a recursive function header, how likely is the model to supply the right base case? Starting from a blank file, how likely is it to reach that header in the first place?

Replaying a recursive solution lets us compare the models at exactly the same header. Even a perfect correction of the next choice would still leave us with a batch in which only about a tenth of the programs reached that point. This distinction between choosing an action and reaching a prefix is where PPO makes its approximation.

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

In the second row, clipping would report a gain of −2.4 instead of −2.6. That would hide part of the deterioration. Taking the smaller number keeps −2.6, so the optimizer still has a reason to reduce the ratio. In the first row, by contrast, the objective declines to pay for the extra improvement from 1.2 to 1.3.

## 3. Mathematical Formulation & Algorithm

### Importance sampling at a fixed prefix

Write $b=\pi_{\theta_{\mathrm{old}}}$ for the frozen rollout policy and $p=\pi_\theta$ for the learner. At prefix $s_t=(x,y_{\lt t})$, if $b$ covers the support of $p$, multiply and divide by $b$ inside the action sum:

```math
\sum_a p(a\mid s_t)f(s_t,a)
=\sum_a b(a\mid s_t)\frac{p(a\mid s_t)}{b(a\mid s_t)}f(s_t,a).
```

Both sides condition on exactly the same prefix. The right side can be estimated from old actions. The denominator stays fixed during an update, so only the numerator needs a derivative:

```math
r_t=\frac{p(y_t\mid s_t)}{b(y_t\mid s_t)},\qquad
\mathbb{E}_{p}[f]=\mathbb{E}_{b}[r_tf],\qquad
\nabla_\theta r_t=r_t\nabla_\theta\log p(y_t\mid s_t).
```

With a frozen advantage as $f$, the unclipped surrogate gives a ratio-weighted score estimate. Initially $r_t=1$, but correct time weighting and an advantage estimate without gradient bias still matter.

### The performance difference lemma and prefix visitation

To see what the approximation leaves out, first compute the actual difference in expected returns. Index from zero and include time in the finite-horizon state. Early endings can be padded with absorbing states that pay zero. Follow a trajectory of the **new policy** but evaluate each transition with the exact value of the **old policy**:

```math
\delta_t^b=R_{t+1}+\gamma V^b(s_{t+1})-V^b(s_t).
```

Do not take expectations yet. Write $V_t=V^b(s_t)$ and line up the first three discounted residuals:

```math
\begin{aligned}
\delta_0^b &= R_1 + \gamma V_1 - V_0,\\
\gamma\delta_1^b &= \gamma R_2 + \gamma^2 V_2 - \gamma V_1,\\
\gamma^2\delta_2^b &= \gamma^2 R_3 + \gamma^3 V_3 - \gamma^2 V_2.
\end{aligned}
```

The next-state value added in the first row is subtracted in the second with precisely the same discount. Every interior value cancels this way. Only the endpoints survive:

```math
\sum_{t=0}^{T-1}\gamma^t\delta_t^b
=\sum_{t=0}^{T-1}\gamma^tR_{t+1}-V^b(s_0)+\gamma^T V^b(s_T).
```

Terminal value is zero. Both policies start from the same initial distribution, so the first two terms on the right have expectations $J(p)$ and $-J(b)$. On the left, condition first on the state and action. Once these are known, the same environment supplies the reward and next state regardless of who chose the action. Thus

```math
\mathbb{E}[\delta_t^b\mid s_t,a_t]
=Q^b(s_t,a_t)-V^b(s_t)=A^b(s_t,a_t).
```

This gives the performance difference lemma on the left below. Let $d_t^p,d_t^b$ denote the two state distributions at time $t$ and write $\bar{A}(s)=\sum_a p(a\mid s)A^b(s,a)$. Average actions under the new policy but take prefixes from the old data, and we obtain the surrogate on the right:

```math
J(p)-J(b)=\mathbb{E}_{p}\left[\sum_{t=0}^{T-1}\gamma^t A^b(s_t,a_t)\right],
\quad
L_b=\sum_t\gamma^t\mathbb{E}_{s\sim d_t^b}[\bar{A}(s)].
```

Write the left expression in the same order, averaging actions first and prefixes second. The inner averages are identical. Subtraction leaves the change in prefix probability times the average advantage there:

```math
J(p)-J(b)-L_b=\sum_t\gamma^t\sum_s(d_t^p(s)-d_t^b(s))\bar{A}(s).
```

When the policies coincide the visitation difference vanishes. So does the other factor: averaging the old advantage under the old policy gives zero at every prefix. Under a small parameter perturbation each factor changes to first order at most. Their product is therefore second order. This reasoning assumes smooth policies, a finite horizon and exact advantages. If newly common prefixes have worse local advantages, the old batch can be optimistic. There is no observed ratio to clip on a missing prefix.

Return to recursion. If the new policy has average advantage −0.2 at the recursive header, that prefix contributes $(0.4-0.1)(-0.2)=-0.06$ to the error before discounting. A larger old batch can measure the old frequency of one tenth more precisely without making this error disappear.

### One-sided clipping and the joint objective

The unclipped surrogate has a local justification, not a guarantee far from the starting policy. PPO assigns each sample two candidate gains and maximizes the more conservative one:

```math
F(r,A)=\min(rA,\mathrm{clip}(r,1-\epsilon,1+\epsilon)A).
```

For positive $A$, the smaller product comes from the smaller ratio. Below the lower limit the original ratio is smaller, so it survives. Only the upper limit creates a plateau. The result is $A\min(r,1+\epsilon)$.

For negative $A$, multiplication reverses the ordering. Choosing the smaller product now means choosing the larger ratio, giving $A\max(r,1-\epsilon)$. Only the lower limit creates a plateau this time.

The direct gradient is zero on a plateau and $rA\nabla_\theta\log p$ on the active branch. At a kink the one-sided derivatives differ; the generalized gradient is their convex hull. Taking the minimum guarantees only that we do not overstate this sample’s unclipped gain. The visitation error from the previous section remains, so this is not a lower bound on true return.

We can now connect the GAE of Chapter 05 to this objective. Suppose two steps remain and the last transition is terminal. Use rewards that already include the reference KL penalty to compute TD residuals with the old values. There is no later residual at the last step. One step earlier we carry the final residual back with weight $\gamma\lambda$:

```math
A_{T-1}^{\mathrm{raw}}=\delta_{T-1}^b,\qquad
A_{T-2}^{\mathrm{raw}}=\delta_{T-2}^b+\gamma\lambda\delta_{T-1}^b.
```

Use the raw advantages twice. For the critic they correct the old predictions. For the actor their whitened versions determine which actions to encourage or discourage. Combine policy gain, value error and an entropy bonus, then maximize the average over valid tokens. Here $V^{\star}$ denotes a frozen regression target:

```math
\mathbb{E}_{t}[F(r_t,\hat{A}_{t})-c_1(V_\phi(s_t)-V_t^{\star})^2+c_2\mathcal{H}(p_t)],
\qquad V_t^{\star}=V_t^{\mathrm{old}}+A_t^{\mathrm{raw}}.
```

Suppose the old value is 0.4 and raw GAE is 0.3. The critic fits 0.7. With a batch mean advantage of 0.5 and standard deviation 0.2, the actor instead sees approximately −1 after whitening. A result can beat the old prediction in reward units and still fall below the batch average. Adding −1 back to 0.4 would give −0.6 in mismatched units.

The exercises additionally clip the critic: set $v_c=v_0+\mathrm{clip}(v-v_0,-\epsilon,\epsilon)$ and minimize $\frac{1}{2}\max((v-V^{\star})^2,(v_c-V^{\star})^2)$. Taking the smaller gain and larger error both discount apparent improvements.

Full-vocabulary entropy $\mathcal{H}(p)=-\sum_v p(v)\log p(v)$ encourages exploration. Write $g=\nabla_\theta\log p$. Since $\mathbb{E}_ {p}[g]=\nabla_\theta 1=0$, the product rule gives $\nabla_\theta\mathcal{H}=-\mathrm{Cov}_ p(\log p,g)$. Entropy is task-blind; too much can dilute successful trajectories.

### The reference policy, KL estimates and gradient direction

The reference $q=\pi_{\mathrm{ref}}$ stays fixed across batches. At a fixed prefix with shared positive support, set $u=q/p$ and $\ell=-\log u$:

```math
k_1=\ell,\qquad k_2=\frac{1}{2}\ell^2,\qquad k_3=u-1-\log u.
```

A draw of $k_1$ can be negative; $k_2$ is a local quadratic approximation. Since $\log u\le u-1$ and $\mathbb{E}_ {p}[u]=1$, $k_3$ is nonnegative and, like $k_1$, unbiased for the value of $D_{\mathrm{KL}}(p \parallel q)$. To check the value claim, average the extra term $u-1$ under the current policy:

```math
\mathbb{E}_p[u-1]=\sum_a p(a)\frac{q(a)}{p(a)}-\sum_a p(a)
=\sum_a q(a)-1=0.
```

A zero mean does not imply a zero derivative inside a fixed draw. The reference stays fixed but the denominator moves, so $\nabla_\theta u=-ug$.

Here is the calculation with the sampled action held fixed and $g=\nabla_\theta\log p$. The first line differentiates both variable terms inside the sample. The second uses the zero mean of the score and changes measure using $pu=q$. The third differentiates only the model in the denominator because the reference is fixed.

```math
\begin{aligned}
\nabla_\theta k_3 &= -ug+g=(1-u)g,\\
\mathbb{E}_p[(1-u)g] &= 0-\sum_a p(a)u(a)g(a)=-\mathbb{E}_q[g],\\
-\mathbb{E}_q[g] &= \nabla_\theta\sum_a q(a)\log\frac{q(a)}{p(a)}
=\nabla_\theta D_{\mathrm{KL}}(q \parallel p).
\end{aligned}
```

Thus sampling first and backpropagating through the sample value gives the **forward KL** gradient on average:

```math
\mathbb{E}_{p}[\nabla_\theta k_3]=\mathbb{E}_{p}[(1-u)g]=-\mathbb{E}_{q}[g]
=\nabla_\theta D_{\mathrm{KL}}(q \parallel p).
```

If we differentiate the expectation itself, the outer probabilities move too. The product rule reveals the missing term:

```math
\nabla_\theta\sum_a p(a)k_3(a)
=\mathbb{E}_p[k_3 g]+\mathbb{E}_p[\nabla_\theta k_3].
```

Substitute $k_3=u-1+\ell$. The $ug$ and constant multiples of $g$ cancel pointwise, leaving $\ell g$. Direct differentiation of **reverse KL** agrees:

```math
\nabla_\theta D_{\mathrm{KL}}(p \parallel q)=\mathbb{E}_p[(\ell+1)g]=\mathbb{E}_p[\ell g].
```

The difference is whether the sampling probabilities are differentiated. Adding $\beta k_3$ directly to the loss gives the first expected gradient on fresh draws. Subtracting $\beta\log(b/q)$ from rollout rewards and freezing them uses a log-ratio as a score weight at collection. Later epochs need reweighting to estimate current action expectations.

### One rollout and several updates

It helps to draw a line just before the first parameter update. After that point we can recompute current predictions, but the record of what generated the data must not change.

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

## 4. From Math to Code & Engineering Details

Turn the table in Section 2 into a differentiation experiment. Each valid cell represents a separate local comparison; the last column is padding. Treat the new log-probabilities as leaves so we can inspect each contribution before it passes through the network.

```python
import torch

mask = torch.tensor([[True, True, False], [True, True, False]])
old = torch.full((2, 3), 0.10).log()
new = torch.tensor([[.13, .13, 0.], [.07, .07, 0.]]).log().requires_grad_()
adv = torch.tensor([[2., -2., 0.], [2., -2., 0.]])
r = (new[mask] - old.detach()[mask]).exp()       # [N]
a = adv.detach()[mask]
gain = torch.minimum(r * a, r.clamp(.8, 1.2) * a)
loss = -gain.sum() / mask.sum()
grad, = torch.autograd.grad(loss, new)
expected = torch.tensor([[0., .65, 0.], [-.35, 0., 0.]])
torch.testing.assert_close(grad, expected)
```

The second row of the table has slope −2. Why does the code give +0.65? Going from gain to loss reverses the sign. Going from ratio to log-probability multiplies by the derivative of the exponential, 1.3. Finally the four valid positions share the weight, giving $2(1.3)/4=0.65$. Splitting the computation into two microbatches would leave the denominator at four.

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

An old recursive solution is still useful because we can compare next actions at exactly the same function header. That is also its limitation: even a perfect comparison there cannot tell us how often the new policy reaches that header. PPO’s one-sided plateau removes the incentive to pursue further sample gains without guaranteeing a return improvement. The reference KL measures a separate departure, from a fixed model rather than the last rollout policy.

What if all you have is a set of labeled pairs? Chapter 08 derives DPO from a KL-regularized objective without online generation or a critic.

When reading PPO alongside Truly Proximal Policy Optimization, distinguish “this term has zero gradient” from “the updated ratio must lie in the interval.” The four rows in Section 2 establish only the former, and only in certain cases.

[PPO](https://arxiv.org/abs/1707.06347) · [Truly Proximal Policy Optimization](https://arxiv.org/abs/1903.07940) · [Algorithm Index](../../../ALGORITHMS.md)

---

[Previous: 06](ch06_sft_midtraining.md) · [Tutorial Index](../README.md) · [Next: 08](ch08_dpo.md)
