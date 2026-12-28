[简体中文](../../zh/appendix/appendix_a_theoretical_synthesis.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README_EN.md)

# Appendix A · A Unified Guide to Post-Training Objectives and Gradients

> [!NOTE]
> **Core Question**: How can two losses report the same KL but backpropagate different gradients?
>
> **Learning Goals**: Trace one action through masking, credit, reduction and clipping. Check KL gradients on a tiny vocabulary.
>
> **Prerequisites & Exercises**: Chapters 3, 7, 9 and 22; revisit Exercise 12.
>
> **Est. Time**: 50 minutes.

## 1. Why This Matters: A Concrete Scenario

You refactor a KL penalty. The scalar matches to six decimal places, but the first optimizer step moves a logit by a different amount. The only change was a `detach()`.

Before comparing algorithm names, ask **who sampled the data, what distinguished the actions, and which factors still receive gradients?** This appendix gives two ways to audit an implementation: trace the coefficient of each token score, then verify the KL gradient on a tiny vocabulary.

## 2. Visual Intuition & Worked Example

![Figure 14: KL directions and the mean gradients of three estimators with fixed sampling weights](../../../assets/figures/fig14_kl_divergences.svg)

At the top, the fitted policy p tries to match a frozen target q. Now read the last row: the value estimates reverse KL but the gradient points to forward KL. To see why, first trace the factors multiplying a single token.

```mermaid
flowchart LR
    D["Data: actor, old policy or teacher"] --> M["Mask: which tokens are actions?"]
    M --> A["Credit: return, critic, siblings or teacher"]
    A --> W["Weight: reduction, ratio and gate"]
    W --> G["Actor gradient"]
    K["Separate KL loss: inspect detach points"] --> G
```

Imagine two responses of lengths 2 and 8. With equal advantages, unit ratios and active gates, response averaging assigns each short token $1/4$ and each long token $1/16$. Token averaging gives every token $1/10$. Before looking at a single reward change, we already know that the relative weight per token changed by a factor of four. These are coefficients, not gradient norms.

| Reduction | Per short token | Per long token | Total share, short vs long |
|---|---:|---:|---:|
| Average responses | 1/4 | 1/16 | 50%, 50% |
| Pool valid tokens | 1/10 | 1/10 | 20%, 80% |

Multiply each coefficient by its response length and check that the two totals sum to one. In the algorithm tables below, first locate the denominator, then identify which factors change with the parameters.

### Twelve actor updates at a glance

Read the next two tables together. $G$ counts trajectories, $L_i$ counts actions, $N=\sum_i L_i$, $Z$ is a chosen normalizer. Suppress indices on token ratio $r$, geometric sequence ratio $s$ and directional gate $C$. Write $D_i=R_i-\bar{R}$, $H_i=D_i/\hat{\sigma}_ R$ for nonconstant groups. All rows mask non-actions.

| Method | Data and credit | Weight per action | Gate and regularization |
|---|---|---|---|
| REINFORCE | Fresh return $G_{i,t}-b(s_{i,t})$ | $1/G$ | None; optional regularization |
| Actor-Critic / GAE | Fresh TD trace from $V_\phi$ | $1/G$ | None; optional entropy |
| PPO | Old rollouts, token GAE | $rC(r)/N$ | Symmetric token gate; KL in reward or loss |
| GRPO | Sibling outcomes $H_i$ | $rC(r)/(G L_i)$ | Symmetric token gate; direct $k_3$ penalty |
| DAPO | Filtered mixed groups, $H_i$ | $rC(r)/N$ | Wider upper gate; no reference KL |
| Dr. GRPO | Sibling outcomes $D_i$ | $rC(r)/(G L_{\max})$ | Symmetric token gate; optional $k_3$ |
| GSPO | Group advantage $\hat{A}_ i$ | $sC(s)/(G L_i)$ | Sequence gate; optional $k_3$ |
| CISPO | Group advantage $\hat{A}_ i$ | $\mathrm{sg}[\mathrm{clip}(r,l,h)]/Z$ | Cap weight, no hard stop; optional $k_3$ |
| OPD | Student prefixes, $\log\pi_{\mathrm{teacher}}-\log\pi_\theta$ | Fresh or clipped student weight | Token rule; implicit reverse KL |
| MT-GRPO / MT-GSPO | One episode advantage across turns | Masked token $r$ or turn $s_{i,k}$ with reduction | Token or turn; optional $k_3$ |
| Tree-GRPO | Branch $v_b$ vs parent $u$: $\hat{V}(v_b)-\hat{V}(u)$ | Masked branch token ratio with reduction | Token or turn; optional $k_3$ |
| GiGPO | Independent revisits, $\hat{A}_ {i}^{\mathrm{ep}}+\omega\hat{A}_ {i,k}^{\mathrm{step}}$ | Masked token ratio with reduction | Token or turn; optional $k_3$ |

| Choice | What it buys | What to inspect first |
|---|---|---|
| REINFORCE vs GAE | Full returns avoid bootstrap error; a critic can reduce variance | Long-horizon noise vs critic bias at small $\lambda$ |
| PPO vs GRPO | Learned state values vs critic-free sibling comparisons | Stale data and clipping bias vs uniform groups, length and difficulty weighting |
| DAPO vs Dr. GRPO | Both remove per-response inverse length; only the latter also drops standardization | Filtered prompt mix vs fixed denominator and gradient scale |
| GSPO vs CISPO | Dampen isolated ratio spikes vs retain local gradient support | Opposite shifts cancel vs no hard trust-region stop |
| OPD vs multi-turn outcome credit | Dense token distinctions vs direct task outcomes | Noisy teacher gaps vs unrelated turns rewarded together |
| Tree-GRPO vs GiGPO | Controlled forks vs no explicit branching | Self-inclusion in parent baseline vs sparse equivalent-state revisits |

## 3. Core Math & Algorithm Breakdown

### A. From objective to Score-Function Estimator

For fixed reward and environment dynamics, differentiate the trajectory probability via $\nabla P_\theta=P_\theta\nabla\log P_\theta$. Only policy factors contribute to the log derivative. With history $h_{i,t}$ including observations, define $g_{i,t}=\nabla_\theta\log\pi_\theta(z_{i,t}\mid h_{i,t})$. The sampled actor ascent direction is

```math
\hat{g}(\theta)=\sum_{i=1}^G\sum_{t=1}^{|z_i|}
m_{i,t}\thinspace w_{i,t}(\theta)\thinspace\hat{A}_{i,t}\thinspace g_{i,t}.
```

This is **already a gradient**, excluding critic losses, separate regularizers and full-vocabulary distillation. $m=1$ on assistant actions, zero on prompts and tool outputs. Mask the score, not the context. A local loss reproducing the direction under gradient descent is $-\sum m\thinspace\mathrm{sg}[w\hat{A}]\log\pi_\theta$, where $\mathrm{sg}$ means Stop-Gradient. Do not apply that detach to the live ratio in a PPO objective before deriving its gradient.

**Credit.** At a fixed state $\mathbb{E}_ \pi g=\nabla\sum_a\pi(a)=0$, so subtracting an action-independent baseline preserves the mean, though a poor baseline can raise variance. GAE uses

```math
\delta_t=R_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t),\qquad
\hat{A}_{t}=\sum_{j\ge0}(\gamma\lambda)^j\delta_{t+j}.
```

At $\lambda=1$ the intermediate values telescope, leaving the return minus the baseline at a true terminal with zero bootstrap. Smaller $\lambda$ leaves intermediate critic errors. For independent siblings, $D_i=\frac{G-1}{G}(R_i-\bar{R}_ {-i})$ exactly. Inclusive centering thus shrinks the leave-one-out signal uniformly for fixed $G$; dividing by group standard deviation adds a **sample-dependent** scale.

### B. Importance Ratio and the clipping gate

```math
r_{i,t}=\frac{\pi_\theta(z_{i,t}\mid h_{i,t})}{\pi_{\mathrm{old}}(z_{i,t}\mid h_{i,t})},\qquad
s_i=\exp\left(\frac{1}{L_i}\sum_t m_{i,t}\log r_{i,t}\right).
```

For fixed $A$ and bounds $l=1-\epsilon_{\mathrm{low}},h=1+\epsilon_{\mathrm{high}}$, maximize $\min(rA,\mathrm{clip}(r,l,h)A)$. Since $\nabla r=rg$, its gradient away from the kinks is $rC(r)Ag$. The gate closes only for $(A\gt 0,r\gt h)$ or $(A\lt 0,r\lt l)$.

| $r=1.4$, bounds $[0.8,1.2]$ | PPO coefficient before reduction | CISPO coefficient before reduction |
|---|---|---|
| $A=+1$ | 0 | 1.2 |
| $A=-1$ | -1.4 | -1.2 |

For GSPO, $\nabla s_i=(s_i/L_i)\sum_t m_{i,t}g_{i,t}$ explains the length factor. Ratios 2 and 0.5 yield $s_i=1$: the sequence gate sees no change. A single ratio corrects actions at a fixed prefix, not how often that prefix occurs. With shared dynamics and adequate support, the trajectory ratio is $\prod_t r_{i,t}^{m_{i,t}}$, **not** its geometric mean.

### C. KL Taxonomy: two directions, three statistics

Use Exercise 12 notation throughout: $p=\pi_\theta$ is current, $q$ is frozen, $u=q/p$, $d=\log p-\log q=-\log u$, $g=\nabla_\theta\log p$. Assume common positive support, a fixed prefix and fresh samples. Unlike $r$, $u$ puts the **current policy in the denominator**. The table gives loss gradients, not ascent directions.

| Objective or statistic | Value in expectation | Gradient with respect to policy parameters |
|---|---|---|
| Forward KL $F$ | $D_{\mathrm{KL}}(q \parallel p)$ | $-\mathbb{E}_ q g$ |
| Reverse KL $B$ | $D_{\mathrm{KL}}(p \parallel q)$ | $\mathbb{E}_ p[dg]$ |
| $k_1=d$ | $B$ | $0$ |
| $k_2=d^2/2$ | $\mathbb{E}_ p[d^2]/2$ | $\mathbb{E}_ p[dg]$ |
| $k_3=u-1+d$ | $B$ | $\mathbb{E}_ p[(1-u)g]=\nabla F$ |

The first two rows differentiate the exact divergences. The last three average derivatives of the statistic **holding sampling weights fixed**. These are not three new divergences. $k_1$ can be negative; $k_2$ is nonnegative but only a local approximation in value since $e^{-d}-1+d=d^2/2+O(d^3)$.

**Derive the first two rows.** In $F=\sum q\log q-\sum q\log p$, the first term is constant. In $B=\sum p d$, the product rule gives

```math
\nabla F=-\sum_y q(y)g(y),\qquad
\nabla B=\sum_y p(y)d(y)g(y)+\sum_y p(y)g(y)=\mathbb{E}_p[dg].
```

Forward KL penalizes missing target mass (SFT, RFT); reverse KL penalizes putting mass where the target is tiny (RLHF regularization, OPD). With unrestricted capacity both minimize at $p=q$. Coverage and mode seeking describe pressures under constraints, not guarantees about Pass@k.

**Why the last row flips direction.** Since $\log u\le u-1$, $k_3\ge0$. Since $\mathbb{E}_ p u=\sum q=1$, its expected value is $B$. But $\nabla u=-ug$ and $\nabla d=g$, so

```math
\nabla\sum_y\mathrm{sg}[p(y)]k_3(y)
=\mathbb{E}_p[(1-u)g]=\mathbb{E}_p g-\mathbb{E}_q g=\nabla F.
```

Remove the detach and the missing score term $\mathbb{E}_ p[k_3 g]$ returns, restoring $\nabla B$. Alternatively, put $\log q-\log p$ into a frozen reward and negate the ascent surrogate for minimization:

```math
L_{\mathrm{reward}}=-\sum_y\mathrm{sg}[p(y)]\mathrm{sg}[-d(y)]\log p(y),
\qquad \nabla L_{\mathrm{reward}}=\mathbb{E}_p[dg]=\nabla B.
```

Its scalar need not equal $B$. For $p=(0.8,0.2)$ and $q=(0.5,0.5)$, the first-logit forward gradient is $p_1-q_1=0.3$; the reverse gradient is $0.8\cdot0.2\log4\approx0.222$. Direct fixed-sample $k_3$ gives the first, reward shaping the second.

## 4. Engineering Insights & Common Pitfalls

> [!WARNING]
> Stale samples replace the outer $p$ by a behavior distribution. Neither $\mathbb{E}_ p g=0$ nor cancellation of $p$ against $q/p$ can be used unchanged. A clipped action ratio does not restore the full prefix distribution. Measure realized KL and sign-specific clipping separately.

> [!TIP]
> For uniformly failing groups, branch at a shared prefix with equal remaining budgets. If outcomes differ, improve credit assignment. If every branch fails, test the continuation policy and verifier first. Equal final scores need not imply equal teacher feedback.

> [!NOTE]
> Forward KL cannot supply a missing demonstration. Unregularized RLVR optimizes expected reward, not imitation of a teacher. A closed clip gate blocks one local term, not parameter movement from other tokens.

## 5. Hands-On Exercises & Self-Check

Revisit exercise 12 · [12_kl_gradients.py](../../../exercises/12_kl_gradients.py) · [Tests](../../../tests/test_12_kl_gradients.py) · [Worked answer](../../../reference/12_kl_gradients.py)

### Exercise 12: check the value and gradient separately

Enumerate all tokens in `[B,V]` with finite moderate logits. Use log-softmax, sum over vocabulary, then average over rows. In `kl_objectives(logits, reference)` return forward, reverse and sampled $k_3$ in that order. Freeze the reference throughout; in the third term detach the sampling probabilities only, not the live $p$ in $u$. No Monte Carlo is needed.

In `reward_kl_surrogate(logits, reference)`, freeze both sampling weights and rewards, leaving only the final log probability live. Use `torch.autograd.grad` on fresh graphs to check three equalities: $k_3$ value vs reverse, $k_3$ gradient vs forward, reward-loss gradient vs reverse. Use unequal distributions; at equality all gradients vanish and a broken implementation can look right.

Pass unnormalized logits for both arguments. When starting from probabilities, take their logs first. `reward_kl_surrogate` returns a single scalar, again summing over the vocabulary before averaging the batch. Check that `reference` receives no gradient even if its input requires one.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 12
POSTTRAINLAB_TARGET=reference bash run-test 12
```

### Self-check

1. At $r=0.6$, $A\gt 0$ and bounds $[0.8,1.2]$, why does PPO still update the token? Which weight does CISPO use?

<details>
<summary>Show answer</summary>

A positive advantage calls for increasing the action probability. At 0.6 the unclipped term is smaller, so PPO keeps the factor 0.6. CISPO instead multiplies the advantage by the detached lower bound 0.8.

</details>

2. Why can finite differences that recompute the sampling weights disagree with autograd on detached $k_3$? Which weights must stay numerically fixed during the perturbation?

<details>
<summary>Show answer</summary>

Recomputing the outer probabilities differentiates the full reverse KL. Save the original sampling weights and reference distribution, then recompute only the current probabilities inside the statistic. For the reward surrogate, also hold rewards fixed.

</details>

## 6. Summary & Further Reading

- Identify the sampling distribution and action mask before tracing credit, reduction, ratios and gates.
- PPO can cut off a local gradient, CISPO caps its weight and GSPO shares a gate across a sequence.
- At a fixed prefix with fresh, detached sampling weights, the third statistic estimates reverse KL in value but forward KL in mean gradient.

Revisit Chapter 28: with a fixed verified teacher, whose distribution weights the student’s likelihood terms?

**Further reading**

[GAE](https://arxiv.org/abs/1506.02438) · [PPO](https://arxiv.org/abs/1707.06347) · [DeepSeekMath](https://arxiv.org/abs/2402.03300) · [DAPO](https://arxiv.org/abs/2503.14476) · [GSPO](https://arxiv.org/abs/2507.18071) · [GiGPO](https://arxiv.org/abs/2505.10978) · [Approximating KL Divergence](https://joschu.net/blog/kl-approx.html)

[Algorithm index](../../../ALGORITHMS.md)

---

[Previous: 29](../part4-rsi/ch29_rsi_grounding_limits.md) · [Tutorial Index](../README.md) · [Repository Home](../../../README_EN.md)
