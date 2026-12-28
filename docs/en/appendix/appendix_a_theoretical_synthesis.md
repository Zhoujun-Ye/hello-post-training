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

## 1. Motivation & Core Intuition

Two implementations of a KL penalty can agree for every input and still produce different updates. A call to `detach()` leaves a tensor's value intact but removes one path through which a derivative would otherwise flow. When the policy both samples and scores an action, those paths have distinct mathematical meanings.

This appendix separates the coefficient multiplying each action's log-probability gradient from the gradient of a separate regularizer. A two-token vocabulary then lets us compute both the expected penalty and the expected update exactly, without sampling noise.

## 2. Visual Intuition & Worked Example

![Figure 14: KL directions and the mean gradients of three estimators with fixed sampling weights](../../../assets/figures/fig14_kl_divergences.svg)

Figure 14 uses $p$ for the trainable policy and $q$ for a fixed target. In the last row, the estimated value corresponds to reverse KL while the mean derivative corresponds to forward KL. The diagram below separates the action update from this additional gradient.

```mermaid
flowchart LR
    D["Data: actor, old policy or teacher"] --> M["Mask: which tokens are actions?"]
    M --> A["Credit: return, critic, siblings or teacher"]
    A --> W["Weight: reduction, ratio and gate"]
    W --> G["Actor gradient"]
    K["Separate KL loss: inspect detach points"] --> G
```

Consider responses of lengths 2 and 8 with unit advantages, unit ratios and open gates. Averaging the two response means allocates half the weight to each response. Dividing by its length gives $1/4$ per short-response token and $1/16$ per long-response token. Pooling all ten tokens gives each $1/10$. The fourfold difference in per-token weight disappears even though the rewards have not changed.

| Reduction | Per short token | Per long token | Total share, short vs long |
|---|---:|---:|---:|
| Average responses | 1/4 | 1/16 | 50%, 50% |
| Pool valid tokens | 1/10 | 1/10 | 20%, 80% |

Multiplying each coefficient by the corresponding length recovers the response totals. These are scalar weights; the norm of a sum of gradient vectors also depends on their alignment.

### Coefficients in twelve actor updates

For a batch of $G$ trajectories, let $L_i$ count action tokens, $N=\sum_i L_i$ and $Z$ denote a specified normalizer. Suppress indices on the token ratio $r$, geometric sequence ratio $s$ and sign-dependent gate $C$. Within a comparison group write $D_i=R_i-\bar{R}$ and, for nonconstant rewards, $H_i=D_i/\hat{\sigma}_ R$.

Each row describes one reduction convention. Multiply the credit by the per-action weight and the gradient of the sampled log probability, then sum over action positions. Separate regularizers add their own derivatives. A change of denominator changes the update even when the algorithm name stays the same.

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
| MT-GRPO / MT-GSPO | Episode credit shared across turns | Token $r$ or turn $s_{i,k}$ as below | Token or turn gate; optional $k_3$ |
| Tree-GRPO | Leaf z-scores within tree and prompt, summed | $rC(r)/Z$ on leaf actions | Token gate here; optional $k_3$ |
| GiGPO | Matched visits, $\hat{A}_ {i}^{\mathrm{ep}}+\omega\hat{A}_ {i,k}^{\mathrm{step}}$ | $rC(r)/Z$ on turn actions | Token gate here; optional $k_3$ |

For the multi-turn reductions of Chapter 22, let $n_{i,k}$ count action tokens in a nonempty turn and $U$ count all such turns. The two per-token weights are

```math
w_{i,t}^{\mathrm{token}}=\frac{r_{i,t}C(r_{i,t})}{N},
\qquad
w_{i,t}^{\mathrm{turn}}=\frac{s_{i,k}C(s_{i,k})}{U n_{i,k}}.
```

Chapter 23 distinguishes the **leaf** credit in Tree-GRPO from a local diagnostic comparing branch $v_b$ with parent $u$: $\hat{V}(v_b)-\hat{V}(u)$. The latter assigns a contrast to an edge. GiGPO instead matches visits within a task and broadcasts the combined advantage only to the corresponding turn. Neither grouping scheme alone fixes the denominator.

| Choice | What it buys | What to inspect first |
|---|---|---|
| REINFORCE vs GAE | Full returns avoid bootstrap error; a critic can reduce variance | Long-horizon noise vs critic bias at small $\lambda$ |
| PPO vs GRPO | Learned state values vs critic-free sibling comparisons | Stale data and clipping bias vs uniform groups, length and difficulty weighting |
| DAPO vs Dr. GRPO | Both remove per-response inverse length; only the latter also drops standardization | Filtered prompt mix vs fixed denominator and gradient scale |
| GSPO vs CISPO | Dampen isolated ratio spikes vs retain local gradient support | Opposite shifts cancel vs no hard trust-region stop |
| OPD vs multi-turn outcome credit | Dense token distinctions vs direct task outcomes | Noisy teacher gaps vs unrelated turns rewarded together |
| Tree-GRPO vs GiGPO | Controlled forks vs reuse of recorded visits | Unequal tree sizes vs sparse or mismatched anchors |

## 3. Mathematical Formulation & Algorithm

### A. From an objective to a score-function estimator

For fixed reward and environment dynamics, differentiate the trajectory probability via $\nabla P_\theta=P_\theta\nabla\log P_\theta$. Only policy factors contribute to the log derivative. With history $h_{i,t}$ including observations, define $g_{i,t}=\nabla_\theta\log\pi_\theta(z_{i,t}\mid h_{i,t})$. The sampled actor ascent direction is

```math
\hat{g}(\theta)=\sum_{i=1}^G\sum_{t=1}^{|z_i|}
m_{i,t}\thinspace w_{i,t}(\theta)\thinspace\hat{A}_{i,t}\thinspace g_{i,t}.
```

This expression is an **ascent direction**, excluding critic losses, separate regularizers and full-vocabulary distillation. The mask has $m=1$ on policy actions and zero on prompts and tool outputs. Those inputs remain part of the history.

To reproduce this direction locally by gradient descent, use $-\sum m\thinspace\mathrm{sg}[w\hat{A}]\log\pi_\theta$, where $\mathrm{sg}$ denotes stop-gradient. The coefficient is frozen because it already includes the result of differentiating the original objective. Freezing a PPO ratio **before** differentiating the clipped gain would instead remove its dependence on the policy.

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

### C. KL divergences and sampled statistics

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

### D. Differentiating an expectation and averaging derivatives

For any differentiable statistic $k_\theta(y)$ on this vocabulary, the product rule separates the two paths:

```math
\begin{aligned}
\nabla_\theta\sum_y p(y)k_\theta(y)
&=\sum_y k_\theta(y)\nabla_\theta p(y)+\sum_y p(y)\nabla_\theta k_\theta(y)\\
&=\mathbb E_p[k_\theta g]+\mathbb E_p[\nabla_\theta k_\theta].
\end{aligned}
```

The first term accounts for changes in **which token is drawn**. The second accounts for changes in **the statistic at that token**. Ordinary backpropagation through a recorded token ID retains only the second term. Enumerating the vocabulary with detached outer probabilities reproduces that mean derivative exactly.

For $k_1$, the surviving derivative is $g$, whose mean is zero. For $k_2$, differentiating the square gives $dg$, precisely the reverse-KL gradient in expectation. Agreement of gradients here does not imply agreement of values.

For the third statistic, $\log u\le u-1$ implies $k_3\ge0$. Since $\mathbb{E}_ p u=\sum q=1$, its expected value is $B$. However, $\nabla u=-ug$ and $\nabla d=g$, so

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

## 4. From Math to Code & Engineering Details

The following experiment varies only the outer probability weights. The mask selects valid decision positions, **not** vocabulary entries. The second position stands for padding and contributes neither value nor gradient.

```python
logits = torch.tensor([[0.8, 0.2], [0.5, 0.5]]).log().requires_grad_()
valid = torch.tensor([True, False])
logp = logits.log_softmax(-1)
p = logp.exp()
logq = torch.full_like(p, 0.5).log()
d = logp - logq
k3 = torch.expm1(-d) + d             # q / p - 1 + d
live = (p * k3).sum(-1)[valid].mean()
fixed = (p.detach() * k3).sum(-1)[valid].mean()
g_live, = torch.autograd.grad(live, logits, retain_graph=True)
g_fixed, = torch.autograd.grad(fixed, logits)
print(live.item(), fixed.item(), g_live[0, 0], g_fixed[0, 0])
```

Both values are about 0.1927 nats. The first-logit derivatives are about 0.2218 and 0.3000, respectively. Detaching the inner probability as well would invalidate the comparison. The vocabulary sum computes an expectation at each prefix; only then do we average over valid positions.

With stale samples the outer $p$ becomes a behavior distribution. Neither $\mathbb{E}_ p g=0$ nor the cancellation of $p$ against $q/p$ applies unchanged. Clipping an action ratio does not restore the distribution of prefixes.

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

In Chapter 28 the verified teacher supplies fixed sampling weights. Its likelihood objective therefore differentiates only the student's log probability, as in the forward-KL row.

**Further reading**

[GAE](https://arxiv.org/abs/1506.02438) · [PPO](https://arxiv.org/abs/1707.06347) · [DeepSeekMath](https://arxiv.org/abs/2402.03300) · [DAPO](https://arxiv.org/abs/2503.14476) · [GSPO](https://arxiv.org/abs/2507.18071) · [GiGPO](https://arxiv.org/abs/2505.10978) · [Approximating KL Divergence](https://joschu.net/blog/kl-approx.html)

[Algorithm index](../../../ALGORITHMS.md)

---

[Previous: 29](../part4-rsi/ch29_rsi_grounding_limits.md) · [Tutorial Index](../README.md) · [Repository Home](../../../README_EN.md)
