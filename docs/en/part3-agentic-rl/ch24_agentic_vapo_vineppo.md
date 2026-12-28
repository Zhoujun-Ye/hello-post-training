[简体中文](../../zh/part3-agentic-rl/ch24_agentic_vapo_vineppo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 24 · Turn-Level Value Estimation: VAPO and VinePPO

> [!NOTE]
> **Core Question**: How can predictions and fresh branches each measure the value of a diagnostic?
>
> **Learning Goals**: Work through turn GAE, separate bootstrap and trace boundaries and estimate the cost of Monte Carlo branching.
>
> **Prerequisites & Exercises**: Chapters 5, 18 and 23; Exercise 37.
>
> **Est. Time**: 45 minutes.

## 1. Why This Matters: A Concrete Scenario

A diagnostic returns no reward, but reveals the exact failing line. **How much better are our prospects now?** If repeated states are scarce, we can predict the value on each side of a turn or measure it with fresh continuations. Both keep the terminal verifier fixed. Paying a bonus for diagnostics changes what the agent is trying to maximize.

Pause at `parser.py:42`. The collector cuts the run here and the next entry starts a different issue. Shift the value array by one and the diagnostic may get credit just because **the next task is easy**. Mark the boundaries before doing any arithmetic.

## 2. Visual Intuition & Worked Example

Consider a three-turn repair with no discount. Values along the solid path are critic estimates **before** each action. The last node is a true terminal state.

```mermaid
flowchart TD
    A["Before diagnosis: V = 0.2"] -->|"Locate bug, reward 0"| B["Before edit: V = 0.6"]
    B -->|"Edit, reward 0"| C["Before test: V = 0.5"]
    C -->|"Pass, reward 1"| D["True terminal: V = 0"]
    A -.-> E["Before: four runs, 1, 0, 0, 0"]
    B -.-> F["After: four runs, 1, 1, 0, 1"]
    E --> G["VinePPO: mean 0.25 to 0.75"]
    F --> G
```

Follow the solid path. Add the reward to the next value, then subtract the current one. Diagnosis gives $0+0.6-0.2=0.4$. The three one-step surprises are $0.4,-0.1,0.5$. The edit looks risky locally, yet the final test passes. How far should that last surprise travel? At $\lambda=0.5$ the edit gets $-0.1+0.5(0.5)=0.15$ and diagnosis gets $0.4+0.5(0.15)=0.475$. The critic's verdict can be revised without giving every turn the same score.

Now take the dotted paths. One of four continuations passes before diagnosis and three pass after, giving $3/4-1/4=0.5$. This separate sample estimates a one-step change. It need not match the critic’s 0.4 TD residual or the 0.475 that also uses later residuals.

## 3. Core Math & Algorithm Breakdown

### Turn-Level GAE: two different stopping rules

Let $V_k=V_\phi(h_k)$ estimate discounted future reward. For one complete episode with $V_{T+1}=0$, temporal-difference residuals give

```math
\delta_k=r_k+\gamma V_{k+1}-V_k,\qquad
\hat{A}_{k}(\lambda)=\sum_{\ell=0}^{T-k}(\gamma\lambda)^\ell\delta_{k+\ell}
=\delta_k+\gamma\lambda\hat{A}_{k+1}(\lambda).
```

At $\lambda=0$ only the next prediction matters for the bootstrap. This usually lowers variance, but a systematic error after a particular action can steer the actor. At $\lambda=1$, define $G_k=\sum_{\ell=0}^{T-k}\gamma^\ell r_{k+\ell}$. Shift the positive value sum by one index:

```math
\hat{A}_{k}(1)=G_k+\sum_{m=1}^{T-k+1}\gamma^m V_{k+m}
-\sum_{m=0}^{T-k}\gamma^m V_{k+m}
=G_k+\gamma^{T-k+1}V_{T+1}-V_k.
```

Every interior prediction cancels. At true termination this leaves $G_k-V_k$ (0.8 for diagnosis above). Even an inaccurate **fixed, action-independent** baseline contributes zero in expectation to the on-policy score gradient, since $\mathbb{E}[\nabla_\theta\log\pi_\theta(a\mid h)\mid h]=0$. This is a gradient statement, not a guarantee that the baseline predicts well. Long returns still carry Monte Carlo noise.

### Ask two questions before reset

A training row need not be an episode. Let $b_k$ permit bootstrapping and $c_k$ permit carrying the next residual backwards. Use the value of the actual next observation, before a reset:

```math
\hat{A}_{k}=r_k+\gamma b_k V_k^{\mathrm{next}}-V_k+\gamma\lambda c_k\hat{A}_{k+1},
\qquad Y_k=V_k+\hat{A}_k.
```

| Boundary | $b_k$ | $c_k$ | Why |
|---|---:|---:|---|
| Ordinary turn | 1 | 1 | Same trajectory continues |
| True termination | 0 | 0 | No future reward |
| Time-limit truncation | 1 | 0 | Future exists; next row entry may be a reset |
| Nonterminal window end | 1 | 0 | No next residual in this window |

### VAPO: train the predictor before trusting it

Freeze $\pi_0$, collect complete rollouts, and fit the critic to observed returns before the first actor update. Otherwise a random jump between two untrained predictions can masquerade as progress. **Decoupled GAE** then assigns different jobs to the two traces:

```math
\lambda_{\mathrm{critic}}=1,\quad
\mathcal{L}_{\mathrm{critic}}(\phi)=\frac{1}{2}\mathbb{E}\left[\sum_{k=1}^T(V_\phi(h_k)-G_k)^2\right],
\qquad \hat{A}_{k}^{\mathrm{actor}}=\hat{A}_{k}(\lambda_{\mathrm{actor}}).
```

On complete episodes the critic sees the terminal reward discounted by $\gamma$ without extra attenuation by $\lambda$. The actor can use a shorter, length-adaptive trace with $\lambda_{\mathrm{actor}}\lt 1$ to control variance. In the example, the first critic target is 1, not $0.2+0.475$. Broadcast 0.475 only to the first action's tokens, never to the returned log.

### VinePPO: Monte Carlo Branch Value

Restore a boundary $s$ and draw $K$ independent continuations under the same old policy $\pi$ and budget. Average **all** returns, not the best one. Linearity and zero conditional covariance give

```math
\hat{V}(s)=\frac{1}{K}\sum_{j=1}^K G^{(j)},\qquad
\mathbb{E}[\hat{V}(s)\mid s]=\frac{1}{K}\sum_j V^\pi(s)=V^\pi(s).
```

```math
\mathrm{Var}(\hat{V}\mid s)
=\frac{K\sigma_s^2+\sum_{i\ne j}\mathrm{Cov}(G^{(i)},G^{(j)}\mid s)}{K^2}
=\frac{\sigma_s^2}{K}.
```

The first identity only needs the right mean for each draw. The final variance step needs zero covariance. Copy a run four times and the average still exists, but precision does not improve.

For binary returns $\sigma_s^2=p_s(1-p_s)\le1/4$. Halving the worst-case standard error from 0.25 to 0.125 takes 16 instead of 4 continuations. At each evaluated boundary that costs $O(K)$ rollouts.

Use fresh baseline branches independent of the action being scored. Condition on the next state first to replace its sample mean with its true value:

```math
\mathbb{E}[r+\gamma\hat{V}(s')-\hat{V}(s)\mid s,a]
=\mathbb{E}[r+\gamma V^\pi(s')\mid s,a]-V^\pi(s)
=Q^\pi(s,a)-V^\pi(s).
```

For example, one pass in four before diagnosis and three in four after gives an estimated gain of 0.5 at zero reward and unit discount. Reusing the scored action as a forced first step in **every** baseline branch would estimate $Q^\pi(s,a)$ instead of $V^\pi(s)$.

### Process rewards: change the scorecard

```math
\tilde{r}_{k}=r_k+\alpha_{\mathrm{PRM}}r_k^{\mathrm{proc}}(h_k,a_k,o_k).
```

This changes both returns and TD targets. A potential difference $\gamma\Phi(h_{k+1})-\Phi(h_k)$ telescopes to a fixed initial offset with zero terminal potential. A bonus per test call does not: six redundant calls at 0.2 each can beat a unit reward for a fix without bonuses when undiscounted. PRIME learns implicit process signals from outcome labels, but learning a proxy does not guarantee this cancellation.

## 4. Engineering Insights & Common Pitfalls

- [ ] Test termination and truncation on the same final observation. Only termination zeros its value.
- [ ] Set the first reward after reset to a huge number. Earlier episode advantages must not change.
- [ ] Record policy version, snapshot, remaining budget and random stream for each branch.

> [!WARNING]
> A faithful fork includes workspace files, tool state and remaining budget. More branches from an incorrectly restored snapshot only reduce variance around the wrong value.

> [!TIP]
> Test truncation with $r=0$, $V=0.3$, next value 0.8 and $\gamma=1$. Expect advantage 0.5 at truncation versus $-0.3$ at termination, regardless of the next episode's reward.

## 5. Hands-On Exercises & Self-Check

### Exercise 37: From token boundaries to turn targets

[37_agentic_values.py](../../../exercises/37_agentic_values.py) · [Tests](../../../tests/test_37_agentic_values.py) · [Reference](../../../reference/37_agentic_values.py)

- 37a `turn_gae`: scan unpadded `[B,T]` windows backwards. Return detached advantages and lambda-return targets, in that order. Use `next_values`, not a shifted `values` array.
- 37b `vine_prefix_values`: reduce valid `[B,S]` returns to detached `[B]` means. Each prefix has at least one valid continuation.
- 37c `split_actor_critic_targets`: return detached actor advantages using the supplied `actor_lam` and critic targets using 1. Keep both boundary rules. No adaptive schedule or value pretraining is requested.

**37d `extract_turn_values(critic, batch)`.** On a batch from 31, call `critic(ids, attention_mask=...)` once under `no_grad` for `[B,L,1]` causal prefix values. Read just before each action span and at the last token of its following observation. Return detached float32 `(values, next_values)`, both `[B,K]`. Zero padded turns and terminal next values. Keep the final observation value at truncation; never read right padding.

**Interface check.** 37d can include padding; 37a and 37c take unpadded `[B,T]` windows. Select valid turns before connecting them. The second output is `advantages + values` in 37a but `values + GAE(1)` in 37c. Keep policy and budget fixed within each row in 37b.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 37
```

### Self-Check

**Check 1.** Which term survives telescoping at a nonterminal window end, and why?

<details>
<summary>Show answer</summary>

The term $\gamma^{T-k+1}V_{T+1}$ survives. The next residual is unavailable, but the future has not ended. Bootstrap from the actual observation before reset.

</details>

**Check 2.** If branches share identical random draws, which part of the $1/K$ proof breaks?

<details>
<summary>Show answer</summary>

The covariance sum cannot be dropped. With identical random returns the mean has variance $\sigma_s^2$, the same as one independent sample.

</details>

## 6. Summary & Further Reading

- Termination blocks bootstrap; either end flag stops the trace.
- A VAPO-style split lets actor and critic use different trace lengths.
- VinePPO estimates the mean continuation, not the best branch.

When branches are expensive, can we reuse yesterday’s only win? Chapter 25 replays it without distorting today’s baseline.

[VAPO](https://arxiv.org/abs/2504.05118) · [VinePPO](https://arxiv.org/abs/2410.01679) · [PRIME](https://arxiv.org/abs/2502.01456) · [ALGORITHMS.md](../../../ALGORITHMS.md)

---

[Previous · 23](ch23_agentic_tree_gigpo.md) · [Tutorial Index](../README.md) · [Next · 25](ch25_agentic_replay_hybrid.md)
