[简体中文](../../zh/part1-foundations/ch05_nstep_gae.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 05 · Multi-Step Returns and GAE

> [!NOTE]
> **Core Question**: How much of the final outcome should travel back to an early token?<br>
> **Learning Goals**: Derive GAE from multi-step returns, separate two sources of bias and implement a boundary-aware backward scan.<br>
> **Prerequisites & Exercises**: Chapters 03–04 and geometric series. Complete Exercise 05.<br>
> **Est. Time**: 50 min

## 1. Why This Matters: A Concrete Scenario

Chapter 04 left us with an odd trace. The answer passed, yet the second token got a one-step advantage of $-0.1$. Send half the final surprise of $+0.4$ back one step and the estimate becomes $-0.1+0.5\cdot0.4=+0.1$. **Same answer, same rewards, opposite sign.**

One-step TD trusts the critic after one token. Monte Carlo waits for the entire answer. What if the critic is shaky near the start, but the sampled ending is noisy too? We can **choose how far to follow the sample** before switching back to prediction. Generalized Advantage Estimation (GAE) combines many such choices in one backward pass.

## 2. Visual Intuition & Worked Example

<img src="../../../assets/figures/fig03_td_gae_spectrum.svg" width="100%" alt="GAE combines different horizons with decaying weights between one-step TD and a complete Monte Carlo return.">

This time read the paths in the middle. At each square you could stop and borrow the critic's forecast, or wait for another observed reward. The horizon $n$ specifies how many steps to take. The parameter $\lambda$ controls how much each horizon counts in the mixture.

### Forward view: stop at three different places

Reuse Chapter 04's response with rewards $(0,0,1)$, prefix values $(0.4,0.7,0.6,0)$ and $\gamma=1$. At the first token the three possible stopping points give three different answers:

| Horizon | Observed rewards | Bootstrap | Return | Advantage after subtracting 0.4 |
| --- | --- | ---: | ---: | ---: |
| 1 | 0 | 0.7 | 0.7 | 0.3 |
| 2 | 0 + 0 | 0.6 | 0.6 | 0.2 |
| 3 or more | 0 + 0 + 1 | 0 | 1.0 | 0.6 |

With $\lambda=0.5$, stop after one step with weight 0.5, after two with 0.25, and assign **all remaining weight** 0.25 to the complete return. The mixed advantage is $0.5(0.3)+0.25(0.2)+0.25(0.6)=0.35$. The corresponding value target is $0.35+0.4=0.75$.

### Backward view: pass half the surprise back

There is a shortcut. Use the TD errors $(0.3,-0.1,0.4)$ and read from right to left:

1. $\hat{A}_ 3=0.4$
2. $\hat{A}_ 2=-0.1+0.5\cdot0.4=0.1$
3. $\hat{A}_ 1=0.3+0.5\cdot0.1=0.35$

The match is exact, not a numerical coincidence. We will derive it twice, once by canceling values and once by counting how often each residual enters the mixture.

## 3. Core Math & Algorithm Breakdown

### An n-step return leaves only two boundary values

Write $V_t=V_\phi(S_t)$ before token $t$. For a complete episode of length $T$, extend rewards and values by zero for indices beyond $T$. For any integer $n\ge1$, observe $n$ rewards, discount the remaining prediction by $n$ steps, then subtract the starting value:

```math
G_t^{(n)}=\sum_{k=0}^{n-1}\gamma^k r_{t+k}+\gamma^n V_{t+n},
\qquad \hat{A}_t^{(n)}=G_t^{(n)}-V_t.
```

Set $\delta_t^V=r_t+\gamma V_{t+1}-V_t$. For two steps, the positive $\gamma V_{t+1}$ in the first error cancels the negative one in the second:

```math
\delta_t^V+\gamma\delta_{t+1}^V
=r_t+\gamma V_{t+1}-V_t+\gamma r_{t+1}+\gamma^2 V_{t+2}-\gamma V_{t+1}.
```

Insert the numbers: $(0.7-0.4)+(0.6-0.7)=0.6-0.4=0.2$. The intermediate forecast 0.7 appears in both parentheses with opposite signs.

For $n$ steps shift the positive value sum by one. Every index from 1 to $n-1$ appears with both signs:

```math
\sum_{\ell=0}^{n-1}\gamma^\ell\delta_{t+\ell}^V
=\sum_{\ell=0}^{n-1}\gamma^\ell r_{t+\ell}
+\sum_{j=1}^n\gamma^j V_{t+j}-\sum_{j=0}^{n-1}\gamma^j V_{t+j}
=G_t^{(n)}-V_t.
```

This telescoping identity gives TD(0) at $n=1$ and $G_t-V_t$ for $n\ge T-t+1$. With bounded values on an infinite discounted horizon, $\gamma^n V_{t+n}$ also vanishes as $n$ grows.

### From a mixture of horizons to a sum of residuals

For $0\le\lambda\lt 1$, define $w_n=(1-\lambda)\lambda^{n-1}$. These geometric weights sum to one. Substitute the telescoping identity into GAE:

```math
\hat{A}_{t}^{\mathrm{GAE}}=\sum_{n=1}^\infty w_n\hat{A}_{t}^{(n)}
=\sum_{n=1}^\infty w_n\sum_{\ell=0}^{n-1}\gamma^\ell\delta_{t+\ell}^V.
```

A residual at lag $\ell$ appears only when $n\ge\ell+1$. Its total horizon weight is the probability of reaching that far:

```math
\sum_{n=\ell+1}^\infty w_n=(1-\lambda)\lambda^\ell\sum_{j=0}^\infty\lambda^j
=\lambda^\ell.
```

This explains the apparently different coefficients in our two calculations. At $\lambda=0.5$, the weight for **exactly two steps** is 0.25. The weight for **at least two steps** is 0.5. The second residual appears in every horizon of at least two steps, so the backward scan uses 0.5.

Bounded rewards and values bound the absolute residuals by some $C$. When $\gamma\lambda\lt 1$, summing absolute contributions costs at most $C/(1-\gamma\lambda)$, justifying the change of order. For a complete finite episode the residuals stop at $T$. Thus

```math
\hat{A}_{t}^{\mathrm{GAE}}=\sum_{\ell=0}^\infty(\gamma\lambda)^\ell\delta_{t+\ell}^V.
```

Split off lag zero and shift the rest by one. For complete responses the backward recurrence is

```math
\hat{A}_{t}=\delta_t^V+\gamma\lambda\hat{A}_{t+1},
\qquad \hat{A}_{T+1}=0.
```

At $\lambda=0$ only the immediate TD error remains. At $\lambda=1$ use the limit or finite recursion, not a literal substitution into the geometric weights. Telescoping yields the MC advantage on complete episodes.

### Which critic errors bias the policy gradient?

Freeze the policy and critic for this calculation. Imagine raising only the starting forecast by 0.1. Every estimated advantage falls by 0.1, but the gap between actions stays put. Would that still hold if we changed a successor forecast specific to one action?

Fix $(S_t,A_t)=(s,a)$ and write $e(s)=V_\phi(s)-V^\pi(s)$. Unroll the true return $n$ times. Conditional on $S_{t+n}$, the remaining return has mean $V^\pi(S_{t+n})$ by the Markov property. Hence

```math
Q^\pi(s,a)=\mathbb{E}_{\pi}\left[
\sum_{k=0}^{n-1}\gamma^k r_{t+k}+\gamma^n V^\pi(S_{t+n})\mid s,a\right].
```

Replacing the exact value at both ends by $V^\pi+e$ leaves just two errors. Let $B_n$ denote conditional advantage bias:

```math
B_n=\mathbb{E}_{\pi}[\hat{A}_{t}^{(n)}\mid s,a]-A^\pi(s,a)
=\gamma^n\mathbb{E}_{\pi}[e(S_{t+n})\mid s,a]-e(s).
```

Average over horizons. The starting error is common to all horizons and therefore retains weight one:

```math
B_{\mathrm{GAE}}=(1-\lambda)\sum_{n=1}^\infty
\lambda^{n-1}\gamma^n\mathbb{E}_{\pi}[e(S_{t+n})\mid s,a]-e(s).
```

Now multiply by $g_t=\nabla_\theta\log\pi_\theta(A_t\mid S_t)$ and average. Chapter 03 gives $\mathbb{E}[g_t e(S_t)]=0$. For a single score term, before the outer time discount, the remaining bias is

```math
\mathbb{E}_{\pi}[g_t(\hat{A}_{t}-A^\pi(S_t,A_t))]
=\mathbb{E}_{\pi}\left[g_t(1-\lambda)\sum_{n=1}^\infty
\lambda^{n-1}\gamma^n e(S_{t+n})\right].
```

This distinguishes two claims. An imperfect starting prediction can shift the **advantage** even for MC, yet it does not bias the expected **policy gradient**. With an exact critic the tail vanishes for every $\lambda$. On complete finite trajectories it also vanishes as $\lambda\to1$, since only finitely many nonterminal errors remain.

### Recover the critic's lambda-return

Each horizon subtracted the same $V_t$. Since the weights sum to one, adding it back to the **unscaled** advantage gives exactly the weighted return:

```math
Y_t=\hat{A}_{t}+V_t=\sum_{n=1}^\infty w_n G_t^{(n)}=G_t^\lambda.
```

Insert the advantage recursion, cancel $-V_t+V_t$, and replace $\hat{A}_ {t+1}$ by $Y_{t+1}-V_{t+1}$:

```math
Y_t=r_t+\gamma V_{t+1}+\gamma\lambda(Y_{t+1}-V_{t+1})
=r_t+\gamma[(1-\lambda)V_{t+1}+\lambda Y_{t+1}].
```

The critic mixes a one-step prediction and the next target, then fits $L_V=\frac{1}{2}(V_\phi(S_t)-\mathrm{sg}[Y_t])^2$. With $\gamma\lambda\gt 0$, terminal feedback can reach the first token in one sweep, without a separate critic update at each depth.

Back at the first token, add the old value to the second advantage to get $Y_2=0.1+0.7=0.8$. The equation now gives $Y_1=0+1\cdot(0.5\cdot0.7+0.5\cdot0.8)=0.75$. Mixing horizons, scanning residuals and recursing on targets all agree.

### Backward scan on a rollout window

Switch to zero-based array columns. Run independently per row, with no gradients. The extra value column predicts what follows the last recorded transition. No further **sampled residual** is available there, even when the value is nonzero.

```text
for each row:
    carry = 0
    for t = T-1 ... 0:
        if terminated[t]:
            next_v = 0
            carry = 0
        else:
            next_v = values[t+1]
        delta = rewards[t] + gamma * next_v - values[t]
        carry = delta + gamma * lam * carry
        advantages[t] = carry
        value_targets[t] = carry + values[t]
return advantages, value_targets
```

This takes $O(T)$ time and constant working space per row beyond outputs. For an independent check, explicitly accumulate at most $n$ rewards per start. Stop immediately after a terminal reward; otherwise add the discounted value at the first unseen state, even if the window ended early.

## 4. Engineering Insights & Common Pitfalls

> [!WARNING]
> **A window end is not a terminal state.** For a last reward of 0, current value 0.4, next value 0.7 and $\gamma=1$, an open window gives advantage 0.3 and target 0.7. A terminal transition gives $-0.4$ and 0. Reset both bootstrap and residual carry at termination, never the immediate reward. Even $\lambda=1$ can retain bootstrap bias in an open window.

> [!TIP]
> **Check which knob you meant to turn.** $\gamma$ discounts actual rewards and changes the objective. $\lambda$ controls the estimator. Lowering it damps distant residuals, often reducing sampling variance while relying more on near-term predictions. Equal products $\gamma\lambda$ need not give equal advantages because $\gamma$ also enters each TD error.

> [!TIP]
> **Check target units.** Build critic targets before any actor-side normalization. Otherwise adding the old value back no longer recovers the lambda-return in reward units.

## 5. Hands-On Exercises & Self-Check

**[05_gae.py](../../../exercises/05_gae.py)** · [Tests](../../../tests/test_05_gae.py) · [Reference](../../../reference/05_gae.py)

`gae(rewards, values, terminated, gamma, lam)` returns detached `(advantages, value_targets)`, both `[B,T]`. Rewards and termination flags are `[B,T]`, values `[B,T+1]`. Both parameters lie in `[0,1]`. No padding, internal time-limit truncation, cross-row mixing or normalization. For the opening example expect targets `[0.75, 0.8, 1.0]`.

First look for `advantages=[[0.35,0.1,0.4]]` in the example. Change the last column of `values` from 0 to 9. If the last transition is marked terminal, nothing should change.

`n_step_returns(rewards, values, terminated, gamma, n)` returns one detached `[B,T]` tensor. Raise `ValueError` for `n < 1`. Walk up to $n$ steps per start in each row. If an open boundary arrives after only $h$ steps, add $\gamma^h V_{t+h}$, discounting by the actual distance. At termination include that reward, stop and omit the next value.

Compare `n=1` to `lam=0` targets, then `n>=T` to `lam=1` targets, including an open last window. Run the learner checks from the repository root:

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 5
```

**Check 1** · With three steps left, why is the weight on the complete return $\lambda^2$ rather than $(1-\lambda)\lambda^2$?

<details><summary><b>Reveal Answer</b></summary>

The episode ends on step three. All $n\ge3$ produce the same return, so it receives their combined weight: $\sum_{n=3}^{\infty}(1-\lambda)\lambda^{n-1}=\lambda^2$ for $\lambda\lt1$. The limit at $\lambda=1$ is 1.

</details>

**Check 2** · Which error survives in the expected policy gradient when the rollout stops early?

<details><summary><b>Reveal Answer</b></summary>

The starting error depends only on the prefix and averages to zero after multiplication by the score. The boundary state may depend on the action. Even at $\lambda=1$, the remaining term $\gamma^h e(S_{t+h})$ after $h$ steps can correlate with the current score.

</details>

## 6. Summary & Further Reading

- An n-step advantage sums discounted TD errors. Intermediate forecasts cancel in pairs.
- GAE mixes horizons geometrically. One backward scan produces advantages and value targets for every position.
- Termination cuts both bootstrap and future residuals. An open window cuts only the residuals and retains the boundary value.

**Into Part II:** We can now learn from the model’s own answers. Chapter 06 steps back to ask how mid-training and SFT shape the starting policy and how to evaluate it.

[Schulman et al., GAE, §3](https://arxiv.org/pdf/1506.02438) · [Sutton & Barto, §7.1 and Ch. 12](https://www.andrew.cmu.edu/course/10-703/textbook/BartoSutton.pdf) · [Algorithm sources](../../../ALGORITHMS.md)

[← Previous 04 TD and Actor-Critic](ch04_value_td_actor_critic.md) · [Next 06 Mid-Training, SFT and Evaluation →](../part2-post-training/ch06_sft_midtraining.md)
