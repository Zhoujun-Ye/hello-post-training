[简体中文](../../zh/part1-foundations/ch04_value_td_actor_critic.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 04 · Value Models, TD Learning and Actor-Critic

> [!NOTE]
> **Core Question**: Why can one token get a negative weight in a program that passed every test?<br>
> **Learning Goals**: Compute TD targets and errors, explain semi-gradients and trace one error through two updates.<br>
> **Prerequisites & Exercises**: Chapters 02–03. Revisit the one-step cases of Exercise 05.<br>
> **Est. Time**: 45 min

## 1. Why This Matters: A Concrete Scenario

Replay the binary search from Chapter 01 in slow motion. The loop looks promising. An extra equals sign makes you worry about duplicates. A few lines later, the model adds a backward scan and passes. Now cover the final result. At what point did your forecast change?

A global baseline gives the same prediction before the first token and after a decisive calculation. Can we instead ask, **how much better does the answer look after this token?** The actor $\pi_\theta$ chooses tokens. The critic $V_\phi$ predicts remaining return under that actor, not the score a perfect solver could earn.

A typical value model starts from an SFT or reward-model checkpoint and uses a scalar linear head instead of a vocabulary projection. Its input at position $t$ must represent $S_t=(x,y_{\lt t})$, before action $A_t=y_t$. Unlike a final reward model it must predict from incomplete text.

## 2. Visual Intuition & Worked Example

<img src="../../../assets/figures/fig03_td_gae_spectrum.svg" width="100%" alt="At left TD(0) observes one reward and bootstraps from the next value. At right Monte Carlo samples to termination.">

Read the two ends first. A square on the left means “stop here and estimate the rest.” The filled circle on the right means “we saw the ending.” Leave the middle panel for Chapter 05 and score the same response both ways.

Consider one successful three-token response with $\gamma=1$. Read each column as a transition. We will reuse these numbers in Chapter 05.

| Reading | Token 1 | Token 2 | Token 3 |
| --- | ---: | ---: | ---: |
| Reward | 0 | 0 | 1 |
| Value before | 0.4 | 0.7 | 0.6 |
| Value after | 0.7 | 0.6 | 0 |
| TD target | 0.7 | 0.6 | 1 |
| TD error | +0.3 | −0.1 | +0.4 |
| MC return | 1 | 1 | 1 |

1. No payout yet, but a more promising prefix: $0+0.7-0.4=0.3$.
2. Still no payout, and the forecast falls: $0+0.6-0.7=-0.1$.
3. The reward arrives. Nothing is left to collect: $1+0-0.6=0.4$.

Monte Carlo (MC) sees a success everywhere. One-step Temporal Difference (TD) registers a setback at token 2. At token 3 the value after termination is zero, yet the target is 1 because we **keep the payout**. The three errors sum to $0.6=1-0.4$, the total surprise relative to the initial prediction.

### One error, two update paths

```mermaid
flowchart TD
    A["Actor: sample a token"] --> E["Environment: reward and new prefix"]
    E --> C["Critic: V(s), V(s')"]
    E --> D["TD error: fixed update weight"]
    C --> D
    D --> P["Update policy"]
    D --> V["Fit current value"]
    P --> A
    V --> C
    class A,P action
    class E,C,V state
    class D signal
    classDef state fill:#e5f6f3,stroke:#14675e,color:#102e31,stroke-width:2px
    classDef action fill:#e8f1ff,stroke:#28568b,color:#142f50,stroke-width:2px
    classDef signal fill:#fff2da,stroke:#94520e,color:#532d09,stroke-width:2px
```

Follow the two arrows out of the TD error for token 2. The critic pulls its prediction of 0.7 toward 0.6. The actor weights the log-probability gradient of this choice by −0.1. The loops show which models the next round will use. **They are not paths for backpropagation.**

## 3. Core Math & Algorithm Breakdown

### Prediction: observe the end or bootstrap?

For complete on-policy trajectories the conditional mean of $G_t$ is $V^\pi(S_t)$. Squared error learns this mean because the derivative of $\mathbb{E}[(v-G_t)^2/2\mid S_t]$ is $v-\mathbb{E}[G_t\mid S_t]$. Fitting all prefixes gives

```math
\mathcal{L}_{\mathrm{MC}}(\phi)=\frac{1}{2}\mathbb{E}_{\tau\sim\pi}
\left[\sum_{t=1}^T(V_\phi(S_t)-G_t)^2\right].
```

TD(0) samples just the first step of the Bellman equation and substitutes a prediction for the rest. This use of an estimate inside a target is **Bootstrapping**. Write $V_t=V_\phi(S_t)$ and set $V_{T+1}=0$ at true termination.

```math
Y_t=r_t+\gamma V_{t+1},\qquad \delta_t^V=Y_t-V_t.
```

The second column is a miniature Bellman backup. Substituting 0.6 for the unseen tail gives a target immediately. Why not just use the final 1? Think about what would happen across many continuations.

To compare targets, fix $S_t=s$ and write $\mu=\mathbb{E}[Y\mid s]$. Split $Y-V^\pi(s)$ into $Y-\mu$ and $\mu-V^\pi(s)$. The cross term averages to zero, leaving

```math
\mathbb{E}[(Y-V^\pi(s))^2\mid s]
=\mathrm{Var}(Y\mid s)+(\mu-V^\pi(s))^2.
```

MC has zero bias but samples every future decision. TD uses only the sampled reward and successor, often reducing noise. To see the price, write $e=V_\phi-V^\pi$. Substitution cancels the exact Bellman terms:

```math
\mathbb{E}[Y_t\mid s]-V^\pi(s)
=\mathbb{E}[r_t+\gamma V^\pi(S_{t+1})\mid s]-V^\pi(s)
+\gamma\mathbb{E}[e(S_{t+1})\mid s]
=\gamma\mathbb{E}[e(S_{t+1})\mid s].
```

The squared bias is the square of this **mean** error, not the mean squared error of the next prediction. Opposite successor errors may cancel at a state but still distort which action looks best.

Suppose two equally likely tokens lead to value errors of $+0.2$ and $-0.2$. The mean bias of the state target is zero. Yet if the actions were truly tied, the estimates would put them $0.4\gamma$ apart.

### What exactly gets differentiated?

Semi-gradient TD freezes the target for this update. With $\nabla_\phi\mathrm{sg}[Y_t]=0$, the chain rule gives

```math
L_{\mathrm{TD}}=\frac{1}{2}(\mathrm{sg}[Y_t]-V_t)^2,\quad
\nabla_\phi L_{\mathrm{TD}}=-\delta_t^V\nabla_\phi V_t,\quad
\phi\gets\phi+\alpha_v\delta_t^V\nabla_\phi V_t.
```

A positive TD Error pulls today's prediction up without pushing tomorrow's target down through a second gradient path. This seeks consistency with the Bellman backup within the function class (a projected fixed point). It differs from minimizing the mean squared Bellman residual, which **averages before squaring**:

```math
L_{\mathrm{BR}}=\frac{1}{2}\mathbb{E}[(\mathbb{E}[\delta_t^V\mid S_t])^2].
```

Imagine two equally likely continuations with residuals 1 and −1. Square the mean and you get 0. Average the squares and you get 1. Differentiating does not erase the distinction.

Hold the sampling policy fixed. Write $D_t=\nabla_\phi V_t$, $\delta=\delta_t^V$. Differentiating the conditional mean gives a product of conditional means:

```math
\nabla_\phi L_{\mathrm{BR}}=\mathbb{E}\left[
\mathbb{E}[\delta\mid S_t]\cdot(\gamma\mathbb{E}[D_{t+1}\mid S_t]-D_t)\right].
```

Simply removing stop-gradient gives $\delta(\gamma D_{t+1}-D_t)$ on one sample. Expand the conditional mean of the product into a product of means plus covariance:

```math
\mathbb{E}[\nabla_\phi(\delta^2/2)]-\nabla_\phi L_{\mathrm{BR}}
=\gamma\mathbb{E}[\mathrm{Cov}(\delta,D_{t+1}\mid S_t)].
```

This is the double-sampling problem. Two independent next-step draws from the same prefix, one for each factor, would remove that covariance. Deterministic append does not suffice: the sampled tokens can still vary.

### Control: which continuation are we learning?

Exact policy iteration evaluates $Q^\pi$, then makes $\pi'$ greedy. Since $(\mathcal{T}^{\pi'}V^\pi)(s)=\max_a Q^\pi(s,a)\ge V^\pi(s)$, monotonicity preserves the inequality on repeated backups. In a finite discounted MDP the limit is $V^{\pi'}\ge V^\pi$. Value iteration instead makes a new greedy choice after each optimality backup.

With samples, update $Q(s,a)\gets Q(s,a)+\alpha[Y-Q(s,a)]$. At a nonterminal successor $s'$ the target determines the policy being evaluated:

```math
Y_{\mathrm{SARSA}}=r+\gamma Q(s',a'),\qquad a'\sim\pi(\cdot\mid s').
```

```math
Y_{\mathrm{Expected\ SARSA}}=r+\gamma\sum_b\pi(b\mid s')Q(s',b).
```

```math
Y_{\mathrm{Q\text{-}learning}}=r+\gamma\max_b Q(s',b).
```

At termination all three use $r$. With the transition and table fixed, Expected SARSA removes next-action sampling noise without changing the mean. Q-learning changes the continuation to greedy. It can learn from exploratory behavior if the data cover the relevant actions.

**One table, three readings.** Let $r=0$ and $\gamma=1$. Suppose the next two actions have values 2 and 6 and probabilities 0.75 and 0.25.

| Method | Next action | Target here |
| --- | --- | --- |
| SARSA | Use the sampled choice | 2 or 6 |
| Expected SARSA | Average under the policy | $0.75\cdot2+0.25\cdot6=3$ |
| Q-learning | Take the largest estimate | 6 |

For the coding assistant we care about what happens if it keeps writing as it does today. Can one scalar forecast answer that question without predicting action values for the entire vocabulary?

### Actor-Critic: why use the TD error?

**Advantage theorem.** With an exact critic, fix the state and action. The first two terms in the TD error average to the one-step expansion of $Q^\pi$:

```math
\mathbb{E}[\delta_t^V\mid s,a]
=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')-V^\pi(s)
=Q^\pi(s,a)-V^\pi(s)=A^\pi(s,a).
```

Since $g_t=\nabla_\theta\log\pi_\theta(A_t\mid S_t)$ is fixed inside this conditional expectation, $\mathbb{E}[g_t\delta_t^V]=\mathbb{E}[g_t A^\pi(S_t,A_t)]$. Use the same residual twice, with different derivatives:

```text
repeat:
    x = sample(prompt_distribution)
    y, r = rollout_and_score(actor, x)
    actor_grad = critic_grad = 0
    for t = 1 ... T:
        next_v = 0 if terminal[t] else critic(S[t+1])
        delta = stop_gradient(r[t] + gamma * next_v - critic(S[t]))
        critic_grad += delta * grad_phi(critic(S[t]))
        actor_grad += gamma**(t-1) * delta * grad_theta(log_prob(y[t], S[t]))
    phi += critic_lr * critic_grad
    theta += actor_lr * actor_grad
```

## 4. Engineering Insights & Common Pitfalls

> [!WARNING]
> **An inaccurate critic can bias the actor.** Conditional advantage error is $\gamma\mathbb{E}[e(S_{t+1})\mid s,a]-e(s)$. The current error acts as an action-independent baseline and disappears in the expected score product. The successor error can depend on the token and survives. Chapter 05 moves that bootstrap farther away.

> [!TIP]
> **Audit the column offsets.** With sparse rewards and $\gamma=1$, a nonterminal error is simply $V_{t+1}-V_t$. Check that both values refer to adjacent prefixes, not two copies of the post-token prediction.

> [!WARNING]
> **Check whether labels are averages or winners.** Maximizing noisy estimates favors lucky errors: $\mathbb{E}[\max_b\widehat{Q}_ b]\ge\max_b\mathbb{E}[\widehat{Q}_ b]$. Unsupported actions in a fixed dataset may never be corrected. Similarly, averaging continuations estimates actor value; keeping the best measures search. An accurate fit to best-of-many labels can overstate unaided performance.

## 5. Hands-On Exercises & Self-Check

**[05_gae.py](../../../exercises/05_gae.py)** · [Tests](../../../tests/test_05_gae.py) · [Reference](../../../reference/05_gae.py)

**Revisit only.** Trace `gae` with `lam=0` and `n_step_returns` with `n=1`. For the example use `values=[[0.4,0.7,0.6,0]]` and mark only the last transition terminal. The two target arrays should match the TD target row; advantages should match the error row. The command runs the whole learner exercise, including the multi-step cases of Chapter 05.

Start with `rewards=[[0,0,1]]`, `terminated=[[False,False,True]]` and `gamma=1`. Check `value_targets` against `[[0.7,0.6,1.0]]` and `advantages` against `[[0.3,-0.1,0.4]]`, allowing for floating-point rounding.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 5
```

**Check 1** · Why can a successful answer have a negative TD error halfway through?

<details><summary><b>Reveal Answer</b></summary>

Step two compares its reward plus the new forecast with the old forecast. The drop from 0.7 to 0.6 is real in the trace. The eventual pass was not yet known to the one-step target.

</details>

**Check 2** · Does removing detach produce an unbiased Bellman residual gradient? Which term decides?

<details><summary><b>Reveal Answer</b></summary>

Not in general. The single-sample gradient adds $\gamma\mathbb{E}[\mathrm{Cov}(\delta,D_{t+1}\mid S_t)]$. Agreement requires that term to vanish. Independent draws for the two factors at a fixed prefix eliminate the shared-sample correlation.

</details>

## 6. Summary & Further Reading

- The critic predicts the current actor’s remaining return from the pre-action prefix.
- MC follows the answer to its end. TD(0) uses one reward and a successor prediction, held fixed for the semi-gradient update.
- With an exact critic the TD error averages to advantage given state and action. Successor errors can bias the actor.

**Next:** The −0.1 at token two is followed by +0.4. What happens to its sign if we let half that later surprise travel back one step?

[Sutton & Barto, Ch. 6, 9, 13](https://www.andrew.cmu.edu/course/10-703/textbook/BartoSutton.pdf) · [Schulman et al., GAE](https://arxiv.org/pdf/1506.02438) · [Algorithm sources](../../../ALGORITHMS.md)

[← Previous 03 Policy Gradients and Baselines](ch03_policy_gradient_baselines.md) · [Next 05 Multi-Step Returns and GAE →](ch05_nstep_gae.md)
