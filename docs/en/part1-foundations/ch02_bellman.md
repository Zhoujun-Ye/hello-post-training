[简体中文](../../zh/part1-foundations/ch02_bellman.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 02 · Bellman Equations

> [!NOTE]
> **Core Question**: How can a one-step calculation account for an entire answer?<br>
> **Learning Goals**: Perform a Bellman backup, separate evaluation from control and prove convergence under discounting.<br>
> **Prerequisites & Exercises**: Chapter 01, matrix multiplication and geometric series. Pencil and paper only.<br>
> **Est. Time**: 30 min

## 1. Why This Matters: A Concrete Scenario

The coding assistant has written the main loop but missed the empty-array case. It can emit EOS now or add a guard. How much could you gain by changing its habit of stopping early? A colleague has already cached the expected score for every one-token extension. Do you need to run the tests again?

First ask whose continuations went into the cache. **Let the current policy finish** and **make the best choice from now on** answer different questions. A Bellman backup combines the immediate reward with the appropriate continuation value.

## 2. Visual Intuition & Worked Example

At $s$ the model can finish for 0.6 or continue for zero immediate reward to a state $u$ whose only action earns 1 and ends the episode. Let $\gamma=0.9$ and let the policy finish with probability 0.75.

```mermaid
flowchart LR
    S["V(s)"] --> F["Q(s, a): finish"]
    S --> C["Q(s, a): continue"]
    F --> T["V(s') = 0"]
    C --> U["V(s') = V(u) = 1"]
    class S,T,U state
    class F,C action
    classDef state fill:#e5f6f3,stroke:#14675e,color:#102e31,stroke-width:2px
    classDef action fill:#e8f1ff,stroke:#28568b,color:#142f50,stroke-width:2px
```

**Read left to right to follow a choice. Compute right to left to price it.** The left node is the undecided prefix, the middle fixes an action and the right shows its successor. The upper zero is the value *after* submitting. The 0.6 payout belongs to the transition.

1. **Fill the right column.** Nothing remains at termination. State $u$ has just one action worth 1, so $V^\pi(u)=1$.
2. **Fill the middle.** Finishing is worth $0.6+0.9\cdot0=0.6$. Continuing is worth $0+0.9\cdot1=0.9$.
3. **Fill the left.** Evaluating the policy gives $0.75(0.6)+0.25(0.9)=0.675$. Optimal control takes the larger value, 0.9. Here there are no later choices, so changing the first decision alone gains $0.9-0.675=0.225$.

What if the cache starts at zero? Lay a blank sheet over the old table for each sweep. Write new values on the sheet but read only from the old table. That's synchronous value iteration.

| Optimality sweep | $V_k(u)$ | $V_k(s)$ | What was visible at $s$? |
| --- | ---: | ---: | --- |
| 0 | 0 | 0 | Initial guesses |
| 1 | 1 | 0.6 | $V_1(s)=0.6$ uses the old $V_0(u)$ |
| 2 | 1 | 0.9 | The backup can finally use $V_1(u)=1$ |

## 3. Core Math & Algorithm Breakdown

### Bellman expectation equations

Pull out the first term of the return and relabel the rest with $m=k-1$. This identity holds on each path, before taking any expectations:

```math
G_t=R_{t+1}+\gamma\sum_{m=0}^{T-t-2}\gamma^m R_{t+m+2}
=R_{t+1}+\gamma G_{t+1},\qquad G_T=0.
```

No assumption about policy quality entered here. We split the same stream of payments into now and later. Every later payment moved back one step, hence the extra discount.

Fix $(s,a)$ and take expectations. The first term gives $r(s,a)$. Condition the second on $S_{t+1}=s'$: by the Markov property the past no longer changes the expected continuation, so the inner mean is $V^\pi(s')$.

```math
Q^\pi(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s').
```

Average over the **current** action for the state equation; expand the value over the **next** action for the action equation:

```math
V^\pi(s)=\sum_a\pi(a\mid s)\left[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')\right].
```

```math
Q^\pi(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\sum_b\pi(b\mid s')Q^\pi(s',b).
```

For token generation, appending a chosen token fixes the successor. Only the token draw remains to be averaged for deterministic rewards:

```math
V^\pi(x,y_{\lt t})=\mathbb{E}_{y_t\sim\pi(\cdot\mid x,y_{\lt t})}
[r_t+\gamma V^\pi(x,y_{\le t})].
```

For $\gamma=1$ and zero intermediate reward, prefix values form a martingale before payout: the next prediction can jump, but its conditional average is today's prediction. On a paying transition include the reward; a terminal state has no remaining value.

### Exact evaluation in a finite table

Average rewards and transitions under the policy. Each row of $P^\pi$ sums to $\sum_a\pi(a\mid s)\cdot 1=1$ when terminal states are included as absorbing states with zero reward.

```math
r^\pi(s)=\sum_a\pi(a\mid s)r(s,a),\qquad
P^\pi(s,s')=\sum_a\pi(a\mid s)P(s'\mid s,a).
```

```math
V^\pi=r^\pi+\gamma P^\pi V^\pi
\quad\Longleftrightarrow\quad (I-\gamma P^\pi)V^\pi=r^\pi.
```

In our example the row for $s$ reads $V^\pi(s)=0.45+0.9\cdot0.25 V^\pi(u)$. The expected immediate reward is $0.45=0.75\cdot0.6$, and only one draw in four reaches $u$. Substituting $V^\pi(u)=1$ recovers 0.675.

Why does the inverse exist for $\gamma\lt 1$? Put $M=\gamma P^\pi$. Nonnegative rows give $\Vert P^\pi\Vert_\infty=1$, so $\Vert M^k\Vert_\infty\le\gamma^k$. Multiplication cancels every interior power:

```math
(I-M)\sum_{k=0}^{N-1}M^k=I-M^N.
```

The series converges absolutely and $M^N$ tends to zero. The Neumann series gives a useful interpretation: term $k$ is the discounted expected reward after $k$ transitions.

```math
V^\pi=(I-\gamma P^\pi)^{-1}r^\pi
=\sum_{k=0}^\infty(\gamma P^\pi)^k r^\pi.
```

### Optimality and fixed points

Let $V^{\star},Q^{\star}$ maximize the corresponding values over policies in a finite discounted MDP. Every policy average obeys $V^\pi(s)\le\max_a Q^\pi(s,a)\le\max_a Q^{\star}(s,a)$. Conversely, choose a maximizing first action and follow an optimal policy afterward. That achieves the upper bound, proving $V^{\star}(s)=\max_a Q^{\star}(s,a)$. Substitution gives both optimality equations:

```math
V^{\star}(s)=\max_a\left[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^{\star}(s')\right].
```

```math
Q^{\star}(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\max_b Q^{\star}(s',b).
```

Notice where the maximum sits: the next action can depend on the observed successor. To iterate, define $F_V(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V(s')$. Then the two operators on candidate tables are

```math
(\mathcal{T}^\pi V)(s)=\sum_a\pi(a\mid s)F_V(s,a),\qquad
(\mathcal{T}^{\star} V)(s)=\max_a F_V(s,a).
```

### Why can a bad initial guess still converge?

Imagine two tables whose worst disagreement is 10 points. At a discount of 0.9 a backup leaves at most 9 points of disagreement. The interesting case is when the two tables pick different winners.

**Contraction proof.** Set $d=\Vert U-V\Vert_\infty=\max_s|U(s)-V(s)|$. Rewards cancel, and a probability average cannot amplify the largest difference, so $|F_U-F_V|\le\gamma d$ pointwise. Another average preserves the bound. So does a maximum, even if the winning action changes: $f(a)\le\max_b g(b)+\max_b|f(b)-g(b)|$. Maximize the left and swap $f,g$ to obtain

```math
|\max_a f(a)-\max_a g(a)|\le\max_a|f(a)-g(a)|.
```

For either operator $\mathcal{T}$, $\Vert\mathcal{T}U-\mathcal{T}V\Vert_\infty\le\gamma d$. For $\gamma\lt 1$, the finite table space is complete, so Banach's fixed-point theorem gives a unique solution $W$ for each operator ($V^\pi$ or $V^{\star}$). Compare each synchronous iterate to $\mathcal{T}W=W$ and repeat:

```math
\Vert V_k-W\Vert_\infty\le\gamma\Vert V_{k-1}-W\Vert_\infty
\le\gamma^k\Vert V_0-W\Vert_\infty.
```

**Value Iteration** (synchronous sweeps, positive tolerance):

```text
V = zeros(states)
repeat:
    for s in nonterminal_states:
        new[s] = max_a F_V(s, a)
    new[terminal_states] = 0
    change = max_s abs(new[s] - V[s])
    V = copy(new)
until change < tolerance
for s in nonterminal_states:
    policy[s] = argmax_a F_V(s, a)
return V, policy
```

## 4. Engineering Insights & Common Pitfalls

> [!WARNING]
> **Singular matrix? Check the discount and terminal row.** At $\gamma=1$ there is no strict contraction here. For a bounded prefix tree, fix the terminal boundary and work back one depth at a time. Each layer is uniquely determined by the next. Do not invert the full absorbing-state system at discount one.

> [!TIP]
> **Estimate the table size before allocating it.** With $n$ states and $m$ actions, dense solving costs $O(n^3)$ and a dense sweep $O(n^2m)$. Even with cheap deterministic transitions, a single prompt can branch into $|\mathcal{V}|^T$ strings of length $T$. Sampling and learned value functions avoid storing this tree.

> [!TIP]
> **Got 0.9 on the first sweep?** Log the successor value you read. Writing `u` back before computing `s` gives an in-place update. It can be faster, but its intermediate tables need not match the synchronous ones.

## 5. Hands-On Exercises & Self-Check

Reading only. Try the opening tree again with $\gamma=0.5$ and compare a synchronous sweep with updating $u$ first in place.

Starting from zeros, a synchronous first sweep prices “continue” at 0. Updating $u$ first prices it at 0.5. Both still pick “finish” at 0.6. Looking only at the winning value hides the difference.

**Check 1** · At what discount do the two actions tie?

<details><summary><b>Reveal Answer</b></summary>

Continuing pays $\gamma\cdot1$ in present units. Finishing pays 0.6. They tie at $\gamma=0.6$; below that, finishing wins.

</details>

**Check 2** · Why does a martingale allow a particular token to raise the value?

<details><summary><b>Reveal Answer</b></summary>

A martingale constrains the conditional average, not every path. In Chapter 01 a rise of 0.1 with probability 0.75 offsets a fall of 0.3 with probability 0.25. This comparison assumes no discount and no reward on that step.

</details>

## 6. Summary & Further Reading

- Split return into one reward and a discounted tail. Conditional expectation turns that identity into a Bellman equation.
- Evaluation averages actions under the policy. Optimal control selects the maximum. Both average over environmental transitions.
- Discounts below one shrink the worst disagreement. A bounded prefix tree also permits backward induction from its leaves.

**Next:** When even one layer of vocabulary-wide action values is too expensive, can we update the policy from a single sample and its score?

[Sutton & Barto, Ch. 3–4](https://www.andrew.cmu.edu/course/10-703/textbook/BartoSutton.pdf) · [Algorithm sources](../../../ALGORITHMS.md)

[← Previous 01 RL Fundamentals](ch01_fundamentals.md) · [Next 03 Policy Gradients and Baselines →](ch03_policy_gradient_baselines.md)
