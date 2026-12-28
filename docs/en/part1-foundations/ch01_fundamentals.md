[简体中文](../../zh/part1-foundations/ch01_fundamentals.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 01 · Reinforcement Learning Fundamentals

> [!NOTE]
> **Core Question**: With just one final score, how can we judge a single token?<br>
> **Learning Goals**: Read a generation trace as an MDP and compute path probability, return, value and advantage.<br>
> **Prerequisites & Exercises**: Conditional probability and expectation. Pencil and paper only.<br>
> **Est. Time**: 20 min

## 1. Motivation & Core Intuition

You're post-training a coding assistant. The prompt asks for the first element at least as large as a target. The cursor pauses after `if nums[mid]`. Should the model write `<` or `<=`? On a sorted array with duplicates, that extra equals sign can send a binary search right past the answer.

This time the model writes `<=`, then adds a backward scan that rescues the solution. All tests pass. The training log says `reward = 1`. Would you encourage the model to write `<=` here next time? The verifier judged the **whole program**. You want to judge **one choice**. That gap is the credit assignment problem.

Pre-training fits next tokens in a broad corpus. Supervised fine-tuning (SFT) uses curated demonstrations and trains on their prefixes. In on-policy reinforcement learning (RL), the model visits prefixes of its own choosing. Even a solution missing from the demonstrations can earn reward. To judge one decision, we need to compare what happened with **what this policy usually earns from that prefix**.

There is a small but consequential choice in setting up this comparison. Hold the prompt, the code up to the cursor and the model parameters fixed. Change the comparison operator, then let the model finish the program as it normally would. How often will it pass? Letting an expert finish instead would answer a different question. The superscript on a value function will tell us **who finishes the program**.

## 2. Visual Intuition & Worked Example

<img src="../../../assets/figures/fig01_mdp_llm_loop.svg" width="100%" alt="The policy samples a token, appends it to the prefix and repeats until the verifier scores the response at EOS">

**Pause the figure between any two tokens.** Copy the text so far, the prefix, into two windows. Force token $a$ in one and $b$ in the other. Now let the same policy finish each branch freely. For this toy problem there are only two choices and no discount. A pass pays 1 at the end, a failure 0.

| Next token | Policy probability | 10 continuations after forcing it | Estimated branch value |
| --- | ---: | ---: | ---: |
| $a$ | 0.75 | 8 passes | 0.8 |
| $b$ | 0.25 | 4 passes | 0.4 |

1. **Before choosing.** We tried each branch ten times, but the model rarely takes the second one. Weight by its actual policy: $0.75(0.8)+0.25(0.4)=0.7$.
2. **After choosing.** Token $a$ beats that forecast by $0.8-0.7=0.1$. Token $b$ falls short by $0.4-0.7=-0.3$. These differences estimate the advantages.
3. **After running the tests.** The rest of the code can rescue a $b$. That run earns 1 while our estimate for the branch remains 0.4. A single pass is consistent with both calculations.

Pooling all twenty trials gives twelve passes, or 0.6. That is a perfectly sensible estimate for a different experiment: flip a fair coin at the cursor and let the model take over from there. The number of trials **we** allocate to a branch determines how precisely we can estimate its value. The probability **the policy** assigns to that branch determines how much it counts toward the value of the parent.

## 3. Mathematical Formulation & Algorithm

### States, actions and the environment

A Markov Decision Process (MDP) is $\mathcal{M}=(\mathcal{S},\mathcal{A},P,r,\gamma)$. At step $t$, a stationary policy samples $A_t$ from $\pi(\cdot\mid S_t)$ over the action space $\mathcal{A}$. The environment returns a scalar $R_{t+1}$ and a new state in $\mathcal{S}$. For the pre-action history $H_t$ ending in $S_t$, the state summarizes everything needed to predict the transition:

```math
\mathbb{P}(S_{t+1}=s'\mid H_t,A_t)=P(s'\mid S_t,A_t),
\qquad r(s,a)=\mathbb{E}[R_{t+1}\mid S_t=s,A_t=a].
```

“Only the current state” does not mean “forget the earlier text.” Two programs ending in `mid]` could be searching for opposite ends of a run of equal elements. The last token alone cannot tell us which comparison is appropriate. Including the prompt and the whole prefix distinguishes these cases. If the tests also depend on a changing external environment, the state may need to include information about that environment too.

The initial distribution $\rho_0$ and policy turn this contract into a rollout. For a language model, $x\sim\mathcal{D}$ is the prompt, the state is the entire current text, and the action space is the vocabulary $\mathcal{V}$. A reward model (RLHF) or verifier (RLVR) can score the completed text. Intermediate rewards are often zero or include a KL penalty.

Here the task defines its length cap as an ending. Record one transition per draw and add the outcome to the reward on the final draw.

```text
s = sample(prompt_distribution)
for i = 1 ... max_tokens:
    y = sample(policy(s))
    next = append(s, y)
    done = (y == EOS or i == max_tokens)
    reward = token_reward(s, y)
    if done: reward += outcome(next)
    record(s, y, reward, next)
    if done: break
    s = next
```

A quick check on a trace: when the policy chooses the first token, its state contains only the prompt. Seeing that token in the state means the trace is off by one.

Treat the entire response as one action instead and the same interaction becomes a contextual bandit: one prompt, one draw, one score. The token view keeps the intermediate decisions visible.

### From a path to its probability

For the state-action path $\tau=(S_0,A_0,\ldots,A_{T-1},S_T)$, marginalize out rewards. The chain rule alternates action and transition factors. The policy and Markov assumptions then remove earlier history.

For one turn, the joint probability of choosing an action and seeing the next state is

```math
\mathbb{P}(A_t,S_{t+1}\mid H_t)
=\mathbb{P}(A_t\mid H_t)\,\mathbb{P}(S_{t+1}\mid H_t,A_t).
```

The second factor conditions on the action just taken. We have not assumed independence. Repeat this factorization at every turn, starting with the probability of drawing the prompt:

```math
p_\pi(\tau)=\rho_0(S_0)\prod_{t=0}^{T-1}
\mathbb{P}(A_t\mid H_t)\mathbb{P}(S_{t+1}\mid H_t,A_t)
```

Now use the state to summarize the history. The policy supplies the first factor and the environment supplies the second:

```math
=\rho_0(S_0)\prod_{t=0}^{T-1}\pi(A_t\mid S_t)P(S_{t+1}\mid S_t,A_t).
```

Each valid append has probability one **given the token**. Number tokens from 1, so $A_{i-1}=y_i$ and the pre-token state is $S_{i-1}=(x,y_{\lt i})$. Only the policy factors depend on model weights, the key to Chapter 03.

```math
p_\theta(x,y)=\rho_0(x)\prod_{i=1}^T\pi_\theta(y_i\mid x,y_{\lt i}).
```

For a fixed prompt, suppose the answer consists of two content tokens and EOS. If the three conditional probabilities are 0.5, 0.8 and 0.25, that exact answer has probability $0.5\cdot0.8\cdot0.25=0.1$. Leave out EOS and you have the probability of **starting** with those two tokens, not of stopping there.

### Reward, return and value

The Discount Factor $\gamma\in[0,1]$ sets the exchange rate between now and one step later. The return starts with the reward **after** the current action. For rewards $(0,0,1)$ and $\gamma=0.9$, the returns are $(0.81,0.9,1)$.

```math
G_t=\sum_{k=0}^{T-t-1}\gamma^k R_{t+k+1}.
```

Separate the first payment from the rest. Every later payment is at least one step away, so all the remaining terms share one factor:

```math
\begin{aligned}
G_t &= R_{t+1}+\gamma R_{t+2}+\gamma^2 R_{t+3}+\cdots\\
    &= R_{t+1}+\gamma\bigl(R_{t+2}+\gamma R_{t+3}+\cdots\bigr)\\
    &= R_{t+1}+\gamma G_{t+1},\qquad G_T=0.
\end{aligned}
```

This is why it is convenient to read a completed log backwards. Write zero at the terminal state. One step back gives 1, another gives 0.9, and only then do we get 0.81 at the beginning. We have accounted for a single realized path without predicting any unseen future.

With $|R_k|\le R_{\max}$, a geometric bound guarantees absolute convergence on an infinite horizon for $\gamma\lt 1$:

```math
|G_t|\le\sum_{k=0}^\infty\gamma^k |R_{t+k+1}|
\le R_{\max}\lim_{N\to\infty}\frac{1-\gamma^N}{1-\gamma}
=\frac{R_{\max}}{1-\gamma}.
```

For $T\le T_{\max}$, even at $\gamma=1$ the bound is $(T_{\max}-t)R_{\max}$. This second bound needs only bounded rewards and a cap on the number of remaining steps.

### Three questions about the same prefix

Now average over possible futures, first before and then after fixing the action:

```math
V^\pi(s)=\mathbb{E}_{\pi}[G_t\mid S_t=s],\qquad
Q^\pi(s,a)=\mathbb{E}_\pi[G_t\mid S_t=s,A_t=a].
```

Read the conditions on the right of the bar. $V$ knows the prompt and text so far. $Q$ also knows the next choice. In our replay, 0.7 estimates $V$ and the pair 0.8 and 0.4 estimates the two $Q$ values.

Group the continuations by the action taken, then average the groups using the action probabilities. This is the law of total expectation at the current prefix:

```math
\mathbb{E}_{\pi}[G_t\mid S_t=s]
=\sum_a \mathbb{P}_{\pi}(A_t=a\mid S_t=s)
\,\mathbb{E}_{\pi}[G_t\mid S_t=s,A_t=a].
```

The inner expectation is precisely the experiment in which we force the first move and leave the rest to the policy. Write this relation in terms of values and subtract the pre-action prediction from each branch to define the advantage:

```math
V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a),\qquad A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s).
```

```math
\sum_a\pi(a\mid s)A^\pi(s,a)=V^\pi(s)-V^\pi(s)\sum_a\pi(a\mid s)=0.
```

That explains the unequal gains above: $0.75(0.1)+0.25(-0.3)=0$. Centering compares decisions on the same question, not the raw pass rates of easy and hard questions.

There is a useful way to put advantage to work. At this prefix alone, move 0.05 of probability from $b$ to $a$, leaving the continuation policy untouched. The new value is $0.80(0.8)+0.20(0.4)=0.72$. The gain of 0.02 is the probability moved times the difference in branch values, or equivalently times the difference in advantages. Subtracting a common baseline preserves exactly the comparison that matters when we shift probability.

## 4. From Math to Code & Engineering Details

Store the experiment along three axes: prefix, forced action and independent continuation. The first prefix reproduces the example. For the second, we deliberately collect fewer trials. For readability, successful trials are listed first.

```python
import torch

pi = torch.tensor([[.75, .25], [.5, .5]])  # [B, A]
trials = torch.tensor([[10, 10], [4, 2]])
passes = torch.tensor([[8, 4], [3, 1]])
k = torch.arange(10)
valid = k < trials[..., None]              # [B, A, K]
outcome = (k < passes[..., None]).float()
total = outcome.masked_fill(~valid, 0).sum(-1)
q = (total / valid.sum(-1)).detach()       # [B, A]
v = (pi * q).sum(-1, keepdim=True)         # [B, 1]
adv = q - v
torch.testing.assert_close((pi * adv).sum(-1), torch.zeros(2))
```

The second pair of branch estimates is 3/4 and 1/2, giving a state value of 0.625. Counting padding as failures gives 0.2. Pooling the trials gives 4/6. The first mistake confuses missing observations with failures; the second lets trial counts choose the policy. Every branch here has at least one trial. An untried branch has no empirical mean, not a mean of zero.

The `detach()` marks the branch estimates as fixed observations. No model is being trained here. When we do differentiate a policy, we will need to be just as explicit about which quantities were observed and are now fixed.

> [!WARNING]
> **Are longer solutions quietly losing credit?** Discounting changes the objective. With only a terminal reward, the first action sees $\gamma^{T-1}R_T$. A smaller discount factor can favor a shorter successful answer even when the verifier treats both answers equally.

> [!TIP]
> **Trace the last two actions column by column.** In token notation $r_i$ belongs to $y_i$, just as $R_i$ belongs to $A_{i-1}$. Keep EOS if sampled. A data collector pausing mid-answer is different from the task ending at a defined cap.
>
> Label the last transition: sampled EOS, a task-defined ending, or a pause in collection? Only the first two justify setting the remaining value to zero.

## 5. Hands-On Exercises & Self-Check

Reading only. Redraw the tree with equal branch probabilities and recompute the parent value before looking at either sampled outcome.

**Check your arithmetic:** the new value is $0.5(0.8)+0.5(0.4)=0.6$. Nothing changed about how the policy finishes either branch. Only the entrance probabilities changed.

**Check 1** · Does deterministic concatenation imply a deterministic completion?

<details><summary><b>Reveal Answer</b></summary>

Appending a given token has only one result. Sampling happens first. Different draws produce different prefixes and can change every subsequent distribution.

</details>

**Check 2** · If both branches improve by 0.1, what happens to each advantage?

<details><summary><b>Reveal Answer</b></summary>

Keep the original policy probabilities fixed. The branches rise to 0.9 and 0.5, and the parent rises by the same 0.1 to 0.8. The differences stay at 0.1 and −0.3.

</details>

## 6. Summary & Further Reading

The program that passed the tests gave us one trajectory with a return of 1. Judging the choice at the cursor required a comparison with the continuations normally produced at that prefix. Fix the next action and average to obtain its action value. Mix the branches according to the policy to obtain the state value. Their difference is the advantage. A successful program and a below-average decision can thus belong to the very same log.

When reading Sutton and Barto’s Chapter 3, match a transition to a single row of the generation log. Then trace where the score for the complete response enters training in InstructGPT.

**Next:** We generated 20 endings to estimate 0.7. Could we stop after one more token if we already knew the values of its successors?

[Sutton & Barto, Ch. 3](https://www.andrew.cmu.edu/course/10-703/textbook/BartoSutton.pdf) · [InstructGPT, §3](https://arxiv.org/pdf/2203.02155) · [Algorithm sources](../../../ALGORITHMS.md)

[← Tutorial Index](../README.md) · [Next 02 Bellman Equations →](ch02_bellman.md)
