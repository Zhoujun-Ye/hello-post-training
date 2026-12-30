[简体中文](../../zh/part3-agentic-rl/ch18_agentic_pomdp.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 18 · Agentic POMDPs and Observation Masking

> [!NOTE]
> **Core Question**: Why does a diagnostic message belong in the context but not in the policy loss as a prediction target?
>
> **Learning Goals**: Use a belief update to value a query and derive the action mask from the trajectory probability.
>
> **Prerequisites & Exercises**: Chapters 2, 3 and 17.1 through 17.3; Exercises 31a and 31b.
>
> **Est. Time**: 35 minutes.

## 1. Motivation & Core Intuition

A test returns `expected 4, got 3`. The agent corrects a boundary condition and the test passes. Two decisions contributed to the repair: running the test and choosing the edit. The test runner supplied the evidence connecting them.

The distinction matters when a single language model reads the whole transcript. Rewarding the likelihood of every token would also reward the model for predicting the test runner's output. The policy gradient instead measures how changing the probabilities of the agent's own decisions changes expected return.

In single-turn RLVR, treating a complete answer as one action gives a contextual bandit. Even a 32K-token answer gets no intervening evidence. In Agentic RL, a two-word query can change the next decision. A training example now needs a starting state, tools and a verifier alongside the instruction.

## 2. Visual Intuition & Worked Example

![Figure 11: prompt, actions and replies alternate; only actions and sampled EOS enter the loss](../../../assets/figures/fig11_agentic_pomdp_mask.svg)

The spans in Figure 11 alternate between context and decisions. The bits `0, 1, 0, 1, 0, 1` identify their sources. Each token inherits its span's bit, including a sampled EOS in an action. A separator inserted by the harness receives zero even if it has the same token ID as EOS.

Suppose a fault is equally likely to lie in the parser or the counter. A test points to the counter in 90% of counter faults and 10% of parser faults. Among 100 cases with the prior proportions, we expect 45 true and 5 false indications. Conditional on this report, the probability of a counter fault is $0.9/(0.9+0.1)=0.9$.

The complementary report favors the parser by the same margin. If a repair succeeds exactly when it targets the faulty module, following the report raises expected success from 0.5 to 0.9 **before** we know which report will arrive. The difference, 0.4, is the value of this observation in units of success probability, before charging for the test.

## 3. Mathematical Formulation & Algorithm

### History and Belief State

Write $s_k$ for the hidden environment state before turn $k$. The repository includes files the agent has never opened. This gap between state and visible history makes the problem a partially observable Markov decision process (POMDP).

```math
\tau=(x,a_1,o_1,\ldots,a_T,o_T),\quad
h_1=(x),\quad h_{k+1}=(h_k,a_k,o_k).
```

Let $K(o,s'\mid s,a)$ be the joint law of the reply and the next state. Start with $b_1(s)=P_{\mathcal{E}}(s\mid x)$. At any turn the belief is the conditional distribution of $s_k$ given $h_k$. The policy samples $a_k$ from $h_k$ alone, so Bayes' rule gives

```math
\begin{aligned}
b_k(s)&=P(s_k=s\mid h_k),\\
P(s_k=s\mid h_k,a_k)
&=\frac{b_k(s)\,\pi_\theta(a_k\mid h_k)}
{\sum_u b_k(u)\,\pi_\theta(a_k\mid h_k)}=b_k(s).
\end{aligned}
```

The same action probability occurs for every possible state and cancels for any sampled action. We can therefore predict the pair of outcomes by averaging the kernel over the **current** state. Summing over the **next** state then gives the probability of the observable reply alone:

```math
F_k(o,s')=\sum_s b_k(s)K(o,s'\mid s,a_k),\qquad
P_{\mathcal{E}}(o\mid h_k,a_k)=\sum_{s'}F_k(o,s').
```

Once the reply is known, divide the joint probability for each candidate next state by that reply's probability:

```math
b_{k+1}(s')=\frac{F_k(o_k,s')}{\sum_u F_k(o_k,u)}.
```

This is Bayes' rule: keep the slice matching the actual reply and renormalize. It describes the information available, not a requirement to enumerate repositories in code.

### Separate the policy from the environment

Assume the initial distribution, transition and observation kernel, and stopping rule are fixed independently of the policy parameters. For a particular hidden path the chain rule alternates a policy decision with an environment outcome:

```math
P_\theta(\tau,s_{1:T+1}\mid x)=b_1(s_1)
\prod_{k=1}^T\pi_\theta(a_k\mid h_k)K(o_k,s_{k+1}\mid s_k,a_k).
```

For a given transcript, all compatible hidden paths yield the same histories and hence the same policy factors. Pull those factors outside the sum over paths. To evaluate what remains, write $q_k$ for the probability of the recorded replies through turn $k$ when we supply the recorded actions as inputs. Initially $q_0=1$. Before turn $k$, the mass at state $s$ is $q_{k-1}b_k(s)$. After applying the kernel and retaining the observed reply, it is $q_{k-1}F_k(o_k,s')$ at state $s'$. Summing yields

```math
q_k=q_{k-1}\sum_{s'}F_k(o_k,s')
=q_{k-1}P_{\mathcal E}(o_k\mid h_k,a_k).
```

Iterating this recursion and restoring the policy factors gives

```math
P_\theta(\tau\mid x)=\prod_{k=1}^T
\pi_\theta(a_k\mid h_k)P_{\mathcal{E}}(o_k\mid h_k,a_k).
```

### Why the gradient sums only over actions

Differentiate the log likelihood of **one fixed transcript**. The initial belief $b_1$ has no policy parameters. If the current belief has none, neither the prediction nor its normalization introduces any, since the recorded action and reply are held fixed. Induction therefore makes the second sum below constant with respect to the policy:

```math
\log P_\theta(\tau\mid x)
=\sum_k\log\pi_\theta(a_k\mid h_k)
+\sum_k\log P_{\mathcal E}(o_k\mid h_k,a_k).
```

The policy still determines how often each transcript occurs. For a fixed reward function and $J=\mathbb{E}[R(\tau)]$, differentiate the probability weights in the expectation using $\nabla P=P\nabla\log P$. Each action probability is a product of token probabilities, so its log contributes a sum:

```math
\begin{aligned}
&\nabla_\theta J=\mathbb{E}[R(\tau)\nabla_\theta\log P_\theta(\tau\mid x)], \\
&\nabla_\theta\log P_\theta(\tau\mid x)=
\sum_{k=1}^T\sum_{j=1}^{|a_k|}\nabla_\theta\log\pi_\theta(a_{k,j}\mid h_k,a_{k,\lt j}).
\end{aligned}
```

Flatten to $z_{1:L}$. At a policy position the conditional mean score is $\sum_v\nabla_\theta\pi_\theta(v\mid z_{\lt t})=\nabla_\theta 1=0$. Multiplying by a prefix-only baseline $c$ preserves zero, so subtracting it gives the exact identity

```math
\nabla_\theta J=\mathbb{E}\left[\sum_{t=1}^L m_t
(R(\tau)-c(z_{\lt t}))\nabla_\theta\log\pi_\theta(z_t\mid z_{\lt t})\right].
```

Replacing the difference by an estimated group or turn advantage gives a practical estimator. The proof above does not automatically cover a baseline that includes the sampled action's own reward.

Here $m_t$ answers “who wrote this?” and $R-c$ asks “how much better than expected?” A particularly helpful log still fails the first test.

| Source | Role | Context for later tokens | Prediction target |
| --- | --- | --- | --- |
| Prompt or control | 0 | Yes | No |
| Policy action including sampled EOS | 1 | Yes | Yes |
| Tool reply | 2 | Yes | No |
| Right padding | 3 | No | No |

## 4. From Math to Code & Engineering Details

Suppose `logits` has shape `[B,L,V]` and comes from a causal forward pass with the recorded attention mask. Column `i` predicts token `i+1`. The action mask and prefix baseline below are indexed by the **target** column in the original transcript.

```python
# ids, action_mask, baseline: [B, L]; returns: [B]
target = ids[:, 1:]
keep = action_mask[:, 1:]
logp = logits[:, :-1].log_softmax(-1)
chosen = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
# Hold the score multiplier fixed, not the model's hidden states.
adv = (returns[:, None] - baseline[:, 1:]).detach()
terms = (chosen * adv).masked_fill(~keep, 0.0)
per_path = terms.sum(dim=1)          # sum of token scores
loss = -per_path.mean()              # mean over trajectories
```

At the boundary between a reply and an action, the logit at the **last reply token** predicts the **first action token**. Masking logits by their own roles would discard that prediction. The reply remains visible to attention, so the action loss can still update its representation. For replay, use the original reply; rerunning a changed tool would condition the same action on different evidence.

The reduction follows the trajectory identity. Dividing each row by its action length would rescale long and short paths differently. A useful alignment test places a sampled EOS and right padding with identical IDs in the same row: only the former contributes.

## 5. Hands-On Exercises & Self-Check

### Exercise 31: Pack a batch of interactions

[31_agentic_rollout.py](../../../exercises/31_agentic_rollout.py) · [Tests](../../../tests/test_31_agentic_rollout.py) · [Reference](../../../reference/31_agentic_rollout.py)

**31a `action_mask(roles)`.** Select only role 1 from integer roles `[B,T]` and return a Boolean mask of the same shape. `[0,1,2,1,3]` becomes `[False,True,False,True,False]`.

**31b `collect_span_batch(envs, policy, max_turns)`.** Use only the supplied in-memory objects.

1. Reject an empty batch or `max_turns < 1` with `ValueError` before reset. Call `reset()` once per environment. Reject empty spans: reset prompts, actions and observations are nonempty variable-length tuples of token IDs.
2. Give the policy the full flat immutable history tuple. Pass its entire action tuple to `env.step(action)`. Append the action and observation, recording the reward and both flags. Keep even the final observation.
3. Stop on either flag or exhaustion of the turn budget. True termination wins even if both flags are set; otherwise an environment cutoff or budget exhaustion is truncation. Right-pad to the longest history `L` and most actual turns `K` in the batch. Return a dictionary:

| Keys | Shape | Contents |
| --- | --- | --- |
| `input_ids`, `roles` | `[B,L]` | Pad IDs with 0; roles: prompt or control 0, action 1, observation 2, padding 3 |
| `attention_mask`, `action_mask` | `[B,L]` | Boolean `roles != 3` and `roles == 1` respectively |
| `turn_ids` | `[B,L]` | Zero-based on actions, -1 elsewhere |
| `rewards`, `turn_mask` | `[B,K]` | Float rewards padded with 0; Boolean mask for real turns |
| `terminated`, `truncated` | `[B]` | Mutually exclusive Boolean flags |

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 31
```

### Self-Check

**Check 1.** Why can a zero-reward read change the optimal next action?

<details>
<summary>Show answer</summary>

The read changes the belief. The counter moves from probability 0.5 to 0.9, so the next edit can target a more likely cause without a reward for reading.

</details>

**Check 2.** Which step in the derivation breaks if the policy sees hidden files outside the recorded history?

<details>
<summary>Show answer</summary>

The action need not be conditionally independent of the hidden state given the transcript. We cannot pull a common policy factor out of the hidden-path sum. Record the extra inputs as part of the decision history.

</details>

**Check 3.** The prompt is `(8,9)`, the first action `(1,0)` and the reply `(4,)`. What does the policy receive next?

<details>
<summary>Show answer</summary>

`(8,9,1,0,4)`. The environment received `(1,0)` in one call. Both action tokens belong to turn 0 and both are targets. The final 4 is a visible observation with turn ID -1.

</details>

## 6. Summary & Further Reading

- History records the evidence; beliefs describe which hidden states remain plausible.
- At fixed history and action, the environment contributes no policy score term.
- Mask targets by source and keep the context later actions need.

Chapter 19 examines a separate requirement for valid credit assignment: the verifier must evaluate the workspace produced by the recorded actions.

[ReAct](https://arxiv.org/abs/2210.03629) · [REINFORCE](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf) · [ALGORITHMS.md](../../../ALGORITHMS.md)

---

[Previous · 17.3](../part2-post-training/ch17c_rl_mismatch_sandboxes.md) · [Tutorial Index](../README.md) · [Next · 19](ch19_agentic_environments.md)
