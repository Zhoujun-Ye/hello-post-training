[简体中文](../../zh/part3-agentic-rl/ch18_agentic_pomdp.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 18 · Agentic POMDPs and Observation Masking

> [!NOTE]
> **Core Question**: Why exclude the very error message that saved the run from prediction targets?
>
> **Learning Goals**: Use a belief update to value a query and derive the action mask from the trajectory probability.
>
> **Prerequisites & Exercises**: Chapters 2, 3 and 17; Exercises 31a and 31b.
>
> **Est. Time**: 35 minutes.

## 1. Why This Matters: A Concrete Scenario

A test prints `expected 4, got 3`. The agent changes a boundary condition and passes. **Should success make the model more likely to print that error, or more likely to act on it?** The answer follows from who sampled each token, not from which words were useful.

Pause the replay just before the failure. The model can choose `run tests`. It cannot choose whether the test prints 3 or 4. Advance one frame: the number it could not choose is now the clue it needs to make the edit.

In single-turn RLVR, treating a complete answer as one action gives a contextual bandit. Even a 32K-token answer gets no intervening evidence. In Agentic RL, a two-word query can change the next decision. A training example now needs a starting state, tools and a verifier alongside the instruction.

## 2. Visual Intuition & Worked Example

![Figure 11: prompt, actions and replies alternate; only actions and sampled EOS enter the loss](../../../assets/figures/fig11_agentic_pomdp_mask.svg)

Read the strip twice. First follow the repair: run tests, read the error, edit, check the result, submit. Then read the bits: `0, 1, 0, 1, 0, 1` is the action mask, not a reward sequence. Repeat each bit for every token in that span. The sampled EOS belongs to the agent; a separator inserted by the harness does not.

Suppose the bug is equally likely in the parser or the counter. A diagnostic points to the counter with probability 0.9 for counter bugs and 0.1 for parser bugs. After that report, the posterior for the counter is $0.9/(0.9+0.1)=0.9$. Nothing on disk changed. The best one-shot fix just went from a coin flip to a 90% bet, assuming either targeted fix works when correctly chosen.

## 3. Core Math & Algorithm Breakdown

### History and Belief State

Write $s_k$ for the hidden environment state before turn $k$. The repository includes files the agent has never opened. This gap between state and visible history makes the problem a partially observable Markov decision process (POMDP).

```math
\tau=(x,a_1,o_1,\ldots,a_T,o_T),\quad
h_1=(x),\quad h_{k+1}=(h_k,a_k,o_k).
```

Let $K(o,s'\mid s,a)$ jointly describe the reply and next state. Start with $b_1(s)=P_{\mathcal{E}}(s\mid x)$. Given $h_k$, sampling $a_k$ reveals nothing extra about $s_k$ because the policy sees only $h_k$. Thus the joint prediction, observation likelihood and posterior are, in order:

```math
F_k(o,s')=\sum_s b_k(s)K(o,s'\mid s,a_k),\qquad
P_{\mathcal{E}}(o\mid h_k,a_k)=\sum_{s'}F_k(o,s').
```

```math
b_{k+1}(s')=\frac{F_k(o_k,s')}{\sum_u F_k(o_k,u)}.
```

This is Bayes' rule: keep the slice matching the actual reply and renormalize. It describes the information available, not a requirement to enumerate repositories in code.

### Separate the policy from the environment

Follow one possible path through the repository states. Draw the initial state once. Each turn, ask what the policy chose, then what the environment returned and changed.

```math
P_\theta(\tau,s_{1:T+1}\mid x)=b_1(s_1)
\prod_{k=1}^T\pi_\theta(a_k\mid h_k)K(o_k,s_{k+1}\mid s_k,a_k).
```

Sum over hidden paths. All paths compatible with this transcript have the same policy factors, so pull them outside the sum. The belief recursion evaluates the remaining sum one observation at a time:

```math
P_\theta(\tau\mid x)=\prod_{k=1}^T
\pi_\theta(a_k\mid h_k)P_{\mathcal{E}}(o_k\mid h_k,a_k).
```

### Why the gradient sums only over actions

At a **fixed** history and action the second factor has no policy parameters, by induction from $b_1$. Changing the policy still changes which histories occur. For fixed reward and $J=\mathbb{E}[R(\tau)]$, use $\nabla P=P\nabla\log P$ and expand each action autoregressively:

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

## 4. Engineering Insights & Common Pitfalls

- [ ] Compare two zeros: sampled EOS and padding must have different masks.
- [ ] Inspect the last log token and the next action for a one-position target shift.
- [ ] Replay the recorded reply rather than rebuilding history with a newer tool.

> [!WARNING]
> Observation Masking removes a prediction target, not attention to the log. Later action losses still backpropagate through representations of the log. Align the mask with the **target**, not the preceding logit position.

> [!TIP]
> Diagnose three failures separately. No successes even with evidence suggests a support problem. Two indistinguishable histories requiring opposite fixes call for a better observation. A good inspection punished for a bad final edit calls for finer credit assignment.

> [!NOTE]
> A fixed plan-act-review loop can steady a beginner but rule out immediate backtracking. Keep isolation and safety constraints firm; leave inspection order learnable where possible.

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

We know who wrote the patch. In Chapter 19 we check whether it was actually this patch that passed the tests.

[ReAct](https://arxiv.org/abs/2210.03629) · [REINFORCE](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf) · [ALGORITHMS.md](../../../ALGORITHMS.md)

---

[Previous · 17](../part2-post-training/ch17_rl_systems_infra.md) · [Tutorial Index](../README.md) · [Next · 19](ch19_agentic_environments.md)
