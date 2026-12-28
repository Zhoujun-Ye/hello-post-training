[简体中文](../../zh/part2-post-training/ch13_opd.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 13 · On-Policy Distillation (OPD)

> [!NOTE]
> **Core Question**: Why can the first action get negative credit when both models agree on it?
>
> **Learning Goals**: Derive suffix credit from sequence KL and distinguish sampled, vocabulary and outcome signals.
>
> **Prerequisites & Exercises**: Chapters 3, 6 and 12; Exercises 25 and 26.
>
> **Est. Time**: 45 minutes.

## 1. Why This Matters: A Concrete Scenario

Remember the parallel line? The teacher's worked solution uses algebra throughout. The student has read plenty of solutions like it. On exam day the student starts, “Draw a parallel line through the vertex.”

Hand the page to the teacher. Instead of asking for another model solution, point to the next sentence: **“Given that the line is already there, what would you do now?”** Offline SFT on the algebraic proof may never visit this prefix. That mismatch is one source of exposure bias.

On-policy distillation (OPD) lets the student write the prefixes and a frozen teacher score them. Two decisions remain: which direction of KL to use, and whether a later mistake should count against the first step.

## 2. Visual Intuition & Worked Example

![Figure 09: teacher demonstrations versus token feedback along the student's own prefixes](../../../assets/figures/fig09_opd_mopd_distill.svg)

Read the first three rows. In the first, the teacher writes a demonstration. In the next two the student writes, but feedback arrives at different times. A positive number in the OPD row means the teacher assigned more probability to the action. It does not certify correctness.

Suppose a tool observation interrupts three student actions. Use teacher minus student log-probability as the immediate signal and leave the observation unscored:

| Signal | Action 1 | Observation | Action 2 | Action 3 |
|---|---:|---:|---:|---:|
| Action mask | 1 | 0 | 1 | 1 |
| Local gap | 0 | 0 | −2 | +0.5 |
| Reward-to-go | −1.5 | 0 | −1.5 | +0.5 |

Work from right to left. The last action gets 0.5; the preceding action gets $-2+0.5=-1.5$. At the observation, write zero but keep the running total. Action 1 therefore gets $0+(-1.5)=-1.5$.

Both models agree on the first action, yet the student struggles downstream. A local update corrects later choices; sequence credit also penalizes drawing the line on this sample. One trace does not prove the line was a mistake. Its expected downstream cost matters.

## 3. Core Math & Algorithm Breakdown

### Two Expectations

Fix a prompt $x$. Write $p=\pi_\theta$ for the student, $q$ for the teacher and $h_t=(x,y_{\lt t})$. The factorization $p(y\mid x)=\prod_t p(y_t\mid h_t)$ holds for both models. Hence:

```math
D_{\mathrm{KL}}(q \parallel p)=C_q-\mathbb{E}_{y\sim q}\sum_t\log p(y_t\mid h_t),
```

```math
J=-D_{\mathrm{KL}}(p \parallel q)=\mathbb{E}_{y\sim p}\sum_t r_t,\qquad
r_t=\log q(y_t\mid h_t)-\log p(y_t\mid h_t).
```

Here $C_q=\mathbb{E}_ {y\sim q}\log q(y\mid x)$. Read the subscript on each expectation to identify the generator. The logarithm turns the product of conditional probabilities into a sum over positions. Assume common support and that differentiation can pass through the sums.

The first constant is independent of the student, so minimizing the first expression gives SFT on teacher samples. Forward KL favors coverage: missing a positive-mass teacher answer can cost arbitrarily much. Maximizing negative reverse KL instead penalizes student mass on answers the teacher nearly rules out. A limited student can focus on a subset of modes. Average over the prompt pool last.

### Why Does the Exact Gradient Look Ahead?

Write $S_t=\nabla_\theta\log p(y_t\mid h_t)$. Apply the product rule to $\sum_y p(y)\log(q(y)/p(y))$. Hold the teacher fixed. Differentiate first the probability of sampling the path, then the student's probability inside the log:

```math
\nabla_\theta J
=\sum_y \nabla_\theta p(y)\log\frac{q(y)}{p(y)}
-\sum_y p(y)\nabla_\theta\log p(y).
```

The latter term cancels in expectation:

```math
-\sum_y p(y)\nabla_\theta\log p(y)
=-\nabla_\theta\sum_y p(y)=0.
```

What remains differentiates the sampling distribution. Substituting $\nabla_\theta p(y)=p(y)\sum_t S_t$ gives $\sum_{t,u}\mathbb{E}[S_t r_u]$. For $u\lt t$, conditioning on the prefix fixes $r_u$, continuations sum to one, and

```math
\mathbb{E}[S_t\mid h_t]=\sum_v\nabla_\theta p(v\mid h_t)=0.
```

Thus only past terms disappear. The current action changes future prefixes:

```math
\nabla_\theta J=\mathbb{E}_{y\sim p}\left[\sum_t S_t\sum_{u=t}^{|y|}r_u\right].
```

### What Is Exact at a Fixed Prefix?

Instead freeze the old student's prefix distribution $d_{\mathrm{old}}$ and maximize only next-token negative KL. The same normalization proof now runs over one vocabulary:

```math
\nabla_\theta\mathbb{E}_{h_t\sim d_{\mathrm{old}}}
[-D_{\mathrm{KL}}(p(\cdot\mid h_t) \parallel q(\cdot\mid h_t))]
=\mathbb{E}_{h_t\sim d_{\mathrm{old}},\thinspace y_t\sim p}[S_t r_t].
```

PPO can freeze prefixes yet retain future effects through exact advantages. Here the credit itself is immediate. Summing the vocabulary removes conditional sampling noise; refreshing rollouts changes coverage. Neither restores future credit.

| Calculation | What is averaged? | Credit for the action |
|---|---|---|
| Local, sampled | One draw at a fixed prefix | Immediate gap $r_t$ |
| Local, full vocabulary | All actions weighted at a fixed prefix | Exact conditional expectation, still local |
| Sequence, sampled | Fresh paths from the student | Suffix sum including future gaps |

### From Local Credit to Hybrid Training

```python
ids, mask, old = sample_student(tasks)
teacher_logp = score_frozen_teacher(tasks, ids)
local = (teacher_logp - old).detach().masked_fill(~mask, 0)
credit = local
if hybrid:
    credit = (centered_outcome[:, None] + weight * local).detach().masked_fill(~mask, 0)
maximize_masked_gain(credit, mask)  # PPO, DAPO or CISPO
```

Outcome-only GRPO shares one advantage across a completion. OPD pinpoints disagreement. For context self-distillation, freeze a student copy and give only that teacher a solution or error trace $c$. It scores $\log q(y_t\mid x,c,y_{\lt t})$ while the student keeps its ordinary inputs.

## 4. Engineering Insights & Common Pitfalls

Check the sign on action 2. A teacher log-probability of −3 and an old student log-probability of −1 give advantage −2. Ascent should discourage that action. Switching to a loss for minimization adds another minus sign without changing the direction of KL.

> [!WARNING]
> Teacher preference is not correctness. A weak geometry teacher may suppress a valid construction. Audit high-disagreement answers with an independent verifier before balancing RLVR and OPD.

> [!TIP]
> The sampled loss can be negative. For selected student and teacher log-probs $s,t$, the ratio $e^{s-\mathrm{sg}(s)}$ equals one forward but supplies $\nabla_\theta s$ backward. Substituting a constant disconnects the graph; differentiating $s-t$ directly loses the disagreement weight.

> [!NOTE]
> Observations affect the next decision but are not student actions. Replace masked NaNs with zeros before the reverse cumulative sum, then mask the output again. Multiplying a NaN by zero will not remove it.

## 5. Hands-On Exercises & Self-Check

- Primary [25_distillation.py](../../../exercises/25_distillation.py) · [Tests](../../../tests/test_25_distillation.py) · [Reference](../../../reference/25_distillation.py)
- Primary [26_opd_step.py](../../../exercises/26_opd_step.py) · [Tests](../../../tests/test_26_opd_step.py) · [Reference](../../../reference/26_opd_step.py)

### Exercise 25: Align the Credit

Exercise 25 uses a `[B,T]` mask. Only actions contribute to losses or credit.

- `opd_reverse_kl`: align `[B,T,V]` logits and freeze the teacher. With `ids`, average `exp(s - s.detach()) * (s - t).detach()` over valid positions. Without ids, compute $\sum_v p_v(\log p_v-\log q_v)$ exactly per prefix before averaging.
- `opd_token_advantages` returns teacher minus old student. `opd_sequence_advantages` sums backward, zeroing observations without resetting the trace. `mopd_token_advantages` groups rows by teacher before scoring and restores row order for local gaps. `hybrid_advantages` broadcasts already centered `[B]` outcomes and adds weighted local credit. All four return detached `[B,T]` with non-actions zero.

`opd_reverse_kl` requires at least one valid action. The optional `ids [B,T]` come from the current student. Try the table's mask on the suffix sums before checking the vocabulary branch.

### Exercise 26: Complete One Update

1. **Generate.** Implement `opd_step` independently with dropout off. Both `prompt_ids` and the required boolean `attention_mask` are `[B,P]`. Allow left padding only and reject empty or gapped prompts. Raise `ValueError` for `max_new_tokens` (T) below 1 or nonpositive or nonfinite `temperature` (default 1). Under `no_grad`, the student must call `prefill`, then `decode` with the latest IDs `[N,1]` and a full-prefix mask. On shrinkage, call `select_cache` with local survivor indices first.
2. **Record.** Forward and sample only unfinished rows in original order with `torch.multinomial(probs, 1, generator=generator)`. Stop when all finish. Include the first EOS 0, then zero-pad to T with a false mask. Always freeze the actual generation-time student log-probability of each sampled token as `old`, never a detached replay score.
3. **Align.** Keep prompts and responses fixed. Replay once in a differentiable batched student forward; score the same prefixes under teacher `no_grad`. Neither uses a cache. Pass the prompt mask extended with response positions and sliced to input width as `attention_mask=` to both. Position `P-1+t` predicts zero-based response token t. Divide only student logits by temperature in both passes; teacher temperature stays 1. Compute probabilities, scores and loss in FP32.
4. **Update.** Gather student and teacher log-probs `s` and `t` at sampled IDs. Freeze `A=t-old` but differentiate `exp(s-old)`. Minimize the valid-token mean of `-exp(s-old) * A`. Clear gradients before backward and step only the student once. Return detached `(ids, mask, loss)`: response IDs and boolean mask `[B,T]` plus the scalar pre-step estimate, which may be negative.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 25
POSTTRAINLAB_TARGET=exercises bash run-test 26
```

### Self-Check

1. When can a zero local gap still yield negative sequence credit?

<details>
<summary>Show answer</summary>

When later gaps sum to a negative number. Here they sum to −1.5 across the observation. A different continuation could change the sign.

</details>

2. Why does exact per-prefix KL still miss part of the sequence gradient?

<details>
<summary>Show answer</summary>

Vocabulary summation removes action sampling noise at a given prefix. A choice also changes which prefixes are visited later. The fixed-prefix objective does not differentiate that change.

</details>

## 6. Summary & Further Reading

- Prefix source, KL direction and credit horizon are separate choices.
- The sequence gradient drops past gaps but keeps present and future ones.
- The sampled ratio carries the gradient. Vocabulary summation improves local precision.

An algebra teacher might undervalue a perfectly good geometric construction. Chapter 14 routes answers to specialists and asks which teacher ends up shaping the student most.

**Further reading**

[On-Policy Distillation of Language Models](https://arxiv.org/html/2306.13649) · [Algorithm Index](../../../ALGORITHMS.md)

---

[Previous: 12](ch12_cispo.md) · [Tutorial Index](../README.md) · [Next: 14](ch14_mopd.md)
