[简体中文](../../zh/part2-post-training/ch14_mopd.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 14 · Multi-Teacher On-Policy Distillation (MOPD)

> [!NOTE]
> **Core Question**: How can one teacher grade 90% of actions in a balanced prompt batch?
>
> **Learning Goals**: Derive the mixture objective, route rows and calculate domain weights under two reductions.
>
> **Prerequisites & Exercises**: Chapter 13; revisit Exercise 25b.
>
> **Est. Time**: 30 minutes.

## 1. Why This Matters: A Concrete Scenario

Give one student two assignments: prove that a sorting procedure terminates, then implement it so it passes the tests. The proof takes a few lines. The program, including a debugging trace, runs to pages. Each teacher grades one submission. Coding improves while proofs stall. Would you inspect the teachers first, or the call to `mean`?

Math has symbolic grading, code has tests, and open questions may need judges. In joint RL, reward scale, noise and response length can let one task dominate. Multi-Teacher On-Policy Distillation (MOPD) separates the stages: train specialists in their own environments with their own rewards, then have each grade a shared student's work.

The DeepSeek-V4.1-Flash report linked below describes a stage that consolidates over 40 specialists through full-vocabulary OPD. Even if every teacher scores in the same units, **do equal prompt counts imply equal influence?**

## 2. Visual Intuition & Worked Example

![Figure 09: the bottom MOPD branch routes each row to a specialist and returns frozen token advantages to one student](../../../assets/figures/fig09_opd_mopd_distill.svg)

Read only the bottom of Figure 09 this time, from right to left. One student receives token advantages. Farther left, the path splits into two teachers. Those are routes for different rows, not two votes on the same row.

| Domain | Prompt share | Valid actions | Response-first mean | Flat action mean |
|---|---:|---:|---:|---:|
| Math | 50% | 100 | 50% | 10% |
| Code | 50% | 900 | 50% | 90% |

There are $100+900=1000$ actions. Code supplies $900/1000=0.9$ of them. Give every annotation a vote and the long answer gets eight hundred extra votes. Average within each response first and the teachers split the weight equally. These are averaging coefficients, not gradient norm shares. Opposing gradients can even cancel.

## 3. Core Math & Algorithm Breakdown

### Route Before Taking Expectations

Draw tasks from $P(x,d)=P(d)P(x\mid d)$. Freeze each specialist $q_d$ and let the student $p=\pi_\theta$ generate the completion. Total expectation gives

```math
\mathcal{L}_{d}=\mathbb{E}_{x\mid d}D_{\mathrm{KL}}(p(\cdot\mid x) \parallel q_d(\cdot\mid x)),\qquad
\mathcal{L}=\sum_{d=1}^M P(d)\mathcal{L}_d.
```

First average over prompts within domain $d$ to obtain $\mathcal{L}_ d$. Then weight it by the chance of drawing that domain. Each KL compares **whole completion distributions**. We never average the teachers' logits to construct a single target.

With fixed mixture and within-domain sampling, differentiate term by term. Reuse $S_t=\nabla_\theta\log p(y_t\mid h_t)$ and set $r_u^{(d)}=\log q_d(y_u\mid h_u)-\log p(y_u\mid h_u)$. The minus sign comes from minimizing positive KL:

```math
\nabla_\theta\mathcal{L}
=-\sum_d P(d)\mathbb{E}_{x\mid d,\thinspace y\sim p}
\left[\sum_t S_t\sum_{u=t}^{|y|} r_u^{(d)}\right].
```

### Group Rows Before Scoring

Sample the domain and prompt, then generate with the old student. Notice that the same domain index $d$ stays on every term of the inner sum, from the current token to the end.

Local approximations are common. With full logits, differentiate the vocabulary reverse KL at each fixed prefix. With only selected-action scores, follow the procedure below. Neither includes the future credit above.

```python
with torch.no_grad():
    selected = torch.empty_like(old)
    for d, teacher in enumerate(teachers):
        rows = teacher_ids == d
        if rows.any():
            selected[rows] = teacher(input_ids[rows])
    A = (selected - old).masked_fill(~mask, 0)
```

Use the restored local advantages in the ascent surrogate. Concatenating the teachers' outputs instead could silently pair the first score with the wrong trajectory.

### How the Denominator Changes the Mix

Let $g_{it}$ be a per-action loss gradient, $L_i\gt 0$ the valid length and $H_i=\sum_t g_{it}$. We are comparing reductions, not claiming both estimate the original sequence objective without bias.

```math
\hat{G}_{\mathrm{seq}}=\frac{1}{N}\sum_i\frac{H_i}{L_i},
\qquad
\mathbb{E}[\hat{G}_{\mathrm{seq}}]=\sum_d P(d)\mathbb{E}[H_i/L_i\mid d].
```

Dividing each $H_i$ by its own $L_i$ gives every row one vote. In our sorting example the code row keeps its half no matter how long the debug trace grows.

Token averaging is a ratio of random sums. Define $\bar{L}_ d=\mathbb{E}[L_i\mid d]$ and $\bar{g}_ d=\mathbb{E}[H_i\mid d]/\bar{L}_ d$. For i.i.d. samples with finite means, divide both sums by N and apply the law of large numbers:

```math
\hat{G}_{\mathrm{tok}}=\frac{\sum_i H_i/N}{\sum_i L_i/N}
\xrightarrow{p}\sum_d
\frac{P(d)\bar{L}_d}{\sum_j P(j)\bar{L}_j}\bar{g}_d.
```

Each domain's sampling share is multiplied by its mean length relative to the overall mean. If length tracks difficulty, even within a domain $\mathbb{E}[H_i/L_i\mid d]$ may differ from $\bar{g}_ d$. Adjusting domain shares alone cannot remove within-domain length weighting.

To see the limit, the numerator tends to $\sum_d P(d)\bar{L}_ d\bar{g}_ d$ and the denominator to the positive number $\sum_d P(d)\bar{L}_ d$. Dividing gives a large-sample result, not permission to replace the expectation of a small-batch ratio by a ratio of expectations.

| Reduction | Coefficient per action in response i | Effect of a longer debug trace |
|---|---|---|
| Response first | $1/(N L_i)$ | More actions split the same response share |
| Flat token mean | $1/\sum_j L_j$ | All actions count equally, so the longer response gains share |

## 4. Engineering Insights & Common Pitfalls

Could the coding update be hurting proofs? At one checkpoint, compute each domain's gradient separately. Take a descent step of size $\eta$ on domain a alone. To first order, the change in domain b is:

```math
\mathcal{L}_b(\theta-\eta\nabla\mathcal{L}_a)-\mathcal{L}_b(\theta)
=-\eta\nabla\mathcal{L}_b^\top\nabla\mathcal{L}_a+o(\eta).
```

A negative dot product makes the leading term positive. Giving both teachers equal weight does not automatically resolve that conflict.

> [!WARNING]
> Routing is not averaging. Suppose specialists give log-probs −1 and −7 and the old student gives −3. Selecting the first yields +2; averaging log-probs yields −1, reversing the update.

> [!TIP]
> Track valid lengths, gaps and gradient norms by domain. Larger initial gaps can raise variance. If $\nabla\mathcal{L}_ a^\top\nabla\mathcal{L}_ b\lt 0$, a small descent step on a increases b's loss to first order. Test problems requiring both math and code alongside single-domain benchmarks.

> [!NOTE]
> Include specialist training in total FLOPs. In the study cited below, external teachers did not consistently beat direct GRPO at matched total compute; reusing the student's GRPO checkpoints improved efficiency within distillation. Those are different accounting boundaries.

## 5. Hands-On Exercises & Self-Check

- Revisit [25_distillation.py](../../../exercises/25_distillation.py) · [Tests](../../../tests/test_25_distillation.py) · [Reference](../../../reference/25_distillation.py)

In 25b, `mopd_token_advantages` takes full student rollouts `input_ids [B,T+1]` and routing IDs `teacher_ids [B]`. For IDs `[2,0,2]`, teacher 2 scores rows 0 and 2 together, teacher 0 scores only row 1, and teacher 1 is never called. That is three scored sequences rather than nine teacher-example pairs.

Call each active `teachers[d](ids)` once under `torch.no_grad()`. Each scorer takes `[N,T+1]` and returns log-probs `[N,T]` for `ids[:,1:]` given their prefixes. Restore the original row order, subtract `old [B,T]`, and zero non-actions with the boolean `mask`. Do not remove prompt tokens before scoring: they are part of the prefix.

After selection the result should match `opd_token_advantages`. Compare the suffix sums in `opd_sequence_advantages`, sampled and vocabulary branches of `opd_reverse_kl`, and outcome mixing in `hybrid_advantages`. Teacher selection, credit assignment and reward mixing are separate decisions.

Trace the scatter by hand. Use valid zero-based integer `teacher_ids`. Scorers match the dtype and device of `old`. Return detached `[B,T]` weights.

| Teacher | Original rows received | Scatter destination |
|---|---|---|
| 0 | 1 | Row 1 |
| 1 | None | Skip |
| 2 | 0, 2 | Rows 0 and 2 |

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 25
```

### Self-Check

1. If code is nine times longer on average, what sampling mix equalizes long-run token shares?

<details>
<summary>Show answer</summary>

If code has probability $u$, solve $9u=1-u$. Draw 10% code and 90% math. This balances long-run token shares, not every batch or the gradient norms.

</details>

2. Why might strong individual scores fail to predict cross-domain performance?

<details>
<summary>Show answer</summary>

Neither single-domain test requires turning a proof invariant into a boundary check in code. Gradients can also conflict. Hold out tasks requiring both a proof and an implementation, then check each part and their consistency.

</details>

## 6. Summary & Further Reading

- Route by domain before scoring the original student prefixes.
- Action averaging multiplies sampling shares by mean length and renormalizes.
- Check domain weights, gradient conflict and cross-domain transfer separately.

We can now set a mix of math and code. But some proofs always pass and others never do. Chapter 15 follows individual problems as the student changes and asks where to spend the next attempt.

**Further reading**

[DeepSeek-V4.1-Flash](https://arxiv.org/html/2609.19969v1) · [Distillation vs. GRPO compute](https://arxiv.org/html/2611.08453) · [Algorithm Index](../../../ALGORITHMS.md)

---

[Previous: 13](ch13_opd.md) · [Tutorial Index](../README.md) · [Next: 15](ch15_data_curriculum.md)
