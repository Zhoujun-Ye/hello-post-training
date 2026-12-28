[简体中文](../../zh/part4-rsi/ch29_rsi_grounding_limits.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README_EN.md)

# Chapter 29 · Model Collapse, Goodhart’s Law, and Independent Evaluation

> [!NOTE]
> **Core Question**: How can training coverage exceed 90% while the student gets worse on its own?
>
> **Learning Goals**: Compute precision among accepted answers, detect lost strategies and audit gains independently.
>
> **Prerequisites & Exercises**: Chapters 16, 27 and 28; revisit Exercise 38.
>
> **Est. Time**: 45 minutes.

## 1. Why This Matters: A Concrete Scenario

At the end of round five, the dashboard reads **91.7% coverage**. A colleague wants to ship. You turn off search and the student scores **8.5%**, down from 10.1%. The only rule you changed was to let the verifier accept answer 3 on every training prompt.

**Grounding means checking the outcome against evidence the training loop cannot redefine.** We need two audits: what disappeared from the distribution, and what entered the accepted set by mistake.

## 2. Visual Intuition & Worked Example

![Figure 13: A rising proxy score can accompany falling unaided held-out accuracy](../../../assets/figures/fig13_rsi_search_distill.svg)

Read the two proxy-training curves on the right. The verifier can accept more while the student makes more mistakes. Start by separating the fraction of errors that pass from the fraction of passes that are errors.

Suppose a checker catches 99% of wrong answers and recognizes 90% of right ones. On a hard frontier with only 1% truly correct proposals, would you train on everything it accepts?

```mermaid
flowchart TD
    A["10000 proposed answers"] --> B["100 truly correct"]
    A --> C["9900 wrong"]
    B --> D["90 true positives"]
    B --> E["10 missed solutions"]
    C --> F["99 false positives"]
    C --> G["9801 rejected errors"]
    D --> H["189 accepted: only 90 correct"]
    F --> H
```

Only $90/189\approx47.6\%$ of accepted samples are correct. Drawing ten times as many from the same distribution multiplies both counts; it does not fix precision. The ten missed solutions matter too: if they use a rare valid strategy, the next model may never see it.

## 3. Core Math & Algorithm Breakdown

### 1. Model Collapse: a shrinking cloud with a wandering center

Start at $\mathcal{N}(\mu_0,\sigma_0^2)$. Each generation draws $n\ge2$ independent observations from the previous fit, discards the old data and fits a Gaussian by maximum likelihood. Denote its mean and variance by $m_k,v_k$ with $m_0=\mu_0,v_0=\sigma_0^2$. The denominator is $n$, not $n-1$.

```math
m_k=\frac{1}{n}\sum_i Y_i,\qquad
v_k=\frac{1}{n}\sum_i(Y_i-m_k)^2
=\frac{1}{n}\sum_i(Y_i-m_{k-1})^2-(m_k-m_{k-1})^2.
```

The last identity follows by expanding around the old center: the average deviation is exactly the shift in the mean. Conditional on history $\mathcal{F}_ {k-1}$, the first term has expectation $v_{k-1}$; the squared shift has expectation $v_{k-1}/n$ by independence. With $r=(n-1)/n$, iterate conditional expectations:

```math
\mathbb{E}[v_k\mid\mathcal{F}_{k-1}]=r v_{k-1},\qquad
\mathbb{E} v_k=r^k\sigma_0^2.
```

Now put $\xi_j=m_j-m_{j-1}$. Its conditional mean is zero, so $\mathbb{E} m_k=\mu_0$. That does **not** pull an individual run back to the origin. For $i\lt j$, the earlier shift is already known, hence $\mathbb{E}[\xi_i\xi_j]=\mathbb{E}[\xi_i\thinspace\mathbb{E}(\xi_j\mid\mathcal{F}_ {j-1})]=0$. Variances add:

```math
\mathrm{Var}(m_k-\mu_0)=\sum_{j=1}^k\frac{\mathbb{E} v_{j-1}}{n}
=\frac{\sigma_0^2}{n}\sum_{j=0}^{k-1}r^j
=\sigma_0^2(1-r^k).
```

For $n=10,k=10$, about 35% of initial variance remains inside the average fit; the other 65% shows up as variation **between fitted centers**. Averaging many runs can hide how narrow each one has become.

### 2. Discrete tails and Distribution Shift

A strategy with mass $a$ is missing from an independent sample with probability $(1-a)^n\approx e^{-na}$ for small $a$. At $a=0.001,n=100$ this is about 90.5%. In an unsmoothed frequency refit, missing means zero probability, and zero is absorbing without outside data.

Support cannot grow in that model. Entropy need not fall on **every** draw: a 90:10 distribution can yield a 50:50 sample. It falls in conditional expectation by concavity, since $\mathbb{E}[p_{k+1}\mid p_k]=p_k$. Shared neural parameters need not obey exact absorbing zeros. Audit behavior rather than assuming Gaussian decay for an LLM.

Consider two equally frequent tasks. Averaging $1-(1-p_x)^{10}$ over tasks reveals a loss that the higher mean Pass@1 hides: a whole task became unreachable.

| Prompt | Old Pass@1 | New Pass@1 | Old Pass@10 | New Pass@10 |
|---|---:|---:|---:|---:|
| Common | 80% | 100% | About 100% | 100% |
| Rare | 10% | 0% | 65.1% | 0% |
| Equal mean | 45% | 50% | 82.6% | 50% |

For each prompt, subtract the probability of ten independent failures from one. Starting with the mean of 45% instead would effectively let each attempt draw a new prompt.

### 3. Proxy Reward and the verifier bottleneck

Write the proxy as $\hat{R}=R^{\star}+\delta$. Maximizing $\mathbb{E}_ {\pi}\hat{R}-\beta D_{\mathrm{KL}}(\pi \parallel \pi_{\mathrm{ref}})$ gives the exponential tilt below. Here $\beta\gt 0$ is a penalty coefficient, the **reciprocal** of Chapter 28's inverse temperature.

```math
\pi_\beta(y\mid x)\propto\pi_{\mathrm{ref}}(y\mid x)e^{\hat{R}(x,y)/\beta},\qquad
\mathbb{E}_{\pi_\beta}R^{\star}=\mathbb{E}_{\pi_\beta}\hat{R}-\mathbb{E}_{\pi_\beta}\delta.
```

An error averaging zero on the reference can be positive after selection. As $\beta$ decreases, high proxy scores dominate. A proxy gain of 0.08 with an increase of 0.12 in mean error is a **true loss of 0.04**. A related self-judge can share the generator's blind spots.

For binary checks let $p^{\star}=\mathbb{P}(R^{\star}=1)$, $f=\mathbb{P}(\hat{R}=1\mid R^{\star}=0)$ and $h=\mathbb{P}(\hat{R}=0\mid R^{\star}=1)$. Partition by truth, then condition on acceptance:

```math
\mathbb{P}(\hat{R}=1)=p^{\star}(1-h)+(1-p^{\star})f,\qquad
\mathbb{P}(R^{\star}=1\mid\hat{R}=1)=\frac{p^{\star}(1-h)}{p^{\star}(1-h)+(1-p^{\star})f}.
```

For a majority of genuine positives, require $f\lt p^{\star}(1-h)/(1-p^{\star})$ when $0\lt p^{\star}\lt 1$. In the 10,000-candidate example the threshold is about 0.91%. A deterministic checker can stay unchanged while $f$ rises because the policy finds new kinds of wrong answers. Re-estimate rates on current outputs.

## 4. Engineering Insights & Common Pitfalls

| Domain | Primary check | What can still pass | Independent audit |
|---|---|---|---|
| Formal math | Proof kernel | Correct proof of the wrong statement | Compare formal and intended claims |
| Code and kernels | Tests and profiler | Untested shapes or silent numerical errors | Hidden edge cases and precision checks |
| ML research | Validation runs | Benchmark tuning or a lucky seed | Predeclare tasks and repeat seeds |
| Open-ended work | Human or rubric | Style bias or missing criteria | Blind independent review of outcomes |

> [!WARNING]
> A validation split used repeatedly for promotion is part of selection. Reserve an untouched final audit suite. Never use a rising self-score as its replacement.

> [!TIP]
> When the grader changes, save both policies' outputs and score each with **both** graders. Compare policies within a grader and graders on identical outputs. Log proposer, archive, checker, harness and budget versions.

> [!NOTE]
> Inspect newly verified solutions, lost task IDs and Pass@k at several budgets. Token entropy can rise through varied wording while every answer uses the same strategy.

## 5. Hands-On Exercises & Self-Check

Revisit exercise 38 · [38_search_distill.py](../../../exercises/38_search_distill.py) · [Tests](../../../tests/test_38_search_distill.py) · [Worked answer](../../../reference/38_search_distill.py)

### Trace a disagreement

**Exercise 38 data flow** · `sequence_distill_round` takes `prompts` and a boolean left-padding `attention_mask`, both `[N,P]`. The boolean `[N]` splits `train` and `heldout` must be nonempty and disjoint. Both `k` and `T=max_new_tokens` must be positive.

1. Use Exercise 04’s cached generation without gradients on only the `B` training prompts. Draw `k` sequences each at temperature 1. Keep the first EOS 0, then zero-pad and mask. Under `no_grad` call `verify(ids, mask)` once on response `ids` and boolean `mask`, both `[B,k,T]`, for boolean `accepted [B,k]`.
2. Replay only accepted sequences for differentiable SFT without a cache. Keep duplicates. Average valid response-token NLL within each draw, then passes per prompt, then solved prompts. If none pass, return scalar zero `loss` and skip both the gradient forward and optimizer step.
3. Before and after the round, call `evaluate(actor, heldout_prompts, heldout_mask)` under `no_grad` for unaided held-out Pass@1, never for training. Return a detached dictionary: `ids`, `mask`, `accepted` and four scalars `loss`, `coverage`, `before`, `after`. Divide the number of training prompts with any pass by `B` for `coverage`.

Trace `sequence_distill_round` with a thought experiment: two rows share logits, one train and one held out. Only answer A passes the training `verify`, but only B is true on the held-out row. If A is sampled, SFT on accepted sequences pushes up A. With two directly shared logits and a positive plain SGD step, B loses probability. `coverage` can be 1 while `after < before`. This shows disagreement, not whether its cause is a bad verifier or a task shift.

### Give the same student two different graders

[Demo 04](../../../examples/04_search_distill_loop.py) uses 2,048 training prompts, 256 held-out prompts and seed 42. Each of two draws per prompt emits a class followed by EOS. The grounded verifier accepts the true class; the proxy also accepts class 3, an initially likely wrong answer. Both versions of `evaluate` average the probability of the true held-out class exactly rather than drawing another sample.

```bash
POSTTRAINLAB_TARGET=reference .venv/bin/python examples/04_search_distill_loop.py
```

| Verifier | Round 1 coverage | Round 5 coverage | Initial Pass@1 | Pass@1 after round 5 |
|---|---:|---:|---:|---:|
| Grounded | 18.7% | 67.7% | 10.1% | 47.2% |
| Proxy | 77.3% | 91.7% | 10.1% | 8.5% |

Coverage comes from training draws **before** each update. The last column uses held-out inputs **after** the update. The training rules differ, so the two coverage columns cannot serve as a common accuracy test.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 38
POSTTRAINLAB_TARGET=reference bash run-test 38
```

### Self-check

1. If the false-positive rate halves in the 10,000-candidate example, what fraction of accepted answers is now correct in expectation?

<details>
<summary>Show answer</summary>

Keep 90 true positives and halve the expected false positives from 99 to 49.5. Population precision becomes $90/(90+49.5)\approx64.5\%$. The denominator is all accepted candidates, not all proposals.

</details>

2. Which two comparisons in the two-policy, two-grader audit distinguish a stricter checker from a worse policy?

<details>
<summary>Show answer</summary>

Hold outputs fixed and swap graders to detect a change in judgment. Hold the grader fixed and compare policies to measure performance under one rule. Independent truth is still needed to decide whether stricter means more accurate.

</details>

## 6. Summary & Further Reading

- Refitting only on the previous sample can narrow individual runs even when the mean across runs stays fixed.
- Precision among accepted samples depends on both the verifier and the base rate of correct answers.
- Report training coverage, held-out Pass@1 and tasks lost across attempt budgets separately.

Even identical KL logs can conceal different updates. Appendix A shows how to audit the gradient itself.

**Further reading**

[Model Collapse](https://arxiv.org/abs/2305.17493) · [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) · [HumanEval and Pass@k](https://arxiv.org/abs/2107.03374)

[Algorithm index](../../../ALGORITHMS.md)

---

[Previous: 28](ch28_rsi_search_distill_evolution.md) · [Tutorial Index](../README.md) · [Next: Appendix A](../appendix/appendix_a_theoretical_synthesis.md)
