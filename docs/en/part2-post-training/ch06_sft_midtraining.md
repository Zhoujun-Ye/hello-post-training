[简体中文](../../zh/part2-post-training/ch06_sft_midtraining.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 06 · Mid-Training, SFT and Post-Training Evaluation

> [!NOTE]
> **Core Question**: If two programs pass every test, what teaches the model to prefer one?
>
> **Learning Goals**: Distinguish training signals, derive SFT weights and compute Pass@k and a majority vote.
>
> **Prerequisites & Exercises**: Chapters 01 and 03; Exercises 06–08.
>
> **Est. Time**: 35 minutes.

## 1. Why This Matters: A Concrete Scenario

Two programs pass every test. One has a clear boundary check; the other lists dozens of special cases. **Can a pass bit teach the model which one you prefer?** Before choosing an optimizer, ask which distinctions the feedback actually makes.

Demonstrations show how people write. Preference pairs can rank two correct answers. InstructGPT learns a reward model to generalize comparisons to new responses; DPO fits the comparisons directly. A teacher can even supply next-token distributions, but on whose prefixes?

## 2. Visual Intuition & Worked Example

![Figure 04: Training examples and supervision from pretraining to agentic RL](../../../assets/figures/fig04_post_training_pipeline.svg)

Read down the last column. SFT specifies what to write next. A preference label can distinguish the two passing programs. The test suite alone cannot.

Mid-Training keeps next-token prediction but adapts positional encoding, trains on longer documents and mixes in more math, code and synthetic reasoning. SFT can then demonstrate a tool call, an error and a corrected argument. This order is not mandatory: on-policy distillation can consolidate specialist skills after RL.

Subtract the probability of 32 failures from one: $1-0.999^{32}\approx0.032$, but $1-0.95^{32}\approx0.806$. Raising single-draw success from 0.1% to 5% takes the chance of seeing a win in 32 independent draws from about 3.2% to 80.6%. That is the first role of a cold start: making good trajectories observable. Its second role survives even with unlimited sampling.

## 3. Core Math & Algorithm Breakdown

### What does the reference preserve?

Fix a prompt $x$. Let $C$ be the passing set, with $p=\pi(C\mid x)$ and $q=\pi_{\mathrm{ref}}(C\mid x)$ strictly between zero and one. Expected binary reward is just $p$. Factor each probability into class mass times conditional probability, then take logs and average:

```math
D_{\mathrm{KL}}(\pi \parallel \pi_{\mathrm{ref}})
=D_{\mathrm{KL}}(\mathrm{Bern}(p) \parallel \mathrm{Bern}(q))
+pD_C+(1-p)D_{C^c},
\qquad D_S=D_{\mathrm{KL}}(\pi(\cdot\mid S) \parallel \pi_{\mathrm{ref}}(\cdot\mid S)).
```

At fixed $p$, maximizing $p-\beta D_{\mathrm{KL}}$ with positive $\beta$ sets both conditional divergences to zero. Differentiating the remaining Bernoulli term gives the stationarity condition:

```math
1-\beta\log\frac{p^{\star}(1-q)}{q(1-p^{\star})}=0
\quad\Longrightarrow\quad
\frac{p^{\star}}{1-p^{\star}}=e^{1/\beta}\frac{q}{1-q}.
```

If the reference splits correct solutions 3:1 between two styles, the exact unrestricted sequence optimum still splits them 3:1. As a fixed reference, SFT thus supplies preferences the verifier never expressed. Shared parameters and finite rollouts need not preserve that split.

### From likelihood to prefix occupancy

Concatenate $z=(x,y)$ and mark only response targets with $m_t=1$. With $L=\sum_t m_t$, the sequence negative log-likelihood and the textbook’s equal-response loss are

```math
N_\theta=-\sum_t m_t\log\pi_\theta(z_t\mid z_{\lt t}),\qquad
\mathcal{L}_{\mathrm{SFT}}=\mathbb{E}_{(x,y)\sim\mathcal{D}_{\mathrm{SFT}}}[N_\theta/L].
```

First remove the length divisor. Write $P$ for demonstrations and $Q$ for the model. Expanding KL Divergence leaves a parameter-independent data entropy. Taking logs of the autoregressive products and summing out each suffix gives, at fixed $x$,

```math
\mathbb{E}_{P}[N_\theta]-\mathcal{H}(P)
=D_{\mathrm{KL}}(P \parallel Q)
=\sum_t\mathbb{E}_{h_t\sim d_t^P}
[D_{\mathrm{KL}}(P(\cdot\mid h_t) \parallel Q(\cdot\mid h_t))].
```

This proves the gradient equivalence of sequence MLE and forward KL. It also exposes the blind spot of teacher forcing: $h_t=(x,y_{\lt t})$ comes from demonstrations. After inventing a tool name the model may reach a prefix with no training supervision. This exposure bias motivates giving feedback on the student’s own rollouts.

### Two averages, one update

Two responses have 1 and 3 targets with mean losses 2 and 4. Equal-response averaging gives 3; the exercises use a global token mean of $(2+12)/4=3.5$. Splitting the batch must not change it.

```text
count = sum(mask[:, 1:])
if count == 0: return zero
optimizer.zero_grad()
for ids, mask in microbatches:
    predictions = actor(ids)[:, :-1].float()
    backward(sum_cross_entropy(predictions, ids[:, 1:], mask[:, 1:]) / count)
optimizer.step()
```

### Reliability, coverage and selection

Pass@1 is single-draw success. Use the complement for $k$ independent attempts. Given $c$ passes in $n$ independent draws, averaging over every subset of size $k$ yields an unbiased estimate without enumerating subsets:

```math
\mathrm{Pass@}k=1-(1-p)^k,\qquad
\widehat{\mathrm{Pass@}k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}.
```

For $n=5,c=2,k=3$, only one of ten subsets fails, giving 0.9. But if parsed answers are `B B A A C` and A is correct, Maj@3 selects B. Maj@k uses the mode, not an oracle, to choose an answer.

| Metric | Two correct draws out of five | What does it measure? |
|---|---|---|
| Pass@1 | 2/5 = 0.4 | How reliable is one draw? |
| Pass@3 | 1 − 1/10 = 0.9 | How often does a random triple contain a correct answer? |
| Maj@3 | B, B, A votes for B, a miss | Can we select correctly without a grader? |

## 4. Engineering Insights & Common Pitfalls

Trace a labeled row: `ids = [P1, P2, A1, EOS, PAD]`, `mask = [0, 0, 1, 1, 0]`. After shifting, just two predictions remain: P2 predicts A1 and A1 predicts EOS. If you read A1 from its own position, fix the shift before interpreting the loss curve.

> [!WARNING]
> A loss mask does not isolate attention. Keep prompts visible but unscored. Packed independent examples also need block-diagonal causal attention to prevent cross-example leakage.

> [!TIP]
> Hold decoding fixed and average per-prompt estimates. Rising mean Pass@1 with falling Pass@k signals lost coverage, not necessarily fewer distinct strategies within a prompt. Chapter 09 explains why.

## 5. Hands-On Exercises & Self-Check

- [06_masked_sft.py](../../../exercises/06_masked_sft.py) · [Tests](../../../tests/test_06_masked_sft.py) · [Reference](../../../reference/06_masked_sft.py)
  `masked_sft_loss`
- [07_sft_step.py](../../../exercises/07_sft_step.py) · [Tests](../../../tests/test_07_sft_step.py) · [Reference](../../../reference/07_sft_step.py)
  `sft_step`
- [08_post_training_metrics.py](../../../exercises/08_post_training_metrics.py) · [Tests](../../../tests/test_08_post_training_metrics.py) · [Reference](../../../reference/08_post_training_metrics.py)
  `pass_at_k`, `majority_at_k`

### Implementation Checklist

**06 · Masked loss.** Given `logits [B,T,V]` and integer `labels [B,T]`, predict each label from the preceding column. Skip column zero and `ignore_index` (default `-100`). Average negative log-likelihood over all valid targets. Unused logits get zero gradient; no targets means a differentiable zero. Compute and return FP32 for FP16/BF16 inputs, even when empty.

**07 · One update.** Work independently, without generation. With dropout off, teacher-force recorded `ids` and boolean `mask` (both `[B,L]`) in batches. Mask shifted targets to exclude prompts and right padding. `micro_batch_size=None` uses all rows; raise `ValueError` for a supplied row limit below 1. Clear gradients, divide each FP32 cross-entropy sum by the global valid count, accumulate and step once. Return the detached pre-step scalar. Empty rows contribute nothing; if all are empty return zero and skip even weight decay.

**08 · Per-prompt evaluation.** Let n be the sample count (axis `N`). Both functions raise `ValueError` unless $1\le k\le n$. From boolean `passed [B,N]`, compute coverage without replacement by products, not factorials or subset enumeration. Return float64 `[B]`. Vote on only the first k integer IDs in `answers [B,N]`, break ties by smallest ID, then compare with `gold [B]` and return boolean `[B]`.

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 6
bash run-test 7
bash run-test 8
```

### Self-Check

1. Does the 3:1 result follow if SFT only initializes sampling and is not the reference?

<details>
<summary>Show answer</summary>

No. The 3:1 split comes from the fixed reference conditioned on passing. Initialization alone gives binary reward no reason to preserve either style's share.

</details>

2. Why can summing microbatch means change the weight of long responses?

<details>
<summary>Show answer</summary>

Each mean divides by its own target count. With 1 and 3 targets, the lone target gets three times the weight of each other target. Divide both sums by 4 for equal token weights.

</details>

## 6. Summary & Further Reading

- A cold start makes successes easier to sample. A fixed reference can also preserve preferences within a reward class.
- The response mask selects targets; the denominator sets their weights.
- Pass@k measures whether a correct candidate exists. Maj@k measures whether the vote selects one.

Now the model sometimes writes a good program. Generation and testing cost time. Chapter 07 asks how far PPO can reuse those answers.

**Further reading**

[InstructGPT](https://arxiv.org/abs/2203.02155) · [DPO](https://arxiv.org/abs/2305.18290) · [DeepSeek-V4.1-Flash](https://arxiv.org/html/2609.19969v1#S5.SS1) · [Algorithm Index](../../../ALGORITHMS.md)

---

[Previous: 05](../part1-foundations/ch05_nstep_gae.md) · [Tutorial Index](../README.md) · [Next: 07](ch07_ppo.md)
