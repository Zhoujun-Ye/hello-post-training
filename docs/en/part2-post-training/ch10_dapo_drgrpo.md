[简体中文](../../zh/part2-post-training/ch10_dapo_drgrpo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 10 · DAPO and Dr. GRPO: What Weights Each Token?

> [!NOTE]
> **Core Question**: Why does changing the denominator change the learning signal from a long failure?
>
> **Learning Goals**: Separate filtering from shaping, calculate token weights and accumulate gradients with the right denominator.
>
> **Prerequisites & Exercises**: Chapters 07 and 09; Exercises 20–22.
>
> **Est. Time**: 50 minutes.

## 1. Why This Matters: A Concrete Scenario

In long-horizon RLVR, wrong answers keep getting longer. Does the policy favor verbosity, or does the loss penalize each step of a long failure less? DAPO changes clipping, sampling, reduction and reward. Dr. GRPO asks a narrower question: **what if we remove both sample-dependent divisors?**

## 2. Visual Intuition & Worked Example

![Figure 08: Clipping bounds and normalization in GRPO, DAPO and Dr. GRPO](../../../assets/figures/fig08_rlvr_family_compare.svg)

Read the first three rows. Multiply each advantage by the normalization factor and track the coefficient of a single token in the wrong answer.

Freeze one pair: a correct 2-token answer and a wrong 8-token answer, with rewards 1 and 0 and a length limit of 10. Disable length penalties and ignore stabilizers. Centering gives $\pm0.5$; standardization gives $\pm1$. At equal policies without KL:

| Method | Per correct token | Per wrong token | Coefficient sums per answer |
|---|---:|---:|---|
| GRPO | +0.25 | -0.0625 | +0.5, -0.5 |
| DAPO | +0.10 | -0.10 | +0.2, -0.8 |
| Dr. GRPO | +0.025 | -0.025 | +0.05, -0.2 |

GRPO assigns equal reduction weight to answers. The other methods share a denominator across valid tokens. The last column sums coefficients only: score vectors point in different directions, so these are not gradient norms.

## 3. Core Math & Algorithm Breakdown

### Four DAPO changes

**1. Clip-Higher.** At a given prefix, increasing old probability $p_0$ by $\Delta p$ gives $r=\pi_\theta/\pi_{\theta_{\mathrm{old}}}=1+\Delta p/p_0$. Moving from 0.01 to 0.0125 or 0.50 to 0.5025 adds the same amount but gives ratios 1.25 and 1.005.

```math
F_{a,b}(r,A)=\min(rA,\mathrm{clip}(r,1-a,1+b)A).
```

With $a=0.2,b=0.28$, the rare positive-advantage token at 1.25 still has a gradient where symmetric 0.2 would flatten it. The negative-advantage floor remains 0.8. This extends the incentive to reinforce exploratory actions, not a hard probability constraint.

**2. Dynamic Sampling.** Keep a group by correctness $c_i\in\lbrace0,1\rbrace$, with event $E=\lbrace0\lt \sum_i c_i\lt G\rbrace$. For independent draws at pass rate $p_x$, subtract all-pass and all-fail cases and apply Bayes’ rule:

```math
q_G(x)=1-p_x^G-(1-p_x)^G,\qquad
p_{\mathrm{eff}}(x)=\frac{p_{\mathcal{D}}(x)q_G(x)}{\mathbb{E}_{x'\sim p_{\mathcal{D}}}[q_G(x')]}.
```

With fresh independent prompts, expect $1/\mathbb{E}[q_G]$ proposals per acceptance. Two equally common prompt types with pass rates 0.5 and 0.9 have acceptance rates 0.5 and 0.18 for $G=2$. The first now accounts for $0.5/0.68\approx74\%$ of retained groups. This mix evolves with the policy.

**3. Token-level reduction.** For responses $I$ in retained groups, let $L_i$ count valid tokens and $A_i$ be standardized within each prompt. Without reference KL maximize

```math
J_{\mathrm{DAPO}}=\mathbb{E}\left[
\frac{\sum_{i\in I}\sum_{t=1}^{L_i} F_{a,b}(r_{i,t},A_i)}
{\sum_{i\in I}L_i}\right].
```

Divide once over the retained batch. If microbatches have 10 and 90 valid tokens, combine their means in a 1:9 ratio, not equally.

**4. Overlong reward shaping.** Hard truncation can conflate unfinished reasoning with wrong reasoning. For limit $T$ and window $0\lt W\le T$, introduce a gradual length cost:

```math
P(L)=\mathrm{clip}\left(\frac{T-W-L}{W},-1,0\right),\qquad R_i=\mathrm{score}_i+P(L_i).
```

With $T=100,W=20$, lengths 80, 90, 100 and 110 receive 0, -0.5, -1 and -1. Compute advantages from $R_i$ without differentiating discrete length. Wider windows start penalizing shorter answers too.

```text
for batch in initial_then_reserve:
    samples = cached_sample_and_freeze(batch.prompts, batch.attention_mask, G)
    acc, score = verify_and_split_fields(batch.verifier, samples)
    keep = nonconstant_per_group(acc)
    fill_slots_in_order(batch, samples, score, keep)
    if full: break
if any_survivors:
    retained = compact_filled_slots()
    A = freeze(standardize_per_group(retained.score + optional_length_penalty))
    repeat epochs: minimize_by_prompt_batch(-retained_token_mean(F_low_high(r, A)))
```

### Dr. GRPO: What does a fixed denominator change?

Keep the group mean baseline, omit the standard deviation and restore symmetric clipping. For one group,

```math
D_i=R_i-\bar{R},\qquad
J_{\mathrm{Dr.GRPO}}=\mathbb{E}\left[
\frac{1}{GT}\sum_i\sum_{t=1}^{L_i} F_{\epsilon,\epsilon}(r_{i,t},D_i)\right].
```

At the active starting point $\nabla_\theta r=\nabla_\theta\log\pi_\theta$. Write each gradient as a weighted sum of scores. With $A_i=D_i/(\hat{\sigma}+\delta)$, the one-group coefficients are

```math
w_{i,t}^{\mathrm{GRPO}}=\frac{A_i}{G L_i},\qquad
w_{i,t}^{\mathrm{DAPO}}=\frac{A_i}{\sum_j L_j},\qquad
w_{i,t}^{\mathrm{Dr.GRPO}}=\frac{D_i}{GT}.
```

With shaping off, double every length within the limit: DAPO halves each token coefficient; Dr. GRPO leaves it unchanged. For binary rewards $\sum_i D_i^2/G=\hat{p}(1-\hat{p})$, so centered mean square peaks at medium difficulty. Standardization brings nondegenerate groups toward unit mean square. This choice is independent of length reduction.

Hold the policies, groups and clipping branches fixed, with length shaping off. Compare existing token coefficients, ignoring the tiny standardization stabilizer:

| Change one thing at a time | GRPO | DAPO | Dr. GRPO |
|---|---|---|---|
| Lengthen one response within budget | Dilute only that response | Dilute the retained batch | Existing coefficients unchanged |
| Raise only the budget | No change | No change | All coefficients shrink |
| Double scores within a group | Nearly unchanged | Nearly unchanged | Coefficients double |

## 4. Engineering Insights & Common Pitfalls

Take `acc=[1,0]` and `score=[1,0]`. Penalize the long winner by 1 and the short failure by 0. Both shaped scores are now zero, yet the group contributes a nonzero denominator. With the paper’s +1 and −1 raw scores the same penalty would not erase the gap.

> [!WARNING]
> Never filter on shaped scores. Reject all-correct groups even with unequal lengths. Retain mixed groups even if shaped scores tie, including them in the denominator. Excessive penalties can hurt long reasoning; check accuracy by length.

> [!NOTE]
> Filtering changes the retained prompt mix. Yet with equal group weights and exactly zero rejected updates, global resampling only rescales the expected update by a constant. Token weighting or shaping calls for a new analysis.

## 5. Hands-On Exercises & Self-Check

- [20_rlvr_variants.py](../../../exercises/20_rlvr_variants.py) · [Tests](../../../tests/test_20_rlvr_variants.py) · [Reference](../../../reference/20_rlvr_variants.py)
  `informative_groups`, `dapo_loss`, `dr_grpo_loss`, `gspo_loss`, `cispo_loss`, `overlong_penalty`
- [21_dapo_step.py](../../../exercises/21_dapo_step.py) · [Tests](../../../tests/test_21_dapo_step.py) · [Reference](../../../reference/21_dapo_step.py)
  `dapo_step`
- [22_dr_grpo_step.py](../../../exercises/22_dr_grpo_step.py) · [Tests](../../../tests/test_22_dr_grpo_step.py) · [Reference](../../../reference/22_dr_grpo_step.py)
  `dr_grpo_step`

### Implementation Checklist

**20 · Fixed trajectories.** `informative_groups` maps boolean `[B,G]` outcomes to mixed-group flags `[B]`. Both `dapo_loss` and `dr_grpo_loss` differentiate only `new [B,G,T]`. The former takes `[B,G]` advantages and keep flags, returning differentiable zero without active tokens. The latter takes `[B,G]` raw rewards and divides by `B*G*max_completion_length`, with configured length at least T. `overlong_penalty` returns same-shape float penalties and raises `ValueError` unless the window is positive and at most the limit. See Chapters 11 and 12 for `gspo_loss` and `cispo_loss`.

### 21 and 22 · Sample Before Choosing the Denominator

**Inputs.** Implement each step independently with dropout off. Both `prompt_ids` and the required boolean `attention_mask` have shape `[B,P]`. Allow only left padding; reject empty or gapped prompts. Before sampling, raise `ValueError` unless `max_new_tokens` (T) is at least 1 and `temperature` (default 1) is finite and positive. Also raise `ValueError` before sampling if G is below 2. Repeat each prompt and mask `group_size` (G) times consecutively so each group stays together.

**Cached generation is required.** Under `no_grad`, call `prefill(ids, mask)`, then `decode(last_ids, mask, cache)` with only the newest IDs `[N,1]` and the full-prefix mask. Both return next logits `[N,V]` and a cache. Forward and sample only unfinished rows in order using `torch.multinomial(probs, 1, generator=generator)`. When rows finish, shrink with `select_cache(cache, local_indices)` using indices local to the current batch before decoding. Count the first EOS 0, then zero-pad to T with a false mask. Stop when all finish. Freeze the selected log-probabilities recorded during generation.

**21 · DAPO.** Before sampling validate `length_window`: default 0 skips the penalty function; otherwise require `[1,T]`. Call `verify(ids, mask)` once per batch on `[B,G,T]` responses. For a dictionary, both `acc` and `score` are `[B,G]`. Keep mixed groups by binary `acc` alone and train on raw `score` (+1 correct, −1 incorrect in the paper). A single tensor supplies both roles: keep groups with nonconstant raw scores. Raise `ValueError` for an invalid window and, before updating, for nonfinite verifier fields or nonbinary `acc`.

1. `reserve=()` may instead be a finite lazy iterable of `(prompts, verifier, attention_mask)` triples with width P and variable row counts. Use each batch's verifier. Refill holes in order with qualifying groups, moving prompt masks, responses and old scores together. Leave inputs unchanged and never fetch a batch after filling the last slot.
2. Only after filtering and refill add Section 3's length penalty to raw scores. Center per prompt, divide by population standard deviation plus `1e-6` and broadcast to valid tokens. Retained groups still count if shaping creates a tie. Replay only retained groups with gradients. Use negative clipped PPO gain on `exp(new - old)` with `eps_low=0.2`, `eps_high=0.28`. Divide by all retained valid tokens in the mini-batch.

**22 · Dr. GRPO.** Call `verify(ids, mask)` once per batch for frozen `[B,G]` scores; raise `ValueError` before updating for nonfinite scores. Center per prompt without scaling and broadcast to valid tokens. Apply symmetric PPO clipping (`clip_eps=0.2`) to `exp(new - old)`. Divide the negative sum of valid gains by the current mini-batch prompt count times `G*T`, even with early stops.

**Replay without a cache.** Keep prompts and responses fixed. Never resample or differentiate through generation. For every full forward, concatenate prompt and response masks, slice to input width and pass as `attention_mask=`. Position `P-1+t` predicts zero-based response token t. Divide policy logits by the same temperature in both passes. Compute probabilities, log-probabilities, scores and losses in FP32.

**Batched updates.** Before sampling require `epochs` (default 2) at least 1 and both mandatory sizes `mini_batch_size` and `micro_batch_size` to be positive integers counting prompts; otherwise raise `ValueError`. With `shuffle=True` (default false), use one `randperm` per epoch with the supplied generator. Keep groups intact and old scores and advantages fixed. Clear gradients once per mini-batch. Per micro-batch make one differentiable batched teacher-forced forward per trainable model. Backpropagate each chunk sum divided by the same mini-batch denominator, then step once. For each epoch divide the sum of pre-step numerators by total mass, including partial batches.

**Return a detached dictionary.** Response-only `ids`, boolean `mask`, `old_log_probs` and `advantages` have shape `[B,G,T]`, with masked entries zero. `losses` holds the weighted loss per epoch, shape `[epochs]`. 21 also returns the resulting `prompt_ids` and `attention_mask`, both `[B,P]`. Unfilled slots retain their original rows with zero advantages. If none survive, skip every update and return `losses` of shape `[0]`.

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 20
bash run-test 21
bash run-test 22
```

### Self-Check

1. Why not subtract penalties before filtering an all-correct group with one long answer?

<details>
<summary>Show answer</summary>

Filtering on a shaped difference would mistake length for a correctness contrast. The raw correctness flags are unanimous, so reject the group.

</details>

2. With shaping disabled and responses unchanged, which reduction changes when only the configured limit rises?

<details>
<summary>Show answer</summary>

Only Dr. GRPO. Realized lengths and valid counts stay fixed, but doubling the configured budget halves each of its coefficients.

</details>

## 6. Summary & Further Reading

- Filter and refill by correctness before computing advantages from shaped scores.
- DAPO widens the upper bound and divides by retained valid tokens.
- Dr. GRPO centers without scaling and divides by the configured generation budget.

All three still clip token by token. Chapter 11 combines the ratios within an answer before making a single clipping decision.

**Further reading**

[DAPO](https://arxiv.org/abs/2503.14476) · [Dr. GRPO](https://arxiv.org/abs/2503.20783) · [Qwen2.5-32B recipe](https://github.com/verl-project/verl-recipe/blob/main/dapo/run_dapo_qwen2.5_32b.sh) · [Algorithm Index](../../../ALGORITHMS.md)

---

[Previous: 09](ch09_grpo.md) · [Tutorial Index](../README.md) · [Next: 11](ch11_gspo.md)
