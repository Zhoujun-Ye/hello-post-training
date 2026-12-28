[简体中文](../../zh/part2-post-training/ch09_grpo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 09 · GRPO: Several Attempts at One Prompt

> [!NOTE]
> **Core Question**: Without a critic, how can other answers to the same prompt put a score in context?
>
> **Learning Goals**: Compute group advantages, compare three updates and estimate mixed-group yield under a budget.
>
> **Prerequisites & Exercises**: Chapters 03, 06 and 07; Exercises 15–19.
>
> **Est. Time**: 60 minutes.

## 1. Why This Matters: A Concrete Scenario

A score of 0.6 might be outstanding on a hard problem and poor on an easy one. PPO trains a critic to estimate prefix value. Group Relative Policy Optimization (GRPO) asks instead: **how did other attempts by this policy on this prompt fare?** It saves critic memory and training at the cost of repeated generation and coarse credit assignment.

## 2. Visual Intuition & Worked Example

![Figure 07: One success, three failures and the effect of length on token weights](../../../assets/figures/fig07_grpo_group_advantage.svg)

Start at the top: the mean is 0.25 and the population standard deviation is about 0.433, so the winner gets about $0.75/0.433=1.73$. The lower panel asks how many tokens share that advantage.

Sample four answers for one prompt. Only the first passes. Compare three transformations, ignoring numerical stabilizers:

```text
reward               1        0        0        0
minus group mean    .75     -.25     -.25     -.25
GRPO               1.732   -0.577   -0.577   -0.577
RLOO               1.000   -0.333   -0.333   -0.333
```

For the first answer the other three average zero. For the second they average one third. GRPO uses the same mean and standard deviation for all four. Matching signs in these rows does not imply matching weights across prompts.

## 3. Core Math & Algorithm Breakdown

### What does local standardization amplify?

For a given $x$, draw $G$ independent responses from $b=\pi_{\theta_{\mathrm{old}}}$ and verify them to obtain $R_i$. Use the population standard deviation and broadcast to valid tokens:

```math
\bar{R}=\frac{1}{G}\sum_i R_i,\quad
\hat{\sigma}^2=\frac{1}{G}\sum_i(R_i-\bar{R})^2,\quad
\hat{A}_{i,t}=\hat{A}_i=\frac{R_i-\bar{R}}{\hat{\sigma}+\delta}.
```

Binary rewards satisfy $R_i^2=R_i$, so $\hat{\sigma}^2=\hat{p}-\hat{p}^2$ with $\hat{p}=\bar{R}$. For a mixed group and negligible $\delta$,

```math
\hat{A}_{\mathrm{pass}}=\sqrt{\frac{1-\hat{p}}{\hat{p}}},\qquad
\hat{A}_{\mathrm{fail}}=-\sqrt{\frac{\hat{p}}{1-\hat{p}}}.
```

A lone success receives $\sqrt{G-1}$. This amplifies a rare win **once observed**. All-pass and all-fail groups have zero numerators; a stabilizer cannot create contrast, though an additional KL term can remain active.

### From response advantage to token gradient

At each sampled prefix write $r_{i,t}=\pi_\theta/b$ and $u_{i,t}=\pi_{\mathrm{ref}}/\pi_\theta$. Using Chapter 07’s one-sided clipping, maximize

```math
F(r,A)=\min(rA,\mathrm{clip}(r,1-\epsilon,1+\epsilon)A),\quad
k_3(u)=u-1-\log u.
```

```math
J=\mathbb{E}\left[\frac{1}{G}\sum_i\frac{1}{L_i}\sum_{t=1}^{L_i}
\left(F(r_{i,t},\hat{A}_{i})-\beta k_3(u_{i,t})\right)\right].
```

At collection, ignoring KL, $\nabla_\theta r=r\nabla_\theta\log\pi_\theta$ gives a score coefficient of $\hat{A}_ i/(G L_i)$ per token. With equal advantage a correct 20-token answer gets five times the reinforcement per token of a correct 100-token one. Conversely a long failure is penalized less per token. This is length bias, not evidence of locating the mistaken step.

```text
responses, mask, log_old = cached_sample_groups(actor, prompts, attention_mask, G)
A = freeze(standardize_per_prompt(verify(responses, mask)))
if beta > 0: log_ref = frozen_reference_scores(prompts, responses, mask, attention_mask)
repeat epochs:
    for batch in prompt_batches:
        zero_grad()
        for chunk in split(batch):
            log_new = replay(chunk)
            gain = F(exp(log_new - chunk.log_old), chunk.A[..., None])
            if beta > 0: gain -= beta * k3(exp(chunk.log_ref - log_new))
            backward(-sum(masked_mean_per_response(gain, chunk.mask)) / batch.responses_count)
        step()
```

### RLOO and REINFORCE++: Separate centering from scaling

RLOO excludes the current answer from its baseline. For $G\gt 1$, subtract its score from the total:

```math
b_{-i}=\frac{G\bar{R}-R_i}{G-1},\qquad
R_i-b_{-i}=\frac{G}{G-1}(R_i-\bar{R}).
```

With conditionally independent on-policy draws and **summed** sequence log-probs, $g_i=\nabla_\theta\log\pi_\theta(y_i\mid x)$ is independent of the baseline, so $\mathbb{E}[b_{-i}g_i\mid x]=\mathbb{E}[b_{-i}\mid x]\nabla_\theta 1=0$. RLOO is unbiased; inclusive centering alone scales the expected gradient by $(G-1)/G$. Dividing by random length or local standard deviation invalidates this argument.

- REINFORCE++-Baseline centers per prompt and standardizes over all responses together, preserving relative scales. Exercise 15 adds $\beta(\log\pi_\theta-\log\pi_{\mathrm{ref}})^2/2$ to the loss.
- Plain REINFORCE++ subtracts k1 penalties in token rewards, adds the final score, computes undiscounted suffix sums and whitens across valid tokens. No group centering is required, so $G=1$ works.

| Update | Advantage scale | Within a response | Reference signal |
|---|---|---|---|
| GRPO (16) | Per-prompt standardization | Token mean | Optional direct k3 |
| RLOO (17) | Leave-one-out difference | Token sum | No added penalty |
| REINFORCE++ (18) | Global token-return whitening | Token mean | k1 in rewards |
| Baseline (15) | Center per prompt, standardize across responses | Token mean | k2 in loss |

### Why sampling and coverage can disagree

For success rate $p$, subtract all-pass and all-fail probabilities. With $B$ generations, multiply by the number of fresh groups to obtain the expected mixed count:

```math
q_G(p)=1-p^G-(1-p)^G,\qquad
\mathbb{E}[N_{\mathrm{mixed}}]=\lfloor B/G\rfloor\mathbb{E}_x[q_G(p_x)].
```

With $B=32,p=0.5$, $G=2$ yields 8 mixed groups in expectation versus 7 for $G=4$. Better odds per prompt need not mean more contrasts. Now consider the increasing function $f_k(p)=1-(1-p)^k$, concave for $k\gt 1$:

```math
\mathbb{E}_x[f_k(p_x)]\le f_k(\mathbb{E}_x[p_x]),\qquad
\Delta\mathrm{Pass@}k\approx\mathbb{E}_x[k(1-p_x)^{k-1}\Delta p_x].
```

Move two prompts from $(0.4,0.4)$ to $(0.9,0)$. Mean Pass@1 rises from 0.4 to 0.45 but Pass@2 falls from 0.64 to 0.495. Under fixed independent decoding a reversal requires regression somewhere, not necessarily less within-prompt diversity. Near zero success, marginal coverage gain approaches $k$ precisely as mixed groups disappear.

## 4. Engineering Insights & Common Pitfalls

For response lengths 1, 3 and 2 including EOS, active batch sizes should be 3, 2 and 1. On the second shrink keep the first of the two remaining rows, not the first original sample. Group advantages can look plausible even with a misaligned cache.

> [!WARNING]
> Audit rare wins. With sensitivity $s$, false-positive rate $\alpha$ and true pass rate $p$, the false fraction among recorded passes is $\alpha(1-p)/(sp+\alpha(1-p))$. For fixed positive $\alpha$ it approaches one on very hard prompts.

> [!TIP]
> A late arithmetic error penalizes the correct prefix too. Track mixed rate, response lengths and verifier errors separately from mean reward.

## 5. Hands-On Exercises & Self-Check

- [15_grpo.py](../../../exercises/15_grpo.py) · [Tests](../../../tests/test_15_grpo.py) · [Reference](../../../reference/15_grpo.py)
  `group_advantages`, `grpo_loss`, `rloo_advantages`, `rloo_loss`, `reinforce_plus_plus_advantages`, `reinforce_plus_plus_loss`, `reinforce_plus_plus_baseline_advantages`, `reinforce_plus_plus_baseline_loss`
- [16_grpo_step.py](../../../exercises/16_grpo_step.py) · [Tests](../../../tests/test_16_grpo_step.py) · [Reference](../../../reference/16_grpo_step.py)
  `grpo_step`
- [17_rloo_step.py](../../../exercises/17_rloo_step.py) · [Tests](../../../tests/test_17_rloo_step.py) · [Reference](../../../reference/17_rloo_step.py)
  `rloo_step`
- [18_reinforce_pp_step.py](../../../exercises/18_reinforce_pp_step.py) · [Tests](../../../tests/test_18_reinforce_pp_step.py) · [Reference](../../../reference/18_reinforce_pp_step.py)
  `reinforce_pp_step`
- [19_group_sampling.py](../../../exercises/19_group_sampling.py) · [Tests](../../../tests/test_19_group_sampling.py) · [Reference](../../../reference/19_group_sampling.py)
  `sampling_stats`, `filter_gradients`

### Implementation Checklist

**15 · Fixed trajectories.** Compare Section 3 with the steps below. Detach advantages: `[B,G]` for GRPO, RLOO and Baseline, `[B,G,T]` for plain REINFORCE++. GRPO returns zero for ties or singletons; RLOO requires G at least 2. Plain REINFORCE++ gives zeros for constant returns and masked positions. Require a valid token per response. Differentiate losses only through current valid log-probs, ignoring masked NaNs and infinities. GRPO here isolates clipping; only Baseline adds k2.

### 16–18 · One Rollout Format, Three Updates

**Inputs.** Implement each step independently with dropout off. Both `prompt_ids` and the required boolean `attention_mask` have shape `[B,P]`. Allow only left padding; reject empty or gapped prompts. Before sampling, raise `ValueError` unless `max_new_tokens` (T) is at least 1 and `temperature` (default 1) is finite and positive. Before sampling raise `ValueError` for G below 2 in 16 or 17, or below 1 in 18. Repeat each prompt and mask `group_size` (G) times consecutively so each group stays together.

**Cached generation is required.** Under `no_grad`, call `prefill(ids, mask)`, then `decode(last_ids, mask, cache)` with only the newest IDs `[N,1]` and the full-prefix mask. Both return next logits `[N,V]` and a cache. Forward and sample only unfinished rows in order using `torch.multinomial(probs, 1, generator=generator)`. When rows finish, shrink with `select_cache(cache, local_indices)` using indices local to the current batch before decoding. Count the first EOS 0, then zero-pad to T with a false mask. Stop when all finish. Freeze the selected log-probabilities recorded during generation.

Call `verify(ids, mask)` just once per batch on responses `[B,G,T]` and freeze the `[B,G]` scores. Raise `ValueError` before updating for any nonfinite used score.

**Replay without a cache.** Keep prompts and responses fixed. Never resample or differentiate through generation. For every full forward, concatenate prompt and response masks, slice to input width and pass as `attention_mask=`. Position `P-1+t` predicts zero-based response token t. Divide policy logits by the same temperature in both passes. Compute probabilities, log-probabilities, scores and losses in FP32.

- **16 · GRPO.** Per prompt center scores, divide by population standard deviation plus `1e-6` and broadcast over valid tokens. Default `beta=0` skips the reference. Before sampling raise `ValueError` for negative `beta` or positive `beta` without `reference`. For positive coefficients add `beta * (exp(d) - 1 - d)` to the clipped token loss, where `d` is frozen reference minus **current** log-probability. Differentiate through current.

- **17 · RLOO.** Subtract the mean of the other G−1 scores and broadcast the advantage. In one differentiable batched teacher-forced forward, multiply each advantage by its summed valid log-probs and negate the mean over `B*G` responses. Clear gradients, backpropagate and step once. No clipping, reference penalty, epoch or batching arguments.

- **18 · REINFORCE++.** Supply `reference` as the second argument. `beta` defaults to 0.1; at zero skip the reference and allow `None`. Subtract `beta * (old - ref)` per token using log-probabilities, adding the score at the last valid token. Compute undiscounted suffix sums. Center across all valid rollout tokens and divide by population standard deviation plus `1e-6`. Freeze token advantages; do not add another KL.

**16 and 18 only:** Match reference and policy temperatures. Compute advantages before splitting the rollout. Use negative clipped PPO gain per token with `exp(new - old)` and `clip_eps=0.2`. Average valid tokens within responses, then divide the sum of response means by the entire mini-batch response count. All three steps update only the actor.

**Batched updates for 16 and 18.** Before sampling require `epochs` (default 2) at least 1 and both mandatory sizes `mini_batch_size` and `micro_batch_size` to be positive integers counting prompts; otherwise raise `ValueError`. With `shuffle=True` (default false), use one `randperm` per epoch with the supplied generator. Keep groups intact and old scores and advantages fixed. Clear gradients once per mini-batch. Per micro-batch make one differentiable batched teacher-forced forward per trainable model. Backpropagate each chunk sum divided by the same mini-batch denominator, then step once. For each epoch divide the sum of pre-step numerators by total mass, including partial batches.

**Return a detached dictionary.** Response-only `ids`, boolean `mask`, `old_log_probs` and `advantages` have shape `[B,G,T]`, with masked entries zero. All three return a scalar `loss`, not a `losses` vector: the last weighted epoch loss for 16 and 18, the pre-step loss for 17.

### 19 · Mixed Groups and Retries

`sampling_stats` returns detached mixed probabilities `[N]`, a scalar expected count and globally filtered prompt weights `[N]`, in order. Count only complete groups; use zero weights if acceptance is impossible. Raise `ValueError` for G below 1 or a negative budget. Given `[N,D]` updates conditional on acceptance, `filter_gradients` returns three detached `[D]` expectations: unfiltered, fresh-prompt retries and fixed-prompt retries. Weight groups equally without KL; raise `ValueError` if any positive-mass prompt can never pass the filter.

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 15
bash run-test 16
bash run-test 17
bash run-test 18
bash run-test 19
```

### Self-Check

1. For $G=2$, what factor separates RLOO from inclusive centering?

<details>
<summary>Show answer</summary>

Twice as large. With scores 1 and 0, inclusive centering gives 0.5 and −0.5. Subtracting the other score gives 1 and −1.

</details>

2. Why can’t a larger weight on lone successes rescue all-fail groups?

<details>
<summary>Show answer</summary>

Every score equals the group mean. Scaling a zero advantage cannot create contrast. A separate reference penalty may have a gradient, but it does not reveal which answer was better.

</details>

## 6. Summary & Further Reading

- Group standardization amplifies observed rare wins but gets no contrast from ties.
- RLOO sums token scores. GRPO averages within responses. REINFORCE++ whitens token returns across the batch.
- More attempts per prompt leave fewer prompts in a fixed budget.

What if most groups fail outright and long failures incur only small per-token penalties? Chapter 10 compares changing the sampler with changing the denominator.

**Further reading**

[DeepSeekMath](https://arxiv.org/html/2402.03300#S4.SS1) · [ScaleRL](https://arxiv.org/html/2510.13786#S5) · [Yue et al.](https://arxiv.org/abs/2504.13837) · [Verifier errors](https://arxiv.org/html/2605.25252v1) · [OpenRLHF](https://openrlhf.readthedocs.io/en/latest/agent_training.html) · [Algorithm Index](../../../ALGORITHMS.md)

---

[Previous: 08](ch08_dpo.md) · [Tutorial Index](../README.md) · [Next: 10](ch10_dapo_drgrpo.md)
