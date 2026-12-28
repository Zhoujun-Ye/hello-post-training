[简体中文](../../zh/part2-post-training/ch11_gspo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 11 · GSPO and TIS: Two Ratios, Two Problems

> [!NOTE]
> **Core Question**: When should clipping act on a whole response, and when is engine correction needed?
>
> **Learning Goals**: Derive the geometric ratio, predict which gradients survive and distinguish GSPO from TIS.
>
> **Prerequisites & Exercises**: Chapters 07, 09 and 10; Exercise 23, with Exercises 20 and 29 for comparison.
>
> **Est. Time**: 35 minutes.

## 1. Why This Matters: A Concrete Scenario

You are inspecting a proof that passed verification. The first selected token gained 44% in probability, while the next changed by the reciprocal factor.

An answer earns one score. Why are some tokens clipped while others still learn? And why might replay probabilities disagree with generation before a single optimizer step? **One question concerns the unit of a clipping decision; the other concerns the distribution that actually produced the sample.**

Group Sequence Policy Optimization (GSPO) clips whole answers. Truncated Importance Sampling (TIS) caps weights used to correct engine mismatch. Start by separating the two comparisons.

## 2. Visual Intuition & Worked Example

![Figure 08: Compare the clipping unit in the GRPO and GSPO rows](../../../assets/figures/fig08_rlvr_family_compare.svg)

Compare GRPO and GSPO. Both weight responses equally, but only GSPO combines valid positions before clipping. Trace the same log ratios along both paths below.

```mermaid
flowchart TD
    A["Valid token log ratios"] --> B["GRPO: exponentiate each"]
    B --> C["Clip per token, then average gains"]
    A --> D["GSPO: average within response"]
    D --> E["Exponentiate for the geometric ratio"]
    E --> F["Clip once per response"]
```

Suppose two valid tokens have new-to-old ratios 1.44 and $1/1.44$, with positive advantage. Use a symmetric tolerance of 0.2 for illustration:

```text
                         token 1        token 2
ratio                     1.44           0.6944...
GRPO gate                 flat           active
GSPO mean log-ratio       (log(1.44) + log(1/1.44)) / 2 = 0
GSPO ratio                exp(0) = 1
GSPO gate                 active         active
```

The second token is below the band, but positive advantage calls for recovery. In GSPO the shifts cancel and the whole answer remains active. The arithmetic mean, about 1.067, is not the statistic used here.

## 3. Core Math & Algorithm Breakdown

### Sequence-Level Importance Ratio: Average logs before exponentiating

Let $h_{i,t}=(x,y_{i,\lt t})$, $b=\pi_{\theta_{\mathrm{old}}}$ and $L_i$ be the valid response length. Autoregressive factorization gives the exact sequence ratio:

```math
r_{i,t}=\frac{\pi_\theta(y_{i,t}\mid h_{i,t})}{b(y_{i,t}\mid h_{i,t})},\qquad
\frac{\pi_\theta(y_i\mid x)}{b(y_i\mid x)}
=\prod_{t=1}^{L_i}r_{i,t}.
```

If every step has ratio 1.01, the product exceeds twenty thousand after 1,000 steps. Log space avoids intermediate product overflow but does not change that weight. GSPO raises the product to the power $1/L_i$:

```math
u_i=\frac{1}{L_i}\sum_{t=1}^{L_i}
[\log\pi_\theta(y_{i,t}\mid h_{i,t})-\log b(y_{i,t}\mid h_{i,t})],
\qquad s_i=e^{u_i}=\left(\prod_t r_{i,t}\right)^{1/L_i}.
```

Now the answer is 1.01. This geometric mean is a surrogate, no longer an exact change of sequence measure. Keep the group-standardized advantage $\hat{A}_ i=(R_i-\bar{R})/(\hat{\sigma}+\delta)$ and compare once per answer:

```math
J_{\mathrm{GSPO}}=\mathbb{E}\left[\frac{1}{G}\sum_i
\min(s_i\hat{A}_i,\mathrm{clip}(s_i,1-\epsilon_l,1+\epsilon_h)\hat{A}_i)\right].
```

### A shared gate, not a shared direction

Write $g_{i,t}=\nabla_\theta\log\pi_\theta(y_{i,t}\mid h_{i,t})$. The old policy is frozen, so $\nabla_\theta u_i=\sum_t g_{i,t}/L_i$. The exponential chain rule gives $\nabla_\theta s_i=s_i\nabla_\theta u_i$. With $I$ indicating the active branch, away from kinks and without KL, the contributions before group averaging are

```math
\nabla_\theta J_i^{\mathrm{GRPO}}=\frac{\hat{A}_{i}}{L_i}\sum_t I_{i,t}r_{i,t}g_{i,t},
\qquad
\nabla_\theta J_i^{\mathrm{GSPO}}=I_i\frac{s_i\hat{A}_{i}}{L_i}\sum_t g_{i,t}.
```

The gate $I_i$ is zero for positive advantage above $1+\epsilon_h$ or negative advantage below $1-\epsilon_l$. When generation and replay match at collection, all ratios equal one and the expressions coincide. Reuse reveals the difference: GSPO shares one coefficient across valid positions, but their score vectors still differ.

```text
ids, mask, old = cached_sample_groups(actor, prompts, attention_mask, G)
A = freeze(standardize_per_prompt(verify(ids, mask)))
repeat epochs:
    for batch in prompt_batches:
        zero_grad()
        for chunk in split(batch):
            new = replay_log_probs(chunk)
            u = sum_valid(new - chunk.old, chunk.mask) / count_valid_per_response(chunk.mask)
            s = exp(u)
            gain = minimum(s * chunk.A, clamp(s, 1-low, 1+high) * chunk.A)
            backward(-sum(gain) / batch.responses_count)
        step()
```

### TIS: Who generated the data before optimization?

At one checkpoint, quantization, parallelism, batching and numerical kernels can make inference distribution $a=\pi_{\mathrm{infer}}$ differ from the old training-side distribution $b=\pi_{\mathrm{train}}$. Factor a token ratio:

```math
\frac{\pi_\theta}{a}=\underbrace{\frac{\pi_\theta}{b}}_{\mathrm{update}}
\underbrace{\frac{b}{a}}_{\mathrm{engine}}.
```

The total ratio on the left can differ from one before training starts. At fixed prefix, if $a$ covers the support of $b$, then $\rho(v)=b(v)/a(v)$ yields $\mathbb{E}_ a[\rho f]=\sum_v b(v)f(v)=\mathbb{E}_ b[f]$. This corrects conditional actions, not missing prefixes.

A tail token with $a(v)=0.001,b(v)=0.02$ gets weight 20. Cap it at $C=5$. For the indicator of that token, expected contribution falls from 0.02 to 0.005. The missing 0.015 is the magnitude of the truncation bias. In general, with $(z)_ {+}=\max(z,0)$, use $\min(\rho,C)=\rho-(\rho-C)_ {+}$:

```math
\mathbb{E}_{a}[\min(\rho,C)f]=\mathbb{E}_{b}[f]-\mathbb{E}_{a}[(\rho-C)_+f].
```

A smaller cap limits tail influence but discards more weight. For signed $f$ the bias need not have a fixed sign. Taking $C$ to infinity restores exact correction and potentially high variance.

| Quantity | Aggregation or cap | Purpose |
|---|---|---|
| Exact sequence ratio | Product over valid tokens | Reweight whole responses |
| GSPO | Mean log ratio, then exponentiate and clip | One clipping decision per response |
| TIS | Upper-cap the training-snapshot to engine token ratio | Limit the tail of engine correction |

## 4. Engineering Insights & Common Pitfalls

Freeze one rollout. Before updating, compare engine and training scores for the same token. Then measure the change in training scores after the step. The first gap diagnoses engine mismatch; the second measures parameter drift. Exercise 23 records generation-time old scores, not a separate training snapshot.

> [!WARNING]
> MoE routing changes can spike local ratios. Changing one log-ratio by $d$ moves $\log s_i$ by only $d/L_i$, but opposite shifts can also hide each other. Monitor token tails and sequence clipping separately rather than copying PPO tolerances.

> [!NOTE]
> Engine mismatch can occur at identical weights. Policy lag arises from stale asynchronous checkpoints even with identical engines. Bounding staleness trades throughput for bias; it is distinct from TIS.

## 5. Hands-On Exercises & Self-Check

- [23_gspo_step.py](../../../exercises/23_gspo_step.py) · [Tests](../../../tests/test_23_gspo_step.py) · [Reference](../../../reference/23_gspo_step.py)
  `gspo_step`
- Revisit: [20_rlvr_variants.py](../../../exercises/20_rlvr_variants.py) · [Tests](../../../tests/test_20_rlvr_variants.py) · [Reference](../../../reference/20_rlvr_variants.py)
  `informative_groups`, `dapo_loss`, `dr_grpo_loss`, `gspo_loss`, `cispo_loss`, `overlong_penalty`
- Revisit: [29_rollout_correction.py](../../../exercises/29_rollout_correction.py) · [Tests](../../../tests/test_29_rollout_correction.py) · [Reference](../../../reference/29_rollout_correction.py)
  `token_tis_weights`

### Implementation Checklist

**Inputs.** Implement each step independently with dropout off. Both `prompt_ids` and the required boolean `attention_mask` have shape `[B,P]`. Allow only left padding; reject empty or gapped prompts. Before sampling, raise `ValueError` unless `max_new_tokens` (T) is at least 1 and `temperature` (default 1) is finite and positive. Also raise `ValueError` before sampling if G is below 2. Repeat each prompt and mask `group_size` (G) times consecutively so each group stays together.

**Cached generation is required.** Under `no_grad`, call `prefill(ids, mask)`, then `decode(last_ids, mask, cache)` with only the newest IDs `[N,1]` and the full-prefix mask. Both return next logits `[N,V]` and a cache. Forward and sample only unfinished rows in order using `torch.multinomial(probs, 1, generator=generator)`. When rows finish, shrink with `select_cache(cache, local_indices)` using indices local to the current batch before decoding. Count the first EOS 0, then zero-pad to T with a false mask. Stop when all finish. Freeze the selected log-probabilities recorded during generation.

Call `verify(ids, mask)` just once per batch on responses `[B,G,T]` and freeze the `[B,G]` scores. Raise `ValueError` before updating for any nonfinite used score.

**Replay without a cache.** Keep prompts and responses fixed. Never resample or differentiate through generation. For every full forward, concatenate prompt and response masks, slice to input width and pass as `attention_mask=`. Position `P-1+t` predicts zero-based response token t. Divide policy logits by the same temperature in both passes. Compute probabilities, log-probabilities, scores and losses in FP32.

**23 · Clip once per response.** Center scores per prompt and divide by population standard deviation plus `1e-6`. Broadcast frozen advantages to valid tokens for the return value, but use one advantage per response in the loss. Compute `r = exp(mean_valid(new - old))`, then `c = clip(r, 1-low, 1+high)`. The default is `clip_eps=(3e-4, 4e-4)`; a scalar requests symmetric clipping. Sum `min(r*A, c*A)` over responses, negate and divide by the full mini-batch response count, not token count.

**Batched updates.** Before sampling require `epochs` (default 2) at least 1 and both mandatory sizes `mini_batch_size` and `micro_batch_size` to be positive integers counting prompts; otherwise raise `ValueError`. With `shuffle=True` (default false), use one `randperm` per epoch with the supplied generator. Keep groups intact and old scores and advantages fixed. Clear gradients once per mini-batch. Per micro-batch make one differentiable batched teacher-forced forward per trainable model. Backpropagate each chunk sum divided by the same mini-batch denominator, then step once. For each epoch divide the sum of pre-step numerators by total mass, including partial batches.

**Return a detached dictionary.** Response-only `ids`, boolean `mask`, `old_log_probs` and `advantages` have shape `[B,G,T]`, with masked entries zero. `losses` holds the weighted loss per epoch, shape `[epochs]`.

**20 and 29 · Test separately.** `gspo_loss` takes `[N,T]` new and old log-probs and a boolean mask plus `[N]` advantages. Require at least one valid token per response; only `new` receives gradients. `token_tis_weights` instead caps `exp(old - rollout)` from above at positive `cap` on `[B,T]` inputs. Return detached same-shape weights with masked entries zero. Do not add TIS arguments to 23.

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 23
bash run-test 20
bash run-test 29
```

### Self-Check

1. For reciprocal token ratios, does a sequence ratio of one imply zero gradient?

<details>
<summary>Show answer</summary>

No. A ratio of one is on the active branch. The gradient still contains the advantage times the mean score vector. Canceling log ratios need not cancel their gradients.

</details>

2. Can raising the TIS cap recover a token that inference never samples but training assigns positive probability?

<details>
<summary>Show answer</summary>

No. An action with zero sampling probability never appears in the estimate. Raising the cap cannot change that support.

</details>

## 6. Summary & Further Reading

- The geometric mean controls scale but is not the exact sequence importance weight.
- GSPO shares a clipping decision, not a gradient direction.
- TIS caps the engine correction, trading bias for less influence from the tail.

Once a response reaches the plateau, its direct policy gradient disappears. Chapter 12 shows how CISPO caps the weight while keeping the log-probability differentiable.

**Further reading**

[GSPO](https://arxiv.org/abs/2507.18071) · [TIS](https://www.opt-ml.org/papers/2025/paper116.pdf) · [AReaL](https://proceedings.neurips.cc/paper_files/paper/2025/hash/33c00862bfa29ac72ecf630a41e19352-Abstract-Conference.html) · [Algorithm Index](../../../ALGORITHMS.md)

---

[Previous: 10](ch10_dapo_drgrpo.md) · [Tutorial Index](../README.md) · [Next: 12](ch12_cispo.md)
