[简体中文](../../zh/part2-post-training/ch17c_rl_mismatch_sandboxes.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 17.3 · RL Infra III: Training-Inference Mismatch, Off-Policy Correction, and Sandboxes

> [!NOTE]
> **Core Question**: Why can PPO clip before the learner has made an update? Why can unreliable verification look like a worse policy?
>
> **Learning Goals**: Isolate same-version mismatch, derive the two-stage correction and diagnose failures from action and scoring records.
>
> **Prerequisites & Exercises**: Chapters 7, 11, 12, 16 and 17.2; Exercises 29 and 30.

## 1. Why Does One Token Have Three Probabilities?

### 1.1 Fix the History Before Asking Who Scored It

Return to the tool call from the previous chapter. We want to understand a particular edit after the model sees test output. Fix the prompt, earlier model outputs, tool observations and the edit so far, token for token. Now ask: **what probability did the already selected token have at this position?** Generating a better answer cannot answer that question.

| Record | Who scores the action | What it tells us |
|---|---|---|
| `rollout`, or $\log b$ | The generation engine at the draw, after all sampling transforms | Which behavior distribution produced the data? |
| `old`, or $\log o$ | The training engine replaying the frozen snapshot that generated this action | What changes if only the execution and sampling paths change? |
| `new`, or $\log n$ | The training engine replaying with current trainable parameters | With the execution path fixed, how much did updates change the score? |

All three are selected-action **log-probabilities** at the same history, not response scores or logits. The sampler records the first at the draw. The trainer uses teacher forcing, applies log-softmax at the position predicting the action and gathers the chosen token's entry. Including the action itself in the prefix used to predict it shifts the comparison by one position.

### 1.2 Which Snapshot Qualifies as Old?

The KL reference policy in Chapter 7 may remain fixed throughout training. To isolate engine mismatch, `old` must instead match the behavior version. For mixed-version trajectories use the action spans from Chapter 17.2 to recover different snapshots, supplying the complete history seen by each action. Saving scores before a snapshot retires avoids retaining every model forever.

Some systems freeze the actor only at dequeue time. This defines a coherent starting point for PPO, but the second factor now includes drift between generation and dequeue. Exercise 30 uses the actor before its first update. Before interpreting a curve labeled `old`, ask **when and with which weights** the score was computed.

## 2. Training-Inference Mismatch at Zero Lag

### 2.1 Build a Same-Snapshot Control

Set $\tau=0$: the learner has taken no extra step since the generation version. With an unchanged training path, $n=o$, but this does not imply $o=b$. Select records not filtered by reward or completion speed. Verify the version actually active, adapters, token IDs, positions, causal and padding masks, EOS and next-token alignment. Disable dropout and retain the original sampler settings.

Advance the generation engine along recorded actions without resampling. Replay the same prefixes on the learner. Compare **pre-transform** logits first, normalized probabilities after transforms second, then check which quantity the logs actually contain. If raw outputs already diverge, inspect model execution. If only post-transform outputs differ, inspect sampling. Record batch shapes too: isolation can inadvertently remove the original discrepancy.

### 2.2 Precision, Reduction Order and Batch Invariance

**Quantization changes operands.** FP8 or INT8 weights approximate original values within a limited representation. Group scales, rounding and saturation affect results. Quantized KV also changes the history read at the next step. First align weight, activation and KV precision, then enable optimizations separately and compare gap distributions on short and long prefixes.

**Reduction order changes when rounding happens.** Even with BF16 inputs, GEMM may accumulate dot products in differently sized tiles. FlashAttention computes softmax in blocks and rescales partial statistics when merging them. Floating-point addition is not strictly associative. Different tiling in decode and full-sequence replay can produce small discrepancies.

[Batch invariance](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) asks whether a request gives the same output alone, batched with other requests or after its neighbors finish early. A fixed seed controls the random stream, not matrix shapes or reduction trees. To test invariance, hold the request and weights fixed, vary neighbors and batch shape, and compare pre-sampling outputs.

### 2.3 MoE Top-K Router Jitter

The router ranks experts. When the Kth expert barely outranks the next one, a small perturbation can change membership. Later layers may receive a different expert function's output rather than a rounded version of the same vector. This Top-K selects a computation path. The next section's top-k selects vocabulary candidates.

Log the boundary margin, expert IDs and mixing weights by layer. Find the earliest set flip. At fixed layer input, try higher router precision and replaying the original expert choices separately. Check whether downstream log-prob outliers disappear. If loads are uneven but routes never flip for matched actions, investigate capacity and dispatch before blaming jitter.

### 2.4 Top-k and Top-p Change the Behavior Distribution

Temperature and penalties first transform vocabulary scores. Let p be the distribution after those transforms but before truncation, and S the retained set. Top-k selects by rank; top-p selects by cumulative probability mass. The sampler zeros excluded candidates and normalizes the remaining mass to one:

```math
b(a)=\frac{p(a)\,\mathbf{1}\{a\in S\}}{\sum_{u\in S}p(u)}.
```

Even a token that survives filtering changes probability. If an interface returns pre-filter log-probs, obtain the actual sampling scores separately or reconstruct them from the complete transform order and normalization data. A selected token's pre-filter score alone cannot reveal how much other mass survived. More fundamentally, excluded actions can never appear in these samples.

## 3. Two Ratios, Two Corrections

### 3.1 Policy Lag vs. Engine Mismatch

**Fix the conditioning history before factoring the ratio.** For a selected action let b be the behavior probability at the draw, o the training probability at that action's generating snapshot and n the current training probability. For positive b and o, multiply and divide by the same o:

```math
\rho=\frac{n}{b}=\underbrace{\frac{n}{o}}_{\text{policy lag}}\underbrace{\frac{o}{b}}_{\text{engine mismatch}},
\qquad
\log\rho=(\log n-\log o)+(\log o-\log b).
```

The first term compares versions on the training engine, including updates during queueing and repeated passes over the batch. The second compares computation and sampling paths at fixed weights. If the historical snapshot is unavailable and we compute o with the actor at dequeue time, the identity still holds, but the second term absorbs changes during queueing too. To isolate engine mismatch, compute and save o before retiring the snapshot or retain a replayable snapshot.

Keeping both log differences on the same record gives two complementary checks. Switch weights on a fixed training path to measure the first. Switch execution and sampling paths at fixed weights to measure the second. If replay batch shapes introduce noise, estimate it with repeated same-version replay before attributing changes to learning.

### 3.2 Why Not Clip the Combined Ratio?

Consider a positive-advantage action before any update. Here $n=o$ and PPO should allow its probability to increase. If engine mismatch alone gives $o/b\gt 1+\epsilon$, feeding $n/b$ directly into PPO selects the constant upper bound and yields zero gradient. The optimizer has not moved, yet the action is treated as if its probability had already increased too far.

Conversely, log differences of opposite signs can leave the total ratio near one even after substantial policy drift. A single upper cap on the product cannot both bound sample influence and constrain the direction of improvement according to advantage sign. Clipping a total ratio can define another estimator, but it does not implement the objective below.

### 3.3 From Conditional Expectation to TIS-Weighted PPO

**Why correct in two stages?** At a fixed history, if the behavior distribution covers the support of the old training policy, weighting draws from b by $o/b$ converts the conditional expectation of any action function g to that under o:

```math
\sum_{a:\,b(a)\gt 0} b(a)\frac{o(a)}{b(a)}g(a)=\sum_a o(a)g(a).
```

Here g is the PPO surrogate gain. Large importance weights can let a few actions dominate the gradient. Exercise 29 uses truncated importance sampling (TIS) with an upper cap c. Exercise 30 multiplies that weight **outside** the PPO gain. Let sg denote stop-gradient, m the action mask and A the frozen advantage:

```math
r=\frac{n}{o},\qquad
\bar{r}=\min(1+\epsilon,\max(1-\epsilon,r)),\qquad
w=\mathrm{sg}\left(\min\left(c,\frac{o}{b}\right)\right).
```

```math
\mathcal{L}=-\frac{\sum_{i,t}m_{it}w_{it}\min(r_{it}A_{it},\bar{r}_{it}A_{it})}{\sum_{i,t}m_{it}}.
```

The PPO minimum limits only the favorable direction. With positive advantage the gain stops increasing above the upper ratio bound; with negative advantage it stops increasing below the lower bound. The opposite direction retains a corrective gradient. TIS caps the engine weight from above only. The denominator counts valid actions. Dividing by the sum of weights would define a different, self-normalized estimator.

The derivation fixes the history first. If g also depends on rewards from subsequent sampling, the identity alone does not switch future actions to the target policy. It explains the local weight, not an unbiased gradient for entire trajectories.

### 3.4 Token TIS, Sequence-Level MIS and Router Replay

**Token TIS** retains valid actions but limits extreme weights, accepting truncation bias. It neither corrects the probability of reaching this prefix nor restores actions excluded by top-p but allowed by the target.

**[Sequence-level MIS](https://huggingface.co/docs/trl/grpo_trainer)** means masked importance sampling here. One variant sums `old - rollout` over valid actions of a completion conditioned on the same prompt, then exponentiates to obtain the joint ratio. Above a threshold the entire response gets zero weight; otherwise it gets that ratio. A single outlier can mask many ordinary actions. Log differences accumulate over long chains, so inspect retention by length. Exponentiating the mean log difference instead gives a geometric mean, not the original joint ratio.

**[Router Replay](https://arxiv.org/abs/2510.11370)** intervenes earlier. Record per-layer expert choices during generation and enforce them on corresponding replay positions to reduce discrete path changes. This requires extra routing data and alignment; matching experts does not ensure matching mixing weights. It cannot fix version lag, truncation or missing evaluations. Use same-version controls to locate the discrepancy before choosing between changing the execution path and changing the estimator.

## 4. From Gradient Checks to Production Diagnostics

### 4.1 Check Both Gradient Paths on CPU

This check deliberately includes an engine log-ratio that would overflow a direct FP32 exponential and a masked NaN. Can the model still learn when only the engine differs? Does the gradient stop when the policy really crosses the PPO upper bound?

```python
import math
import torch

def objective(new, old, rollout, mask, advantages, cap=2.0, eps=0.2):
    # Select valid actions first; zero times NaN is still NaN.
    if not mask.any():
        return new[mask].sum()
    frozen = old.detach()[mask]
    lag = new[mask] - frozen
    engine = frozen - rollout.detach()[mask]
    A = advantages.detach()[mask]

    # Only the frozen engine ratio has a TIS cap. Bound its log first.
    w = engine.clamp_max(math.log(cap)).exp()
    r = lag.exp()
    gain = torch.minimum(r * A, r.clamp(1 - eps, 1 + eps) * A)
    return -(w * gain).sum() / mask.sum()  # valid actions, not total weight

mask = torch.tensor([[True, True, False]])
new = torch.tensor([[-2., -1., torch.nan]], requires_grad=True)
old = torch.tensor([[-2., -2., torch.nan]], requires_grad=True)
rollout = torch.tensor([[-102., -2., torch.nan]], requires_grad=True)
A = torch.tensor([[1., 1., torch.nan]], requires_grad=True)
loss = objective(new, old, rollout, mask, A)
loss.backward()
torch.testing.assert_close(loss, torch.tensor(-1.6))
torch.testing.assert_close(new.grad, torch.tensor([[-1., 0., 0.]]))
assert old.grad is None and rollout.grad is None and A.grad is None
```

The first action has unit lag ratio. Its TIS weight saturates but it still contributes a gradient. The second action has positive advantage and hits the PPO upper bound. The last position never participates. Clamp `engine` before exponentiating. Applying that same cap to `lag` would change PPO's unclipped branch. For extreme `lag` values, first check alignment, versions and finiteness.

### 4.2 RL Infra Diagnostic Playbook

Stratify by version, length and task. For actions drawn from b at a fixed snapshot without outcome filtering, the sample mean of `rollout - old` estimates conditional KL from behavior to the old training policy. Individual observations can be negative. Track quantiles of both log-ratios, the TIS cap rate and the fraction where PPO actually clips the gain. A mean combined ratio can hide opposing shifts.

Another check on valid actions is the effective sample size of the weights, $N_{\mathrm{eff}}=(\sum_i w_i)^2/\sum_i w_i^2$. It equals the action count for equal weights and approaches one when a single weight dominates. Read it alongside the cap rate: lowering the cap can make weights look more uniform while increasing truncation bias. Tokens within a response are correlated, so this diagnoses weight concentration, not the number of independent trajectories.

| Symptom | Metric to check | Likely cause | Actionable test or fix |
|---|---|---|---|
| Sudden staleness spike | Queued tokens, p95 wait and version gap, publication interval | Excess production or delayed weight delivery | Split delays before and after enqueueing; throttle, rebalance pools and verify version acknowledgments |
| Engine KL spikes at $\tau=0$ | Matched-prefix log-prob gaps, TIS cap rate, sampler settings | Pre-filter scores, quantization or batch changes | Align sampling transforms, replay at fixed batch shape in BF16 and restore optimizations one at a time |
| MoE reward or entropy collapses | Per-layer expert loads, routing flip rates and margins | Hot experts or different expert choices during replay | Compare routes on fixed inputs; test higher router precision and route replay separately |
| GPUs idle at the tail | Active slots, p99 length, group completion and tool waits | Batch barrier or slots held by long tool calls | Refill continuously, pause long responses and audit cancellation against complete groups |
| OOM only when resharding | Phase peaks, largest gather bucket, lingering KV and optimizer bytes | Old and new copies coexist with scratch buffers | Offload idle state, shrink and reuse buckets, check async transfer completion |
| Sandbox timeouts rise as rewards fall | Queue vs. execution time, exit reasons and retry pass rate | Platform congestion counted as program failure | Retry the identical artifact on a clean snapshot and classify task and infrastructure failures separately |

### 4.3 Verifiable Sandboxes: From Submission to Score

Fix the program artifact, initial workspace, image, test version and resource budget at submission. Assign a traceable execution ID. A scheduler allocates an environment; an isolated worker returns bounded output, exit status and resource records. A trusted grader applies the scoring rule outside the candidate's control. Time queueing, startup, execution and grading separately to identify which interval exhausted a timeout.

Containers provide separate filesystem views and resource controls, but ordinary containers share the host kernel. For untrusted code, consider a [microVM](https://firecracker-microvm.github.io/) with a separate guest kernel according to the threat model. Both need CPU, memory, process, output and runtime limits. Deny unnecessary network access and mounts by default, withhold host credentials and keep grading logic beyond the program's control.

### 4.4 Tree-GRPO Branches and Tool Waits

[Tree-GRPO](https://arxiv.org/abs/2509.21240) explores alternative actions from a shared intermediate history. If the parent has edited files, copying only the conversation and starting in an empty directory gives children the wrong state. Once the parent action finishes and writes settle, freeze the workspace. Give each child a private writable layer over a read-only copy-on-write snapshot. Process state, randomness and external services may lie outside a filesystem snapshot. Capture, replay or explicitly disallow those dependencies.

Release the decode slot during tool execution. Keep KV on GPU for short waits. For longer waits, offload to CPU or retain tokens alone and prefill again on return. Compare round-trip transfer, recomputation and the opportunity cost of displacing other requests. Verify branch, version and prefix before appending the observation. An environment snapshot restores the world; KV restores model computation. Neither substitutes for the other.

### 4.5 Does a Timeout Mean Failure or an Unobserved Reward?

**Attribute timeouts.** A program exceeding its agreed dedicated execution budget can fail under the task rules. Queue expiry, node loss or a verifier crash yields no reliable score. Retry the same artifact a bounded number of times, then mark unresolved results missing and report coverage. For relative rewards specify whether to rescore or defer the group rather than silently inserting zero.

Retry the identical artifact under the same budget, not a fresh model answer. Otherwise, tasks with more infrastructure faults give the policy more chances. Even without zero filling, reporting only the mean observed reward can mislead if missingness concentrates on long programs. Report first-attempt grading coverage, retry recovery, final coverage and policy performance by task together.

## 5. Hands-On Exercises & Self-Check

- Primary [29_rollout_correction.py](../../../exercises/29_rollout_correction.py) · [Tests](../../../tests/test_29_rollout_correction.py) · [Reference](../../../reference/29_rollout_correction.py)
- Primary [30_off_policy.py](../../../exercises/30_off_policy.py) · [Tests](../../../tests/test_30_off_policy.py) · [Reference](../../../reference/30_off_policy.py)

### 5.1 Exercises 29, 30a and 30b: Split and Correct

`new`, `old` and `rollout` are selected action log-probs of shape `[B,T]`. The boolean action `mask` and `advantages` have the same shape. Both `cap` and `clip_eps` are positive scalars. Ignore masked values even when they are NaN.

- `token_tis_weights(old, rollout, mask, cap)`: clamp `old - rollout` from above at `log(cap)` before exponentiating. No floor or rejection. Return detached `[B,T]` weights with zeros at masked positions.
- `log_ratio_parts(new, old, rollout, mask)`: return `new - old.detach()` and detached `old - rollout`, in that order, zeroing both at invalid positions. Their sum on valid actions must recover `new - rollout`. Only the first term tracks `new`.
- `corrected_ppo_loss(new, old, rollout, mask, advantages, clip_eps, cap)`: apply PPO clipping only to the lag ratio and multiply the gain by frozen TIS weights. Return the negative mean over valid actions, not a weight-normalized mean. Detach advantages. Only `new` receives gradients. Return a differentiable scalar zero for an empty mask.

### 5.2 Exercise 30c: Carry the Record Through an Update

`off_policy_step(actor, engine, optimizer, prompt_ids, verify, generator, *, attention_mask, max_new_tokens, epochs=2, cap=2., clip_eps=.2)` uses the [shared helpers](../../../exercises/_rollout.py) imported by `from ._rollout import generate, score`. Do not write another cache loop. Here `old` means the actor before its first update. The helper does not fetch a historical async snapshot. If the separate engine and actor already differ, the second term includes that difference.

1. **Validate.** Supply left-padded `prompt_ids` and the required boolean `attention_mask`, both `[B,P]`. Each row needs a real token, with no gaps or right padding. Raise `ValueError` before sampling for nonpositive `max_new_tokens` (T), `epochs`, `cap` or `clip_eps`.
2. **Sample once.** `ids, mask, rollout = generate(engine, prompt_ids, attention_mask, max_new_tokens, 1., generator)` samples without gradients at temperature 1. The helper calls `prefill`, then `decode` with the newest token, full prefix mask and cache. When active rows shrink and decoding must continue, it first calls `select_cache` with local survivor indices. Sample only live rows in order and stop when all finish. The first EOS 0 counts; subsequent padding to T is zero with a false mask.
3. **Freeze the record.** Call `verify(ids, mask)` once. Check that its `[B]` scores are finite and broadcast them as advantages on valid actions, zero elsewhere. Call `score(actor, prompt_ids, attention_mask, ids, mask, 1.)` once under `torch.no_grad()` for `old`. It combines prompt and response masks and replays without a generation cache, aligning the first response token with the output at the last prompt position.
4. **Update and return.** Each epoch clear gradients, use differentiable `score` on the same batch for `new`, backpropagate `corrected_ppo_loss` and step once. Never resample, reverify or refresh `old`. Return a detached dictionary with `ids`, `mask`, `rollout`, `old` and `advantages` of shape `[B,T]` and `losses` of shape `[epochs]`.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 29
POSTTRAINLAB_TARGET=exercises bash run-test 30
```

### 5.3 Researcher Self-Check

<details>
<summary>1. With only rollout and new, can the total ratio recover historical engine mismatch?</summary>

No. Different lag and engine factors give the same product. Recover the generation version, original prefix and corresponding training snapshot per action, or retrieve previously stored `old` scores. Without them, a new same-version control diagnoses today's execution paths, not the missing historical comparison.

</details>

<details>
<summary>2. Early cancellation raises average reward while same-snapshot KL stays flat. How would you test for algorithmic progress?</summary>

KL checks distribution gaps at given histories, not whether retained histories are representative. Randomly hold out complete candidate groups. Compare rewards, lengths and advantage signs for prespecified and fastest groups from the same pool. Count work before cancellation and compare trained policies at equal GPU-hours under independent evaluation.

</details>

<details>
<summary>3. The queue is empty and the final version is current. Earlier tool actions are stale and verification lost a node. Can TIS salvage the trace?</summary>

Decide separately. Check maximum per-action lag and reject or regenerate according to the declared rule. The final version cannot overwrite early actions. Node loss is not policy failure. When a score is needed, retry the original artifact on a clean snapshot and track missingness. TIS bounds the engine weight of an observed action; it cannot refresh a prefix or produce a missing reward.

</details>

## 6. Summary & Further Reading

- Budget concurrency from resident KV positions. Budget training and transition peaks from sharded state, activations and in-flight buffers.
- Time decode tails, verification waits and weight transfers separately. Check sample selection caused by cancellation and rejection.
- Match async throughput in valid actions, bound version gaps and keep each action's behavior probability and provenance.
- Use same-snapshot replay to isolate engine mismatch. PPO clips the lag ratio and TIS caps the engine weight. One clip on their product cannot replace both.

A trajectory now contains a program, its test output and the next edit. The error message changes the next decision, but the model did not generate it. Part III opens in Chapter 18 with a POMDP and observation masks to express that distinction.

**Further reading**

- [Rollout-Training Mismatch / TIS](https://www.opt-ml.org/papers/2025/paper116.pdf), [PPO](https://arxiv.org/abs/1707.06347) and the [Algorithm Index](../../../ALGORITHMS.md): distinguish the original methods from the composite objective in Exercises 29 and 30.

---

[Previous: 17.2](ch17b_rl_parallel_async.md) · [Tutorial Index](../README.md) · [Next: 18](../part3-agentic-rl/ch18_agentic_pomdp.md)
