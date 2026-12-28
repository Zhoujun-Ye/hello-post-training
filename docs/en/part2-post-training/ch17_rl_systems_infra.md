[简体中文](../../zh/part2-post-training/ch17_rl_systems_infra.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 17 · Post-Training Systems: Rollout Engines, Async RL and Sandboxes

> [!NOTE]
> **Core Question**: Why does one token have three probabilities, and which one generated it?
>
> **Learning Goals**: Budget KV and training memory, trace queue delays and separate policy lag from engine mismatch.
>
> **Prerequisites & Exercises**: Chapters 7, 11, 12 and 16; Exercises 29 and 30.
>
> **Est. Time**: 50 minutes.

## 1. Why This Matters: A Concrete Scenario

The program from Chapter 16 finally finishes its tests. Policy version 40 generated it. By the time the learner picks it up, the model is at version 43. Suspecting a queue delay, you put both engines back on version 40 and replay exactly the same prefix.

The sampler records a token probability of 0.10. The trainer recomputes 0.15 with identical weights, before a single update. Where did the difference come from? Follow a trajectory through the system and track **which checkpoint, which engine and which sampling distribution** produced each number.

Keep this record. It gives us a controlled comparison: hold the engine fixed and change the weights, then hold the weights fixed and change the engine.

## 2. Visual Intuition & Worked Example

![Figure 10: workers queue actions, behavior log-probabilities and versions while the learner publishes new weights](../../../assets/figures/fig10_async_rollout_arch.svg)

Follow the top half in both directions. Data travel through the queue; weights travel back. The version gap marked $\Delta$ is called $\tau$ below. The lower panel illustrates a generic capped importance ratio. Exercises 29 and 30 split the ratio first, rather than capping the total ratio shown in the illustration.

| Record | Engine and version | Probability | Logged as |
|---|---|---:|---|
| At the actual draw | Inference, old | 0.10 | `rollout` |
| Replay at generating snapshot | Training, old | 0.15 | `old` |
| Replay when learning | Training, current | 0.18 | `new` |

The table shows probabilities; code stores their logarithms. Change only the version: $0.18/0.15=1.2$. Change only the engine: $0.15/0.10=1.5$. Their product $1.2\cdot1.5=1.8$ recovers the end-to-end ratio.

Now follow the action through the system and locate each measurement.

1. A rollout engine such as vLLM or SGLang interacts with a sandbox. Decode autoregressively at version $k-\tau$. Record actions, actual behavior log-probs and versions. Tool observations enter the next context but are not policy actions.
2. A verifier or RM scores the trajectory. Tests can bottleneck on CPU, disk or remote calls.
3. Full-sequence passes compute reference log-probs, training-side log-probs at the generating snapshot and optional critic values $V_\phi(h_t)$ for advantage estimation.
4. Compute policy and applicable value losses on actions, backpropagate, synchronize gradients across ranks, use AdamW to update to $k+1$ and return weights to inference.

For lengths 100, 100, 100 and 1700 the mean is 500, yet equal-speed synchronous decoding waits 1700 steps. Only one sequence remains for the last 1600. Reducing the mean need not fix that tail.

## 3. Core Math & Algorithm Breakdown

### Budget Memory Before Choosing Concurrency

Decode emits one token per sequence per step. Small batches resemble matrix-vector products, repeatedly reading weights and KV from HBM, often limited by bandwidth. More active sequences amortize weight reads. Prefill and training process whole sequences with large matrix multiplications, using more compute but needing capacity for activations and training state.

For L layers, H KV heads, head dimension d, length S, concurrency B and b bytes per element, count both keys and values:

```math
M_{\mathrm{KV}}=2LHdSBb.
```

Start with one position in one head: $2d$ elements. A layer needs $2Hd$. Multiply by layers, positions, concurrent sequences and bytes per element. For now assume equal lengths and no prefix sharing.

Use KV heads, not query heads, for GQA. With $L=32,H=8,d=128,S=8192,b=2$, one sequence costs 1 GiB and 32 cost 32 GiB before weights or prefix sharing. Doubling length roughly halves concurrency at fixed cache capacity.

For mixed-precision AdamW, BF16 weights and gradients cost 2 bytes each. FP32 master weights and two moments cost 4 each. With $\Phi$ parameters and N data-parallel ranks:

```math
M_{\mathrm{train}}=(2+2+4+4+4)\Phi+M_{\mathrm{act}}.
```

Without sharding that is 16 static bytes per parameter. For example, ZeRO-1 keeps 4 bytes of weights and gradients on every rank and splits the other 12 across N ranks.

| Sharding | Static bytes per rank |
|---|---|
| ZeRO-1 | $4\Phi+12\Phi/N$ |
| ZeRO-2 | $2\Phi+14\Phi/N$ |
| ZeRO-3 / FSDP | $16\Phi/N$ |

Shard optimizer state first, then gradients, then parameters too. Activations and temporary communication buffers are extra, so these are not peaks.

### Keeping Both Pipelines Busy

The textbook gives a typical rollout share of 60% to 85% of elapsed time. Measure each phase before choosing an intervention:

- **Continuous batching** admits new requests as slots free each decode step. **Chunked prefill** interleaves long prompts with decode to avoid stalling the batch.
- **PagedAttention** maps logical blocks to noncontiguous pages, reducing reservation waste and enabling copy-on-write branches. **RadixAttention** indexes KV by prefix, so a GRPO group can prefill its prompt once. Shared dialogue histories also benefit.

Back to the four traces. Keep four slots reserved until the end and only $2000/(4\cdot1700)\approx29.4\%$ of slot-steps produce tokens. With requests waiting, continuous batching can refill three slots from step 101. It improves occupancy without shortening the 1700-step answer.

Five parallel dimensions solve different training problems:

| Axis | Partition and cost |
|---|---|
| DP / FSDP | Different data; AllGather layer weights and ReduceScatter gradients |
| TP | Split linear layers by rows and columns; intra-layer AllReduce needs fast links |
| PP | Split layers into P stages; with M microbatches a simple balanced schedule wastes $(P-1)/(P-1+M)$ in bubbles |
| CP | Hold $S/N_{\mathrm{CP}}$ positions per rank and overlap ring KV transfers with attention |
| EP | Distribute MoE experts and dispatch tokens via All-to-All |

Packing avoids padding work but requires block-diagonal causal masks to isolate traces. Activation checkpointing trades recomputation during backward for memory.

### From Synchronous Execution to Async RL

**Colocation** time-shares GPUs. Offload optimizer state and gradients to CPU before rollout and release the KV pool before training. Training shards may not match inference TP layouts. Gather, repack and fuse QKV or MLP weights, freeing buffers promptly to avoid a second full model.

**Disaggregation** overlaps generation and learning via a queue. Broadcast weights every step or every K steps over NCCL/RDMA. Aim for $R_{\mathrm{gen}}\approx R_{\mathrm{train}}$ in comparable token units. Too little production starves learners; too much ages queued samples.

These pseudocode fragments run in three different processes. A growing queue can also trigger backpressure early, before workers spend time generating unusable samples.

```python
# Producer
queue.put(trace.with_action_metadata(versions, behavior_log_probs))

# Learner
trace = queue.get()
if max_lag(trace, current_version) <= lag_limit:
    replay_and_update(trace)
    if sync_due():
        publish_weights()
else:
    reject_stale(trace)
    signal_backpressure()

# Worker at a synchronization point
pause_generation()
load_published_weights()
resume_with_new_version()
```

### One Ratio, Two Discrepancies

For the same prefix and action, denote selected probabilities by $n=\pi^{\mathrm{train}}_ {\theta_k}$, $o=\pi^{\mathrm{train}}_ {\theta_{k-\tau}}$ and $b=\pi^{\mathrm{infer}}_ {\theta_{k-\tau}}$. Multiply and divide by positive o:

```math
\rho=\frac{n}{b}=\underbrace{\frac{n}{o}}_{\text{policy lag}}\underbrace{\frac{o}{b}}_{\text{engine mismatch}},
\qquad
\log\rho=(\log n-\log o)+(\log o-\log b).
```

If the current probability becomes 0.18 in our opening example, off-policy lag contributes 1.2 and engine mismatch 1.5, giving 1.8. Synchronization restores the first ratio to one, not necessarily the second.

### Applying the Two Clips Separately

Truncated Importance Sampling (TIS) applies an upper cap c to the engine correction. Set $r=n/o$, $\bar{r}=\min(1+\epsilon,\max(1-\epsilon,r))$ and use action mask m:

```math
w=\mathrm{sg}(\min(c,o/b)),\qquad
\mathcal{L}=-\frac{\sum_{i,t}m_{it}w_{it}\min(r_{it}A_{it},\bar{r}_{it}A_{it})}{\sum_{i,t}m_{it}}.
```

Read from the inside out. The PPO minimum acts on the lag ratio, with the advantage sign deciding the branch. Then multiply by the detached engine correction. Finally average over valid actions. The denominator matches Chapter 12, but the frozen ratio is different.

With $c=1.3,\epsilon=0.1,A=1$, gain is $1.3\times1.1=1.43$. Clipping the total ratio instead gives 1.1. Truncation trades bias for variance control; it cannot turn an entire stale trajectory into a fresh sample.

## 4. Engineering Insights & Common Pitfalls

Log delays alongside probability differences. If queues and version gaps grow while same-snapshot engine ratios stay steady, investigate throughput and publication frequency. If the factor of 1.5 survives an empty queue, faster synchronization will not fix it.

> [!WARNING]
> Even at $\tau=0$, training-inference mismatch can come from floating-point reduction order, FP8/INT8 weights or KV caches, batch-sensitive MoE routing, and top-k or top-p renormalization. Record actual sampling log-probs. Reweighting cannot recover actions excluded from sampling support.

> [!NOTE]
> Bound staleness by $\tau_{\max}$. If weights change mid-generation, a single final version hides lag on early actions. Preserve provenance by action or segment and monitor the two log-ratios separately.

> [!TIP]
> Run untrusted code inside isolated containers or microVMs with CPU, memory, filesystem, network and time limits. Branch environments via copy-on-write snapshots. Retain or offload KV while tools run and lend the decode slot to another trace. Queue CPU tests and GPU judges separately and scale by their respective latencies.

## 5. Hands-On Exercises & Self-Check

- Primary [29_rollout_correction.py](../../../exercises/29_rollout_correction.py) · [Tests](../../../tests/test_29_rollout_correction.py) · [Reference](../../../reference/29_rollout_correction.py)
- Primary [30_off_policy.py](../../../exercises/30_off_policy.py) · [Tests](../../../tests/test_30_off_policy.py) · [Reference](../../../reference/30_off_policy.py)

### Exercises 29, 30a and 30b: Split and Correct

The `[B,T]` inputs `new, old, rollout` are selected log-probs, not probabilities. The boolean `mask` has the same shape.

- `token_tis_weights`: exponentiate `old - rollout` and apply only a positive upper cap. No floor or rejection. Zero masked entries and detach.
- `log_ratio_parts`: return `new - old.detach()` and detached `old - rollout`, zero invalid entries in both and check their sum.
- `corrected_ppo_loss`: PPO-clip only the lag ratio, multiply by frozen TIS weights and divide by valid action count, not weight sum. Only `new` receives gradients. Return a differentiable zero for an empty mask.

Ignore masked NaNs. To avoid overflow on large gaps, cap the engine log difference at $\log c$ before exponentiation. On valid actions the two parts must sum to `new - rollout`. Advantages are also `[B,T]`; `cap` and `clip_eps` are positive scalars.

### Exercise 30c: Carry the Record Through an Update

In 30c `off_policy_step`, log `rollout` from the engine, rescore `old` once before training without gradients, then refresh only `new` per pass. Apply the capped engine correction from 29 separately from PPO clipping. The first PPO ratio may be one even when the correction is not.

1. Supply left-padded `prompt_ids`, the required boolean `attention_mask` (both `[B,P]`) and `max_new_tokens` (T). Reject empty or gapped prompts. Raise `ValueError` before sampling for nonpositive T, `epochs` (default 2), `cap` (default 2) or `clip_eps` (default 0.2).
2. The separate engine must use cached decoding. Under `no_grad`, call `prefill`, then `decode` with the newest token and full-prefix mask. When rows finish, use `select_cache` with local survivor indices before decoding. Sample only active rows in order at temperature 1 with the supplied generator. Stop when all finish. Include the first EOS 0, then zero-pad to T with a false mask. Call `verify(ids, mask)` once and broadcast finite `[B]` scores over valid actions. Replay the actor without a cache using the combined prompt and response mask. Freeze `rollout` and `old`. Never resample. Each pass clear gradients, rescore `new` and step once on `corrected_ppo_loss`.
3. Return a detached dictionary: `ids`, `mask`, `rollout`, `old` and `advantages` shaped `[B,T]`, plus `losses` shaped `[epochs]`.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 29
POSTTRAINLAB_TARGET=exercises bash run-test 30
```

### Self-Check

1. With synchronized weights and an empty queue, which log-ratio can persist and how would you isolate its cause?

<details>
<summary>Show answer</summary>

With $n=o$, the engine term $\log o-\log b$ can persist. Fix the prefix, action and snapshot. Match temperature and post-truncation normalization, then precision, cache and batch layout one at a time. Compare against actual sampled log-probabilities.

</details>

2. Why might adding rollout GPUs make training samples older?

<details>
<summary>Show answer</summary>

If generation already outpaces learning, extra workers grow the backlog. The learner keeps updating while trajectories wait, so their version gaps grow. Bound the queue, apply backpressure and enforce a lag limit.

</details>

## 6. Summary & Further Reading

- Budget KV capacity and decode tails separately from optimizer state, activations and communication.
- Queue actions together with actual behavior log-probabilities and versions.
- PPO clips policy lag; TIS caps the same-snapshot engine correction.

The program, test output and next edit now fit in one trace. But who “said” the error message? Part III begins with Chapter 18, where a POMDP and an observation mask separate the agent’s actions from the environment’s replies.

**Further reading**

[Algorithm Index](../../../ALGORITHMS.md)

---

[Previous: 16](ch16_rewards_verifiers.md) · [Tutorial Index](../README.md) · [Next: 18](../part3-agentic-rl/ch18_agentic_pomdp.md)
