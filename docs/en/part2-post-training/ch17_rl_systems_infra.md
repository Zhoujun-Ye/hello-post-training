[简体中文](../../zh/part2-post-training/ch17_rl_systems_infra.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 17.1 · RL Infra I: Memory Budgets, Rollout Engines, and Long-Tail Decoding

> [!NOTE]
> **Core Question**: How can the rollout engine produce more tokens per second while the learner waits longer?
>
> **Learning Goals**: Locate bottlenecks on an update timeline, estimate per-GPU peaks and test whether scheduling changes the training sample.
>
> **Prerequisites**: Chapters 7, 9 and 16. [Exercises 29 and 30](ch17c_rl_mismatch_sandboxes.md) follow in Chapter 17.3.

## 1. A Researcher's RL Infra Scope Map

Return to the coding problem in Chapter 16. Some short solutions in a group have already passed the tests. Another candidate is still reasoning about boundary conditions. If we train now, which rewards go into the GRPO group mean? If we wait, can the freed GPUs start another problem? **The same scheduling decision affects both hardware utilization and the data behind the gradient.**

You need not write CUDA kernels to follow a trajectory and explain what limits the next update, which requests the scheduler excludes and which probabilities enter the gradient. To evaluate a speedup, fix the hardware, task distribution and evaluation protocol. Compare wall time and GPU-hours to reach the same quality. Peak tokens per second describes only one stage.

| Question | What the algorithm researcher decides | What systems engineers implement |
|---|---|---|
| Memory and bottleneck budgeting | Which context, group and microbatch sizes fit together; which stage merits optimization | Memory allocation, kernel optimization and profiling |
| Rollout tails and batching | Which samples get canceled or truncated and how that changes group advantages | Dynamic scheduling, paged caches, preemption and resumption |
| Colocation and async weight sync | Tolerable lag, publication cadence and rules for rejection or backpressure | Resharding, transport, version switches and queues |
| Training-inference mismatch and off-policy correction | Behavior distribution, frozen snapshot, loss and bias checks | Sampling log-probs, precision alignment and routing traces for replay |
| Verifiable sandboxes | Criteria for success, task failure and invalid evaluation; missing-reward audits | Isolation, snapshots, quotas and fault tracing |

This chapter follows one group from prompt to gradient. [Chapter 17.2](ch17b_rl_parallel_async.md) distributes the work across machines and tracks which version generated each action. [Chapter 17.3](ch17c_rl_mismatch_sandboxes.md) asks whether we can trust the recorded probabilities and rewards.

## 2. Anatomy of an RL Step

### 2.1 Four Stages and Their Outputs

Start with a synchronous timeline. The boundaries describe dependencies. Different requests can overlap in a real system.

1. **Rollout.** Fix the sampling weights and decoding configuration. Prefill reads the prompt, saves keys and values at each layer and samples the first action from the output at the last valid position. Each decode call consumes the latest token, extends the cache and produces the next distribution. Return exact token IDs, the action mask, actual sampling log-probs, versions and group ID. Retokenizing decoded text can lose boundaries.
2. **Reward.** Send programs to a test environment or preference tasks to a reward model. Join scores and exit reasons to responses by request ID. Distinguish ordinary completion, length truncation and evaluation failure. Group members can finish out of order; the collector needs a rule for declaring the group complete.
3. **Replay and target construction.** The response is now known. Teacher forcing lets the learner score the selected actions in parallel. Obtain frozen snapshot scores, KL reference scores or critic values as required. PPO can now compute GAE; GRPO needs the agreed set of rewards for its group baseline. Freeze the targets so the basis for comparison stays fixed during optimization.
4. **Update and publication.** Run the current actor with gradients, aggregate losses with the action mask and intended denominator, backpropagate, synchronize gradients and step AdamW. After the prescribed updates, publish usable weights to the rollout workers. Optimizer completion and readiness to serve are distinct events.

Mark generation start, final decode, verifier return, group readiness, update completion and weight readiness on a trace. When tests overlap decoding, only the wait that blocks the next operation extends the step. Find the **last unmet dependency** before optimizing.

### 2.2 Why Does the Same Transformer Hit Different Bottlenecks?

**Capacity determines fit. Arithmetic intensity points to the next bottleneck.** For F floating-point operations and D bytes transferred from high-bandwidth memory (HBM), let C and W denote available compute and memory bandwidth. An ideal lower bound on elapsed time is:

```math
t\ge \max(F/C,D/W).
```

Consider a linear layer with Q BF16 parameters. Reading the weights once and applying them to B positions takes roughly $2BQ$ operations and $2Q$ bytes of weight traffic alone, or about B FLOPs per byte. Prefill processes many positions together and can become compute-bound. Small-batch decode contributes only one new position per sequence and is often HBM-bound. Larger batches amortize weight reads, but each long context still needs its own KV reads. When throughput flattens as concurrency rises and pages start swapping, inspect HBM traffic and preemptions.

This is the roofline intuition: compare arithmetic intensity $F/D$ against the machine balance $C/W$. Below that point, faster arithmetic still waits for data. Prefill and training can combine many known positions into large matrix operations and often approach the compute limit. Training also retains intermediates for backward. **Capacity** can prevent a microbatch large enough to reach that limit from fitting at all.

Test capacity, bandwidth and compute separately. Reducing concurrency may resolve an OOM without speeding up a single response. At fixed length, higher throughput with unchanged inter-token latency is consistent with sharing a weight read across more requests. Long contexts, communication and small matrices can all shift the bottleneck away from the ideal bound.

## 3. Two Memory Budgets

### 3.1 KV Cache: Count Live Positions

Decode computes a query for the latest position, matches it against earlier keys and reads earlier values with the normalized weights. Without a cache, every step would recompute the prefix. Caching avoids that work by retaining each layer's history until its last use.

**Inference pays for live positions.** Let L be layer count, H the number of KV heads, d the head dimension, S the current sequence length, B the number of concurrent sequences and b the bytes per element. Each head stores one key and one value per position. With equal lengths, no sharding and no sharing:

```math
M_{\mathrm{KV}}=2LHdSBb.
```

For unequal lengths replace $SB$ with the sum of resident lengths. With sharing, count physical pages rather than logical references, including unused tails and prefixes awaiting eviction. The formula counts payload. If the engine preallocates the pool, allocated bytes may stay flat; inspect free pages instead.

- **MHA, GQA and MQA.** In standard multi-head attention every query head has its own KV pair. GQA shares a pair within a group of query heads; MQA shares one pair across all of them. H therefore counts KV heads. When tensor parallelism exceeds the number of KV heads, some layouts replicate KV instead of dividing it evenly.
- **[MLA](https://arxiv.org/abs/2405.04434).** If the implementation caches a compressed latent and a decoupled positional component, add the bytes of those actual tensors. The latent serves both K and V, so doubling its size would count it twice.

### 3.2 Mixed-Precision AdamW: Count State by Lifetime

**Training pays for state and the live computation graph.** For $\Phi$ parameters, our AdamW setup keeps BF16 weights and gradients at 2 bytes each, plus FP32 master weights and two moments at 4 bytes each. Adding activations needed for backward gives this simplified unsharded budget:

```math
M_{\mathrm{train}}=16\Phi+M_{\mathrm{act}}.
```

[ZeRO](https://arxiv.org/abs/1910.02054) progressively removes redundancy across N data-parallel ranks. Count the master weights and both moments as 12 bytes of optimizer state to reproduce the figures in the next section.

| Scheme | Replicated per rank | Split across N ranks | Static bytes per rank |
|---|---|---|---|
| ZeRO-1 | Weights and gradients | Optimizer state | $4\Phi+12\Phi/N$ |
| ZeRO-2 | Weights | Gradients and optimizer state | $2\Phi+14\Phi/N$ |
| ZeRO-3 / FSDP full sharding | No persistent full copy | All three | $16\Phi/N$ |

The 16-byte convention depends on precision. Recalculate for FP32 gradient accumulation or a different optimizer. Smaller microbatches and activation checkpointing mainly reduce activation peaks; checkpointing recomputes forward operations during backward. Neither can rescue a configuration where static state alone exceeds capacity. Peak memory also includes layers being gathered, communication buckets and workspaces live at that instant.

Why keep master weights? Low-precision weights serve forward and backward passes. The optimizer can accumulate small updates in a higher-precision copy and cast back for computation. The two moments track moving statistics of gradients and squared gradients across steps. Gradients need only survive until the update; activations usually survive until their corresponding backward operation. Draw each allocation's lifetime and add only the bytes live at the same instant.

### 3.3 Capacity Planning: How Many Trajectories Fit on Eight H100s?

Consider eight 80 GB H100s and two illustrative dense GQA models with exactly 8 and 32 billion parameters. These are round numbers, not the specifications of particular checkpoints. GB is decimal; a GiB is $2^{30}$ bytes. Budget generation and training separately. They take turns on these GPUs, so we do not add their steady-state peaks.

Both models have 8 KV heads per layer, head dimension 128 and BF16 caches. One position in the 8B model costs $2\times32\times8\times128\times2=131072$ bytes, or 128 KiB. The 32B model has 64 layers and costs exactly twice as much. Length includes the prompt and generated tokens. Assume no shared prefixes and an even split of KV heads across tensor-parallel ranks.

| Model | Full KV per sequence at 8,192 / 16,384 positions | Inference layout | BF16 weights per GPU | Total slots at 8K / 16K with 40 GiB of KV per GPU |
|---|---|---|---:|---:|
| 8B, 32 layers | 1 / 2 GiB | 8 replicas, TP=1 | 16 GB | 320 / 160 |
| 32B, 64 layers | 2 / 4 GiB | 2 replicas, TP=4 each | 16 GB | 160 / 80 |

Take the 32B model at 16K. One request spans four GPUs, using 1 GiB on each. Together those GPUs serve 40 requests, not 160. Two replicas serve 80. On an 80 GB budget, subtracting 16 GB of weights and 40 GiB of cache leaves about 21.1 GB for runtime allocations, scratch space and headroom. Slot counts are capacity limits, not throughput guarantees.

For full-parameter training, allow 16 bytes per parameter and eight data-parallel ranks. The table counts persistent actor state per GPU, excluding activations, communication, a reference model and any critic.

| Model | Unsharded | ZeRO-1 | ZeRO-2 | ZeRO-3 / fully sharded FSDP |
|---|---:|---:|---:|---:|
| 8B | 128 GB | 44 GB | 30 GB | 16 GB |
| 32B | 512 GB | 176 GB | 120 GB | 64 GB |

Even full sharding leaves only about 16 GB of headroom for the 32B actor. Building a 16 GB inference shard while all training state is still resident would exhaust that allowance before allocating a communication buffer. [Chapter 17.2](ch17b_rl_parallel_async.md) explains why two phases can each fit yet run out of memory at the transition.

## 4. How a Rollout Engine Schedules an Iteration

### 4.1 Continuous Batching and Chunked Prefill

Place the scheduler between two forward passes. After reclaiming private pages from completed requests, it asks two questions: how many tokens can we process this iteration, and will the resulting KV fit? The first limits work now; the second limits state carried into future iterations. A request decoding one token can already occupy many pages.

**Continuous batching** admits individual requests instead of fixed batches. As soon as a request reaches EOS, a queued request can take its place in the next iteration if pages are available. Batch rows move, so sampler state, page tables and output ownership must follow request IDs. Refilling slots recovers idle time without making the next step of any one reasoning chain predictable sooner.

A new request still needs prefill. Admitting an entire long prompt can stall every active decoder. **[Chunked prefill](https://arxiv.org/abs/2403.02310)** spreads that prompt across iterations, reusing the preceding chunks' KV. Only the last chunk produces the first action. Reserving budget for live decodes shortens gaps between outputs, but very small chunks add scheduling overhead and delay the first token of new requests. Track time to first token, inter-token latency and group completion time together.

### 4.2 vLLM PagedAttention: Where Does a Branch Write?

Reserving a contiguous maximum-length region per request strands memory on short responses. Growing a contiguous region on demand may require relocation if the neighboring space is occupied. [PagedAttention](https://arxiv.org/abs/2309.06180) separates logical order from physical addresses:

1. Split a position into a logical block number and an offset. A per-request **block table** maps the block number to a physical page. Attention reads through this mapping without assembling a contiguous copy.
2. Allocate a page only when the sequence needs a new block. When GRPO candidates fork from one prompt, several tables can reference the same prompt pages, incrementing their reference counts.
3. If a partly filled last page is still shared, copy its live contents for the writer and change that branch's mapping before appending. This is copy-on-write (COW). Full read-only pages need no copy. Reclaim a page only after the last reference is released.

Paging reduces fragmentation and copying at branches. It does not reduce the history each suffix must read. Larger pages shorten tables but raise tail waste and copy costs; smaller pages require more mapping work.

### 4.3 SGLang RadixAttention: Which History Can We Reuse?

At an explicit fork the scheduler already knows the common ancestor. Suppose a request returns from a tool with its full history much later. How does the engine discover what remains cached? [RadixAttention](https://arxiv.org/abs/2312.07104) indexes token strings in a compressed prefix tree. Follow matching edges to the longest cached prefix, reference those pages and prefill only the missing suffix. A divergence can split an edge. Under pressure, evict cached leaves no active request needs.

The page table tells the kernel where to read. The prefix tree tells the scheduler what need not be recomputed. GRPO candidates can share prompt work; a multi-turn request can reuse history through the previous tool call. The new observation and subsequent response still require computation. Once histories fork, identical text later in the sequence no longer has identical conditioning.

Check weights, adapters, position settings and actual templated token IDs. Isolate or invalidate old caches after a weight update. Measure prefill **tokens saved** alongside preemptions caused by retaining pages. A request hit rate can overstate the value of many short matches.

## 5. Long-Tail CoT: Who Enters the Next Update?

### 5.1 From Empty Decode Slots to a Group Barrier

With continuous admission, a busy GPU can still leave the earliest problem untrainable. For full-group GRPO, the last valid score determines group readiness. If a synchronous update also requires every group in a fixed batch, the last group determines when learning starts. Mean response length hides both waits.

Bucket response length, final-action-to-score time and the gap between first and last completion in a group by task. A faster attention kernel will do little for a tail caused by tool waits. When only a few long chains are still decoding, consider scheduling across rounds.

### 5.2 Partial Rollouts vs. Over-Sampling and Early Cancel

**Pause and resume ([Partial Rollouts](https://arxiv.org/abs/2509.18521)).** Suspend long chains at a safe boundary to make room for the next batch. Save request and group IDs, exact prefix, probabilities and versions of past actions, sampler state and remaining budget. Keep, offload or rebuild KV. On resumption, neither redraw existing actions nor reset the length allowance. A pause is not EOS. With terminal rewards only, hold incomplete groups while other complete groups train. Earlier actions age in the meantime, so apply the version checks in the next chapter.

**Over-sampling and early cancellation.** Start more candidates than the target group size and cancel outstanding requests once enough finish. This avoids carrying unfinished chains, but inclusion now depends on completion time. If correct proofs tend to be longer, the retained group mean can fall. Even a completed response can acquire a different relative advantage. Count compute already spent on canceled work.

To measure selection bias, randomly hold out problems, finish every candidate and record completion order. Within each pool compare a prespecified group to the equally sized fastest group. Check length, pass rate, within-group variance and advantage sign changes. Measure actual scheduling savings separately. A probability correction cannot recover rewards for canceled, unscored responses.

### 5.3 Sequence Packing: Change Storage Without Changing Conditioning

Mixing long and short samples can waste training compute on padding. Packing concatenates traces, but physical neighbors must not acquire a causal link. Let $s_i$ identify the sample at position i. Attention is allowed when:

```math
\mathrm{visible}(i,j)=[s_i=s_j]\,[j\le i].
```

The matrix has lower triangular blocks along its diagonal. A single global causal triangle leaks earlier problems into later ones, even if the earlier loss is zero. Variable-length kernels can take cumulative boundaries instead of a dense mask. Match position IDs to independent replay and mask next-token labels that cross sample boundaries.

Attention controls visibility; the action mask controls loss. Tool output is visible to later actions but is not a model action. At a fixed snapshot, unpack selected log-probs by request and compare them to independent replay, then compare loss numerators and denominators. A token mean needs the global valid-action count across ranks; a response mean needs each response's own denominator. Packing should not silently reweight samples.

### 5.4 Activation Checkpointing: Which Intermediates Can We Drop?

Packing removes wasted positions, but a long real trace may still exhaust activation memory. Activation checkpointing saves inputs to selected regions and reruns their local forward operations during backward to reconstruct the intermediates needed for differentiation. It neither resamples tokens nor saves the model to disk. With stochastic operations, reproduce the same random state or the recomputation may follow another path.

Locate the peak first. If it grows with live microbatch length, compare peak memory, recomputation time and trainable actions per second with and without checkpointing. If it occurs only between training and generation, activations may already be gone. The next question is **which training shards are still resident, and what is inference about to allocate?**

---

[Previous: 16](ch16_rewards_verifiers.md) · [Tutorial Index](../README.md) · [Next: 17.2](ch17b_rl_parallel_async.md)
