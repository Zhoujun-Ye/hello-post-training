[简体中文](../../zh/part2-post-training/ch17_rl_systems_infra.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 17 · Post-Training Systems: Rollout Engines, Async RL and Sandboxes

> [!NOTE]
> **Core Question**: Why does one token have three probabilities, and which one generated it?
>
> **Learning Goals**: Budget KV and training memory, trace queue delays and separate policy lag from engine mismatch.
>
> **Prerequisites & Exercises**: Chapters 7, 11, 12 and 16; Exercises 29 and 30.
>
> **Est. Time**: 90 minutes.

## 1. Motivation & Core Intuition

The inference engine samples a token at version 40 and records a probability of **0.10**. Given exactly the same prefix and action, the version 40 trainer computes **0.15**. By the time the program from Chapter 16 finishes its tests, the trainer has reached version 43 and computes **0.18**. If you could reduce queueing time to zero, which two numbers would agree?

Suppose the learner was also at version 40 at the draw and all three updates occurred during the wait. Removing the wait could bring 0.18 back to 0.15. It would not explain 0.10. To measure the first difference, keep the training engine fixed and change the weights. To measure the second, fix the snapshot and compare the actual draw with training-side replay. Saving only the final answer and reward makes both comparisons difficult.

### What RL Infra Matters for Post-Training Researchers?

You need not write CUDA kernels to follow a trajectory and explain what limits the next update, which requests the scheduler excludes and which probabilities enter the gradient. To evaluate a speedup, fix the hardware, task distribution and evaluation protocol. Compare wall time and GPU-hours to reach the same quality. Peak tokens per second describes only one stage.

| Question | What the algorithm researcher decides | What systems engineers implement |
|---|---|---|
| Memory and bottleneck budgeting | Which context, group and microbatch sizes fit together; which stage merits optimization | Memory allocation, kernel optimization and profiling |
| Rollout tails and batching | Which samples get canceled or truncated and how that changes group advantages | Dynamic scheduling, paged caches, preemption and resumption |
| Colocation and async weight sync | Tolerable lag, publication cadence and rules for rejection or backpressure | Resharding, transport, version switches and queues |
| Training-inference mismatch and off-policy correction | Behavior distribution, frozen snapshot, loss and bias checks | Sampling log-probs, precision alignment and routing traces for replay |
| Verifiable sandboxes | Criteria for success, task failure and invalid evaluation; missing-reward audits | Isolation, snapshots, quotas and fault tracing |

## 2. Visual Intuition & Worked Example

### 2.1 Three Probabilities on One Trajectory

![Figure 10: workers queue actions, behavior log-probabilities and versions while the learner publishes new weights](../../../assets/figures/fig10_async_rollout_arch.svg)

Follow the data path in the upper panel. Inference workers send actions, actual behavior log-probs and versions through a queue. Weights travel back from the learner. We call the version gap marked $\Delta$ in the figure $\tau$ below. The lower panel illustrates a generic capped ratio. Exercises 29 and 30 split the ratio before applying either constraint.

| Measurement | Engine and weight version | Selected action probability | Log stored as |
|---|---|---:|---|
| Actual draw | Inference v40 | 0.10 | `rollout` |
| Replay at generating snapshot | Training v40 | 0.15 | `old` |
| Replay before update | Training v43 | 0.18 | `new` |

Changing only the version gives $0.18/0.15=1.2$. Changing only the engine gives $0.15/0.10=1.5$. Their product is $1.2\times1.5=1.8$. This is why we keep the intermediate 0.15. The number 1.8 alone cannot tell us whether to shorten the queue or revisit inference precision.

An update also passes through a verifier or reward model. A test report changes the context for the next action but is not itself an action. The learner replays the original tokens, computes reference scores, critic values and advantages as needed, masks the loss to actions, synchronizes gradients and takes an AdamW step. The reference model for a KL penalty may remain fixed throughout training. It cannot stand in for the v40 snapshot in this table.

### 2.2 How Many Trajectories Fit on Eight H100s?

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

Even full sharding leaves only about 16 GB of headroom for the 32B actor. Building a 16 GB inference shard while all training state is still resident would exhaust that allowance before allocating a communication buffer. Section 3.3 explains why two phases can each fit yet run out of memory at the transition.

### 2.3 From Slot Utilization to Step Time

Give the 8B model 16 prompts with 8 completions each. Each prompt and each answer contains 4,096 tokens. All 128 sequences fit in the 8K budget, with 524,288 actions to generate. Assume no overlap: 8 seconds of prefill, 6 of verification, 10 of replay, 28 of training and 4 to switch weights. The last four stages total 48 seconds. Vary only the aggregate effective decode rate, including any idle time at the tail.

| Effective decode rate | Decode | Rollout (prefill plus decode) | Full step | Rollout share |
|---|---:|---:|---:|---:|
| 8,192 tokens/s | 64 s | 72 s | 120 s | 60.0% |
| 2,048 tokens/s | 256 s | 264 s | 312 s | 84.6% |

These are illustrative timings, not H100 benchmarks or a universal range. The trainer knows every answer token and can process many positions in parallel. During sampling, the next prefix depends on the previous draw. Long reasoning chains coupled with low concurrency can therefore put roughly 60% to 85% of the step in rollout.

Now isolate four equal-speed slots with answer lengths 100, 100, 100 and 1700. A synchronous batch takes 1700 steps to retire. Three slots sit empty for the last 1600 steps. Only $2000/(4\times1700)\approx29.4\%$ of slot-steps emit tokens. This measures slot utilization, not GPU compute utilization, and does not by itself predict either decode rate above.

If rollout accounts for a fraction $f$ of time and that stage alone gets faster by a factor of $s$, the step speedup is $1/(1-f+f/s)$. Even eliminating rollout entirely in the first row would yield only 2.5x. In the second row a 4x rollout speedup reduces the step from 312 to 114 seconds. A claim of 3x to 10x end-to-end improvement needs to identify other waits removed, any extra GPUs and whether the training samples remain comparable.

Work backward from the target. A 3x improvement in the second row allows 104 seconds per step. Keeping 48 seconds of other work and 8 seconds of prefill leaves 48 seconds for decode, requiring about 10,923 sustained tokens/s across the machine. A 10x target allows just 31.2 seconds, less than the 48 seconds outside rollout. It would require optimizing or overlapping other stages too.

## 3. Mathematical Formulation & Algorithm

### 3.1 Memory Budgets and Compute vs. Bandwidth Limits

**Inference pays for live positions.** Let L be layer count, H the number of KV heads, d the head dimension, S the current sequence length, B the number of concurrent sequences and b the bytes per element. Each head stores one key and one value per position. With equal lengths, no sharding and no sharing:

```math
M_{\mathrm{KV}}=2LHdSBb.
```

For unequal lengths replace SB with the sum of live lengths. For shared prefixes count physical pages once, including unused space in the last page. GQA lets multiple query heads share KV heads. With 32 query heads and 8 KV heads, the cache is one quarter the size of standard multi-head attention at equal head dimension. [MLA](https://arxiv.org/abs/2405.04434) can instead cache a compressed latent vector and a decoupled positional component. Count the dimensions actually stored rather than treating the latent vector as a full pair of K and V tensors.

**Training pays for state and the live computation graph.** For $\Phi$ parameters, our AdamW setup keeps BF16 weights and gradients at 2 bytes each, plus FP32 master weights and two moments at 4 bytes each. Adding activations needed for backward gives this simplified unsharded budget:

```math
M_{\mathrm{train}}=(2+2+4+4+4)\Phi+M_{\mathrm{act}}.
```

[ZeRO](https://arxiv.org/abs/1910.02054) progressively removes redundancy across N data-parallel ranks. Count the master weights and both moments as 12 bytes of optimizer state to reproduce the figures in Section 2.

| Scheme | Replicated per rank | Split across N ranks | Static bytes per rank |
|---|---|---|---|
| ZeRO-1 | Weights and gradients | Optimizer state | $4\Phi+12\Phi/N$ |
| ZeRO-2 | Weights | Gradients and optimizer state | $2\Phi+14\Phi/N$ |
| ZeRO-3 / FSDP full sharding | No persistent full copy | All three | $16\Phi/N$ |

The 16-byte convention depends on precision. Recalculate for FP32 gradient accumulation or a different optimizer. Smaller microbatches and activation checkpointing mainly reduce activation peaks; checkpointing recomputes forward operations during backward. Neither can rescue the 32B ZeRO-2 case where static state alone exceeds capacity. Peak memory also includes layers being gathered, communication buckets and workspaces live at that instant.

**Capacity determines fit. Arithmetic intensity points to the next bottleneck.** For F floating-point operations and D bytes transferred from high-bandwidth memory (HBM), let C and W denote available compute and memory bandwidth. An ideal lower bound on elapsed time is:

```math
t\ge \max(F/C,D/W).
```

Consider a linear layer with Q BF16 parameters. Reading the weights once and applying them to B positions takes roughly $2BQ$ operations and $2Q$ bytes of weight traffic alone, or about B FLOPs per byte. Prefill processes many positions together and can become compute-bound. Small-batch decode contributes only one new position per sequence and is often HBM-bound. Larger batches amortize weight reads, but each long context still needs its own KV reads. When throughput flattens as concurrency rises and pages start swapping, inspect HBM traffic and preemptions.

### 3.2 Long-Tail Generation, Batching and Prefix Reuse

**Separate empty slots from slow requests.** Continuous batching chooses active requests at each decode step. With a backlog it can refill three slots at step 101. A newly admitted long prompt could then block existing decodes during prefill. [Chunked prefill](https://arxiv.org/abs/2403.02310) splits that prompt into pieces, reserving a budget for decoding each iteration. Tune chunk size against both time to first token and inter-token latency. Even if both improve, the last group may still be waiting for its longest answer.

**Identify identical prefixes.** PagedAttention maps contiguous logical KV blocks to scattered physical pages, allocates on demand and supports copy-on-write branching. RadixAttention uses a radix tree to locate the longest reusable prefix. One answers where to store blocks, the other which blocks to reuse. Ideally the eight completions per group in Section 2 need only one 4,096-token prefill. On the 8B model, prompt KV per group falls from 4 GiB to 0.5 GiB. The diverging suffixes still incur separate costs.

A multi-turn agent can reuse the history preceding a tool call. A hit requires matching tokens and computation conditions, including weight version, adapter and position encoding. Two apparently identical conversations can diverge early because of chat templates or special tokens.

**Handle 16K to 32K stragglers explicitly.** [Partial rollouts](https://arxiv.org/abs/2509.18521) pause a long answer at a scheduling boundary, retain the prefix, sampler state, action probabilities and versions, then resume later. A pause is not EOS. With terminal rewards only, wait for completion before scoring and preserve group identity. Section 3.4 covers stale KV when weights change across a pause.

An alternative is over-sampling with early cancellation: start ten answers and keep the first eight to finish. If correct proofs tend to be longer, this changes the group's mean reward and hence its GRPO advantages. Keep a small random control cohort of complete groups. Compare lengths, pass rates, within-group reward variance and tokens spent on canceled work by task difficulty. Engine correction cannot recover the two outcomes never scored.

**Pack training sequences to reduce padding.** Sequence packing concatenates traces. A block-diagonal causal attention mask, or equivalent variable-length boundaries, lets a position attend only to positions in its own sequence up through itself. Match position IDs to isolated replay and mask next-token labels crossing sample boundaries. Attention determines what is visible; the action mask determines what contributes to policy loss. Tool outputs are visible but do not count as actions. Compare selected log-probs per trace and the loss denominator with and without packing at the same snapshot.

Check normalization across ranks as well. If two GPUs have 100 and 900 valid actions, averaging two local means gives each action on the first GPU nine times the weight of one on the second. To preserve the per-action objective in Section 3.5, use the global valid action count. If DDP averages gradients across ranks, multiply each local loss sum by the data-parallel world size before dividing by that global count.

### 3.3 Distributed Parallelism and Weight Resharding

| Axis | Partition | Main cost and decision |
|---|---|---|
| DP / FSDP | Ranks process different data; full sharding also splits model state | Ordinary DP reduces gradients. Full sharding uses AllGather for layer groups and ReduceScatter for gradients, trading communication for memory |
| TP (tensor) | Split linear layers by rows or columns; ranks cooperate on a forward pass | Frequent intra-layer AllReduce or sharded collectives favor fast links |
| PP (pipeline) | Split depth into P stages and feed M microbatches | A simple balanced pipeline spends $(P-1)/(P-1+M)$ of time in bubbles; too few microbatches expose fill and drain time |
| CP (context) | Partition the positions of a long reasoning trace | [Ring](https://arxiv.org/abs/2310.01889) rotates KV blocks while computing; [Ulysses](https://arxiv.org/abs/2309.14509) uses All-to-All to switch between sequence and head partitions, subject to head divisibility |
| EP (expert) | Place MoE experts on different ranks | All-to-All dispatches tokens and returns results; a hot expert can stall the group |

For example, five microbatches take eight time slots to cross four balanced pipeline stages in a forward pass. Each stage works for only five slots, a 37.5% bubble. More microbatches amortize fill and drain time but shrink each microbatch at a fixed global batch size. The formula excludes stage imbalance and communication stalls.

**The two engines optimize different resources.** A long-context MoE training job might use FSDP for optimizer state, CP for long-sequence activations and EP for experts. Generation has no backward pass but revisits every layer for every decoded token. A common choice is the smallest TP group that fits the weights and desired KV pool, followed by DP replicas serving independent requests. Large MoE inference jobs may retain EP. These axes address specific constraints; their degrees cannot always be multiplied independently.

In the 32B example each fully sharded training rank holds just 8 GB of BF16 weights. A TP=4 inference rank needs 16 GB, and it needs particular pieces of every layer, not an arbitrary contiguous eighth of the training storage. There are three steps to check:

1. **Gather by layer or bucket.** Use parameter names, global shapes and offsets to assemble the required slices. Send slices directly between source and destination ranks where possible rather than materializing a 64 GB model on every GPU.
2. **Convert layouts.** Reorder Q, K and V by the target query and KV head assignments. Fuse the MLP gate and up projections in the order expected by inference. GQA projections typically have unequal widths; splitting the fused tensor into equal thirds can silently change the model.
3. **Bound the peak and verify.** Reuse bucket buffers and release source data only after transfer completes. Count resident state, destination shards and in-flight buffers together. Compare logits on fixed prefixes before and after conversion, and admit requests only when the whole group acknowledges the version.

### 3.4 Colocated HybridEngine vs. Disaggregated Async RL

```mermaid
flowchart TB
  subgraph shared["Colocated HybridEngine"]
    direction LR
    off["Offload optimizer"] --> pack["Reshard weights"] --> gen["Rollout"]
    gen --> free["Release KV"] --> fit["Restore and train"]
  end
  subgraph separate["Disaggregated Async RL"]
    direction LR
    pool["Rollout pool"] --> queue["Bounded queue"] --> learn["Learner pool"]
    learn --> sync["Weight broadcast (NCCL / RDMA)"] --> pool
  end
```

**Colocation** time-shares one GPU pool. After an update, release unneeded gradients, offload optimizer state to CPU if necessary and reshard before allocating the KV pool. Release KV before restoring training state. This makes a single sampling version per round easy to enforce and gives both phases access to the whole machine in turn. Offload, resharding and the final straggler all sit on the critical path. Time them separately before deciding to split the pool.

**Disaggregation** assigns separate GPU pools to generation and learning. **Asynchrony** lets the learner update without waiting for all requests from one version. They are distinct choices: separate pools can still use a barrier. An async job might publish weights every step or every K steps via NCCL collectives over an RDMA-capable network. Frequent broadcasts compete for bandwidth; infrequent ones leave even newly admitted requests on older weights.

Express both $R_{\mathrm{gen}}$ and $R_{\mathrm{train}}$ in **unique valid actions delivered or consumed per second**. Two epochs over one batch still consume only one batch of fresh data. Aim for $R_{\mathrm{gen}}\approx R_{\mathrm{train}}$ in steady state. If producers deliver 12,000 actions/s and learners consume 8,000, the queue gains 120,000 actions in 30 seconds, or 15 seconds of learner work. Adding rollout GPUs then accelerates the backlog. When the queue is often empty, distinguish slow decoding from a blocked verifier.

Bound the queue in tokens and throttle admissions near its high-water mark. Capacity alone cannot bound staleness: a trajectory might spend dozens of learner updates in a sandbox before enqueueing. At learner version k, check the version $v_t$ of each action t before consumption:

```math
\tau_t=k-v_t,\qquad \max_t\tau_t\le\tau_{\max}.
```

Reject or regenerate over-age traces under a declared rule and log rejection rates by length and task. Dropping mainly long problems changes the training distribution. Version count is not probability distance either. Three updates can imply very different policy changes at different learning rates.

**What happens to in-flight requests?** Pin each request to its version until completion, or pause at a safe boundary and resume once every shard has installed the new version. For a clean switch, recompute affected prefix KV with the new weights. Reusing old KV yields a mixed state, not a forward pass under the new snapshot. Store version, actual log-prob and sampling settings per action or contiguous segment. A final version tag cannot describe the entire trajectory.

### 3.5 Training-Inference Mismatch and Two-Ratio Decomposition (Policy Lag vs. Engine Mismatch)

**Start with a zero-lag control.** Freeze one snapshot, prefix and action. Disable dropout and verify positions, masks and next-token alignment. Even at $\tau=0$ the following differences can remain:

- **Precision.** Inference may use FP8 or INT8 weights or quantized KV while the trainer uses BF16. Compare native and quantized paths on both short and long prefixes.
- **Batch invariance.** GEMM and FlashAttention may change floating-point reduction order with batch shape, tiling and parallelism. Fixing the random seed does not ensure [batch invariance](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/). Compare pre-sampling logits for a request alone and with different neighbors.
- **MoE Top-K router jitter.** When experts ranked K and K+1 have nearly equal scores, a small perturbation can change the selected set. Later layers now see a different expert's output. Check whether narrow routing margins, expert-set flips and selected log-prob outliers coincide by layer.
- **Sampling distribution.** Temperature, penalties, constrained decoding and top-k/top-p filtering can all change probabilities. If truncation retains 0.8 of the probability mass, a surviving action with probability 0.10 is renormalized to 0.125. Record the 0.125 used at the draw, not the pre-filter 0.10.

**Fix the conditioning history before factoring the ratio.** For a selected action let b be the behavior probability at the draw, o the training probability at that action's generating snapshot and n the current training probability. For positive b and o, multiply and divide by the same o:

```math
\rho=\frac{n}{b}=\underbrace{\frac{n}{o}}_{\text{policy lag}}\underbrace{\frac{o}{b}}_{\text{engine mismatch}},
\qquad
\log\rho=(\log n-\log o)+(\log o-\log b).
```

The first term compares versions on the training engine, including updates during queueing and repeated passes over the batch. The second compares computation and sampling paths at fixed weights. If the historical snapshot is unavailable and we compute o with the actor at dequeue time, the identity still holds, but the second term absorbs changes during queueing too. To isolate engine mismatch, compute and save o before retiring the snapshot or retain a replayable snapshot.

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

With $c=1.3,\epsilon=0.1,A=1$, the opening action contributes $1.3\times1.1=1.43$ in gain. Passing $n/b$ directly to PPO gives only 1.1. More importantly, before any update we can have $n=o$ but $o/b=1.5$. Clipping the combined ratio would give this positive-advantage action zero gradient, as if the learner had already moved too far. In other cases the two factors can cancel. A single clip on the product cannot implement this two-stage objective.

**Limits of correction.** Truncation introduces bias, and token weights do not correct the probability of reaching the prefix. If top-p excludes actions still possible under the target, the support condition fails. For comparison, [sequence-level MIS](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html) can sum engine log-ratios over a response, weight by the corresponding product and mask out sequences above a threshold. It can remove an entire anomalous trace but is more sensitive to length and outliers. [Router replay](https://arxiv.org/abs/2510.11370) instead records and reuses expert choices to constrain the computation path at extra storage and transfer cost. It cannot eliminate policy lag or sampling truncation.

## 4. From Math to Code & Engineering Details

### 4.1 A Two-Action Gradient Check

The first action uses the opening probabilities and hits the PPO upper bound with positive advantage. The second has negative advantage, a lag ratio of one and an engine log-ratio of 100, large enough to overflow a direct FP32 exponential. A third position uses NaN for padding. Select valid positions and cap the engine term in log space.

```python
import math, torch
cap, eps = 1.3, 0.1
new = torch.tensor([[math.log(.18), -2., torch.nan]], requires_grad=True)
old = torch.tensor([[math.log(.15), -2., torch.nan]], requires_grad=True)
rollout = torch.tensor([[math.log(.10), -102., torch.nan]], requires_grad=True)
mask = torch.tensor([[True, True, False]])
A = torch.tensor([[1., -1., torch.nan]]).detach()[mask]
lag = new - old.detach()
engine = (old - rollout).detach()
w = engine[mask].clamp_max(math.log(cap)).exp()  # cap before exp(100)
r = lag[mask].exp()
clipped = r.clamp(1 - eps, 1 + eps)
gain = torch.minimum(r * A, clipped * A)  # sign selects the active bound
loss = -(w * gain).sum() / mask.sum()
loss.backward()
torch.testing.assert_close(loss, torch.tensor(-.065))
torch.testing.assert_close(new.grad, torch.tensor([[0., .65, 0.]]))
assert old.grad is None and rollout.grad is None
```

The weighted gains are 1.43 and -1.30, giving a loss of -0.065. Zero gradient on the first action is intentional. The second gradient of 0.65 shows that `new` still receives a learning signal. This example assumes a nonempty mask. For an empty mask, `new[mask].sum()` keeps the graph connected without reading invalid values. The engine cap does not protect `exp(lag)`. Investigate snapshot and action alignment when lag is extreme.

### 4.2 RL Infra Diagnostic Playbook

Stratify by version, length and task. For actions drawn from b at a fixed snapshot, the sample mean of `rollout - old` estimates conditional KL from behavior to the old training policy. Individual observations can be negative. Track quantiles of both log-ratios, the TIS cap rate and the fraction where PPO actually clips the gain. A mean combined ratio can hide opposing shifts.

Another check on valid actions is the effective sample size of the weights, $N_{\mathrm{eff}}=(\sum_i w_i)^2/\sum_i w_i^2$. It equals the action count for equal weights and approaches one when a single weight dominates. Read it alongside the cap rate: lowering the cap can make weights look more uniform while increasing truncation bias. Tokens within a response are correlated, so this diagnoses weight concentration, not the number of independent trajectories.

| Symptom | Metric to check | Likely cause | Actionable test or fix |
|---|---|---|---|
| Sudden staleness spike | Queued tokens, p95 wait and version gap, publication interval | Excess production or delayed weight delivery | Split delays before and after enqueueing; throttle, rebalance pools and verify version acknowledgments |
| Engine KL spikes at $\tau=0$ | Matched-prefix log-prob gaps, TIS cap rate, sampler settings | Pre-filter scores, quantization or batch changes | Align sampling transforms, replay at fixed batch shape in BF16 and restore optimizations one at a time |
| MoE reward or entropy collapses | Per-layer expert loads, routing flip rates and margins | Hot experts or different expert choices during replay | Compare routes on fixed inputs; test higher router precision and route replay separately |
| GPUs idle at the tail | Active slots, p99 length, group completion and tool waits | Batch barrier or slots held by long tool calls | Refill continuously, pause long responses and audit cancellation against complete groups |
| OOM only when resharding | Phase peaks, largest gather bucket, lingering KV and optimizer bytes | Old and new copies coexist with scratch buffers | Offload idle state, shrink and reuse buckets, check async transfer completion |
| Sandbox timeouts rise as rewards fall | Queue vs. execution time, exit reasons and retry pass rate | Platform congestion counted as program failure | Retry the identical artifact on a clean snapshot and classify task and infrastructure failures separately |

### 4.3 Verifiable Sandboxes and Tool Waits

> [!WARNING]
> **The execution environment is part of the reward function.** Run untrusted code in an isolated sandbox or [microVM](https://firecracker-microvm.github.io/) with CPU, memory, process, filesystem, network and execution-time limits. Keep host credentials and writable grading logic out of reach. Record the image, test version, input artifact and exit reason for reproducible scoring.

> [!NOTE]
> **Attribute timeouts.** A program exceeding its agreed dedicated execution budget can fail under the task rules. Queue expiry, node loss or a verifier crash yields no reliable score. Retry the same artifact a bounded number of times, then mark unresolved results missing and report coverage. For relative rewards specify whether to rescore or defer the group rather than silently inserting zero.

> [!TIP]
> **Release the decode slot during tool waits.** Branch environments from a clean baseline with copy-on-write (COW) snapshots so candidates do not share writable state. Keep KV resident for short calls. For long waits, offload KV to host memory or recompute on return. Compare transfer and recomputation costs and check the weight version before resuming. Queue CPU tests separately from GPU judges.

## 5. Hands-On Exercises & Self-Check

- Primary [29_rollout_correction.py](../../../exercises/29_rollout_correction.py) · [Tests](../../../tests/test_29_rollout_correction.py) · [Reference](../../../reference/29_rollout_correction.py)
- Primary [30_off_policy.py](../../../exercises/30_off_policy.py) · [Tests](../../../tests/test_30_off_policy.py) · [Reference](../../../reference/30_off_policy.py)

### Exercises 29, 30a and 30b: Split and Correct

`new`, `old` and `rollout` are selected action log-probs of shape `[B,T]`. The boolean action `mask` and `advantages` have the same shape. Both `cap` and `clip_eps` are positive scalars. Ignore masked values even when they are NaN.

- `token_tis_weights(old, rollout, mask, cap)`: clamp `old - rollout` from above at `log(cap)` before exponentiating. No floor or rejection. Return detached `[B,T]` weights with zeros at masked positions.
- `log_ratio_parts(new, old, rollout, mask)`: return `new - old.detach()` and detached `old - rollout`, in that order, zeroing both at invalid positions. Their sum on valid actions must recover `new - rollout`. Only the first term tracks `new`.
- `corrected_ppo_loss(new, old, rollout, mask, advantages, clip_eps, cap)`: apply PPO clipping only to the lag ratio and multiply the gain by frozen TIS weights. Return the negative mean over valid actions, not a weight-normalized mean. Detach advantages. Only `new` receives gradients. Return a differentiable scalar zero for an empty mask.

### Exercise 30c: Carry the Record Through an Update

`off_policy_step(actor, engine, optimizer, prompt_ids, verify, generator, *, attention_mask, max_new_tokens, epochs=2, cap=2., clip_eps=.2)` uses the [shared helpers](../../../exercises/_rollout.py) imported by `from ._rollout import generate, score`. Do not write another cache loop. Here `old` means the actor before its first update. The helper does not fetch a historical async snapshot. If the separate engine and actor already differ, the second term includes that difference.

1. **Validate.** Supply left-padded `prompt_ids` and the required boolean `attention_mask`, both `[B,P]`. Each row needs a real token, with no gaps or right padding. Raise `ValueError` before sampling for nonpositive `max_new_tokens` (T), `epochs`, `cap` or `clip_eps`.
2. **Sample once.** `ids, mask, rollout = generate(engine, prompt_ids, attention_mask, max_new_tokens, 1., generator)` samples without gradients at temperature 1. The helper calls `prefill`, then `decode` with the newest token, full prefix mask and cache. When active rows shrink and decoding must continue, it first calls `select_cache` with local survivor indices. Sample only live rows in order and stop when all finish. The first EOS 0 counts; subsequent padding to T is zero with a false mask.
3. **Freeze the record.** Call `verify(ids, mask)` once. Check that its `[B]` scores are finite and broadcast them as advantages on valid actions, zero elsewhere. Call `score(actor, prompt_ids, attention_mask, ids, mask, 1.)` once under `torch.no_grad()` for `old`. It combines prompt and response masks and replays without a generation cache, aligning the first response token with the output at the last prompt position.
4. **Update and return.** Each epoch clear gradients, use differentiable `score` on the same batch for `new`, backpropagate `corrected_ppo_loss` and step once. Never resample, reverify or refresh `old`. Return a detached dictionary with `ids`, `mask`, `rollout`, `old` and `advantages` of shape `[B,T]` and `losses` of shape `[epochs]`.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 29
POSTTRAINLAB_TARGET=exercises bash run-test 30
```

### Self-Check

1. You saved only v40 sampling log-probs and v43 replay scores. Can you infer policy lag from the total ratio of 1.8? What is the minimal control?

<details>
<summary>Show answer</summary>

No. An intermediate probability of 0.15 would imply a lag ratio of 1.2, while 0.10 would imply 1.8. Replay the same prefix with the v40 trainer or retrieve its previously computed scores. If the snapshot is lost, a new synchronous control can diagnose today's engine but cannot reconstruct this record.

</details>

2. Switching from eight samples to the fastest eight of ten improves throughput and mean reward. Same-snapshot engine KL is unchanged. Is this an algorithmic improvement?

<details>
<summary>Show answer</summary>

Not established. Completion time selects group members, potentially overrepresenting short problems and answers and changing the advantage baseline. Randomly retain complete groups and compare eight preselected members with the fastest eight in each group. Count compute spent before cancellation. Then evaluate policy quality at fixed GPU-hours under the same independent protocol.

</details>

3. The queue is empty and the lag limit is two. A trajectory started at v40 and finished at v43 after a tool call. The learner is at v43. Can you admit it at zero lag? Can TIS replace the version check?

<details>
<summary>Show answer</summary>

The earliest action is three versions old. Under a maximum-over-actions rule, reject or regenerate the trace. Check whether KV was rebuilt on resumption and replay each segment under its own version. TIS bounds the same-snapshot engine weight. It cannot remove the stale prefix distribution or infer missing version tags.

</details>

## 6. Summary & Further Reading

- Budget concurrency from resident KV positions. Budget training and transition peaks from sharded state, activations and in-flight buffers.
- Time decode tails, verification waits and weight transfers separately. Check sample selection caused by cancellation and rejection.
- Match async throughput in valid actions, bound version gaps and keep each action's behavior probability and provenance.
- Use same-snapshot replay to isolate engine mismatch. PPO clips the lag ratio and TIS caps the engine weight. One clip on their product cannot replace both.

A trajectory now contains a program, its test output and the next edit. The error message changes the next decision, but the model did not generate it. Part III opens in Chapter 18 with a POMDP and observation masks to express that distinction.

**Further reading**

- [vLLM / PagedAttention](https://arxiv.org/abs/2309.06180) and [SGLang / RadixAttention](https://arxiv.org/abs/2312.07104): compare physical page management with prefix indexing.
- [HybridFlow](https://arxiv.org/abs/2409.19256) and [verl](https://github.com/verl-project/verl): follow weight layouts through a training-to-generation transition.
- [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) and [AReaL](https://arxiv.org/abs/2505.24298): compare role placement, async scheduling and staleness control.
- [Rollout-Training Mismatch / TIS](https://www.opt-ml.org/papers/2025/paper116.pdf), [PPO](https://arxiv.org/abs/1707.06347) and the [Algorithm Index](../../../ALGORITHMS.md): distinguish the original methods from the composite objective in Exercises 29 and 30.

---

[Previous: 16](ch16_rewards_verifiers.md) · [Tutorial Index](../README.md) · [Next: 18](../part3-agentic-rl/ch18_agentic_pomdp.md)
