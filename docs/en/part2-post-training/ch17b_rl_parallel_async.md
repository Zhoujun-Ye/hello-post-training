[简体中文](../../zh/part2-post-training/ch17b_rl_parallel_async.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 17.2 · RL Infra II: Parallelism, Weight Resharding, and Async RL

> [!NOTE]
> **Core Question**: Why can't the rollout engine immediately use the weights after an optimizer step? Once it can, which older answers can still train the model?
>
> **Learning Goals**: Explain what each collective exchanges, trace peak memory during a weight switch and design an admission rule for mixed-version trajectories.
>
> **Prerequisites**: Memory budgets and group barriers in [Chapter 17.1](ch17_rl_systems_infra.md).

## 1. One Model, Two Execution Layouts

Ask where a layer lives during training. It may exist as fragments across processes, assembled only when the forward pass reaches that layer. Doing this on every decode iteration would make each new position wait for whole layers to cross the network repeatedly. It can be cheaper for each inference process to keep the exact slice it needs resident.

**The two engines optimize different resources.** A long-context MoE training job might use FSDP for optimizer state, CP for long-sequence activations and EP for experts. Generation has no backward pass but revisits every layer for every decoded token. A common choice is the smallest TP group that fits the weights and desired KV pool, followed by DP replicas serving independent requests. Large MoE inference jobs may retain EP. These axes address specific constraints; their degrees cannot always be multiplied independently.

Separate three questions. **Layout** determines what a process (rank) stores. **Communication** supplies missing information. **Scheduling** determines when work can start. Follow a training microbatch through its collectives, one updated snapshot to the rollout pool, then the resulting samples back to the learner.

## 2. Five Axes of Training Parallelism

### 2.1 DP and FSDP: Who Owns Parameters and Gradients?

In ordinary data parallelism (DP), each rank runs a full forward and backward pass on different samples. This gives different gradient contributions for the same parameters. AllReduce sums corresponding elements and delivers the same result to every rank. After normalization each rank updates locally. Communication moves gradients; every GPU holds a full model and optimizer state.

Fully sharded data parallelism (FSDP) changes ownership. Consider wrapping groups of layers and resharding after forward:

1. **AllGather before computation.** Each rank contributes its slice. All ranks in the group receive complete weights for this layer group and apply them to local samples.
2. **Release after use.** Free temporary full weights after forward and gather them again for backward if needed. Prefetching the next group can overlap communication with computation, but both groups may briefly occupy memory.
3. **ReduceScatter after backward.** Sum gradient contributions elementwise across ranks, then leave each rank with only the result corresponding to its parameter shard. Its optimizer updates that shard and its moments locally. The next gather reconstructs the updated layer.

Averaging DP gradients need not give a token mean. Suppose an update has T valid actions globally and the framework averages gradients across N data-parallel ranks. Multiply each rank's local loss **sum** by $N/T$ before backward. Omit N if the framework sums instead. The denominator must cover all accumulated microbatches in that update.

### 2.2 Tensor Parallelism (TP): Why Communicate Inside a Layer?

Follow two adjacent projections as in [Megatron-LM](https://arxiv.org/abs/1909.08053). In the mathematical convention $Y=XW$, columns of W index output features. Split the first projection by columns. Every rank gets the same X and computes its own output features. An elementwise nonlinearity needs no other columns, so these intermediate outputs can stay separate.

Split the second projection by rows so that each rank's local features match its assigned input rows. Every rank now computes a **partial sum** of the full output shape, missing contributions from other input channels:

```math
H_i=f(XW_i),\qquad Y=\sum_i H_i V_i.
```

Use AllReduce here if the next layer expects a complete Y everywhere. A sharded layout can instead use ReduceScatter followed by a later AllGather. Attention can likewise split heads and combine contributions at the output projection. TP synchronizes repeatedly inside layers. Small decode operations are particularly poor at hiding communication latency. Inspect interconnect topology and per-layer waits before adding ranks.

### 2.3 PP: Fill a Layer Pipeline with Microbatches

Pipeline parallelism (PP) assigns consecutive layers to stages. Forward sends boundary activations downstream; backward sends activation gradients upstream. Moving the whole batch as one unit leaves downstream stages waiting. Splitting it into microbatches lets one stage start fresh work while the next processes an earlier microbatch.

After warmup, **1F1B** alternates a forward pass on a new microbatch with a backward pass on an earlier one. Backward must wait for downstream gradients, so these usually involve different data. Compared with running all forwards first, earlier backward passes release activations sooner. Filling and draining the pipeline still cost time.

In a balanced, non-interleaved [pipeline model](https://arxiv.org/abs/2104.04473) with P stages and M microbatches, each stage has M units of useful forward-plus-backward work. Fill and drain together cost about P−1 such units. The idle fraction of total time is:

```math
f_{\mathrm{bubble}}=\frac{P-1}{P-1+M}.
```

At fixed global batch size, increasing M shrinks microbatches and can reduce matrix efficiency. Equal sample counts need not balance long reasoning traces. If one stage repeatedly stalls its neighbors, compare measured stage times and microbatch lengths before attributing all idle time to the theoretical bubble.

### 2.4 CP: Where Is the Earlier Context of a Split CoT?

DP can place different responses on different GPUs but cannot make a single oversized response fit. Context parallelism (CP) splits one sequence by position. Position-wise MLPs are local. Attention is harder: later queries still require earlier KV. Treating each shard as an independent causal sequence would change the model.

- **[Ring Attention](https://arxiv.org/abs/2310.01889).** Keep queries local and circulate KV blocks. For each incoming block, mask future positions using global indices and update the row maximum, normalization sum and weighted value sum. Rescale previous accumulators whenever the maximum changes. This combines blocks into one softmax rather than averaging independently normalized blocks. Transfer the next block while computing on the current one.
- **[Ulysses](https://arxiv.org/abs/2309.14509).** All-to-All transforms “some positions, all heads” into “all positions, some heads.” Each rank runs full-sequence attention for its assigned heads. A reverse exchange restores the original layout. Check head counts, GQA KV placement and parallel degree for compatibility.

One circulates history; the other changes ownership of heads and positions. Both preserve long-range dependencies. Neither removes the arithmetic of dense attention.

### 2.5 EP: How Does a Router Determine the Slowest Rank?

Expert parallelism (EP) places MoE experts on different ranks. The router chooses Top-K experts and weights per position. Group hidden vectors and original indices by destination rank. A dispatch All-to-All sends tokens to experts, each rank batches its local expert computations, then a return exchange sends results back. Restore original order and combine outputs with routing weights. Several experts can receive the same token.

The busiest receiver can delay the entire exchange even at normal average load. Compare peak and mean expert loads per layer, bytes dispatched, wait times and overflow drops. If capacity limits drop routes or an auxiliary loss changes expert choices, evaluate policy quality too. In the next chapter, different choices at training and generation time will also affect probabilities.

## 3. Weight Resharding: From Training Shards to Inference Weights

### 3.1 Trace a Source Shard to a Target Tensor

Return to the 32B budget. Eight-way full sharding leaves roughly 8 GB of BF16 weights per GPU. Inference uses groups of four TP ranks, each needing about 16 GB. Joining arbitrary pairs of shards will not work. A training shard may straddle parameter boundaries, while an inference rank needs **specific heads and channels in every layer**. Both inference replicas need the same layout.

Think of the HybridEngine conversion as a mapping. The source records parameter name, global shape, shard offset, dtype and expert ID. The destination records the operator, axis and interval assigned to each TP rank. Intersect every target slice with source shards to determine who sends which bytes to whom. CP primarily splits positions; replicated weights must not be joined into a wider matrix.

One implementation gathers a layer or bucket and slices it locally. Another sends just the required fragments directly to destination ranks. The former is easier to validate; the latter can reduce temporary copies at the expense of more irregular transfers. Only publish inference parameters, not optimizer moments or gradients.

### 3.2 Why Repack QKV and MLP Weights?

Suppose a kernel expects a locally fused QKV tensor. Select this rank's head slices separately from global Q, K and V, then concatenate or interleave them in kernel order. With GQA, Q is usually wider than K or V and some KV heads may require replication. Three equal slices of a fused tensor can have plausible shapes and the wrong semantics.

For gated MLPs, corresponding gate and up channels must meet on the same rank for elementwise multiplication. The down projection must split along matching input channels. Check storage transposes, fusion order, quantization groups and scales. **Matching shapes only prove loadability.** At matching precision, compare layer outputs and final logits for fixed prefixes, locate the first divergence, then enable quantization separately. Comparing sampled text alone confounds the check with sampling randomness.

### 3.3 Transition Peaks and Wake-Up Order

Two phases that fit separately can still run out of memory at handoff. Track remaining training state, populated inference shards, gather and conversion buffers, KV and runtime workspaces on each GPU. Count shared storage once and take the **maximum of the simultaneous sum**. In the previous budget, keeping all training state while allocating the target shard already leaves no scratch space.

1. **Retire training work.** Wait for optimizer writes and free unneeded gradients and activations. If necessary, offload master weights and moments to CPU, keeping compute weights available for resharding. Submitting an asynchronous copy does not make its source reusable.
2. **Wake inference.** Restore weight storage first. Gather, convert and write buckets, reusing buffers after transfer completion. Have all target ranks validate and acknowledge the same version. Only then size the KV pool from remaining capacity and admit work. Account for any large caches the runtime restores automatically on wake-up.
3. **Return to learning.** Stop admissions, finish or suspend active requests and save resumption records. Release KV and independent inference copies before restoring training state. If inference only read weights, retained training shards remain authoritative. Never reconstruct master weights from quantized inference copies.

Smaller buckets reduce peaks but add collectives. CPU offload saves device memory but adds host transfers and wake-up latency to the critical path. Measure peaks by phase and actual copy completion times before choosing which cost to reduce.

## 4. Colocation and Disaggregation: Who Waits for Whom?

### 4.1 Colocated HybridEngine vs. Disaggregated Async RL

```mermaid
flowchart TB
  subgraph shared["Colocated HybridEngine"]
    direction LR
    train["Train"] --> swap["Offload and reshard"] --> draw["Roll out"] --> restore["Free KV and restore"]
  end
  subgraph separate["Disaggregated Async RL"]
    direction LR
    pool["Rollout pool"] --> verify["Verify"] --> queue["Bounded queue"] --> learn["Learner pool"]
    learn --> sync["Publish weights"] --> pool
  end
```

**Colocation** time-shares one GPU pool. After an update, release unneeded gradients, offload optimizer state to CPU if necessary and reshard before allocating the KV pool. Release KV before restoring training state. This makes a single sampling version per round easy to enforce and gives both phases access to the whole machine in turn. Offload, resharding and the final straggler all sit on the critical path. Time them separately before deciding to split the pool.

**Disaggregation** assigns separate GPU pools to generation and learning. **Asynchrony** lets the learner update without waiting for all requests from one version. They are distinct choices: separate pools can still use a barrier. An async job might publish weights every step or every K steps via NCCL collectives over an RDMA-capable network. Frequent broadcasts compete for bandwidth; infrequent ones leave even newly admitted requests on older weights.

Hold total GPU count fixed. Assigning devices to generation can shrink the training shard group, raising resident state per learner GPU. Recalculate capacity on both sides before measuring whether overlap offsets slower individual phases and cross-pool transfers.

### 4.2 Rate Balance, Bounded Queues and Backpressure

![Figure 10: workers queue actions, behavior log-probabilities and versions while the learner publishes new weights](../../../assets/figures/fig10_async_rollout_arch.svg)

Samples move right; weights return left. The lower panel illustrates generic truncation of a total ratio. [Chapter 17.3](ch17c_rl_mismatch_sandboxes.md) will split that ratio for the exercises. For now, focus on whether the two rates in the upper panel use comparable units.

Let $R_{\mathrm{gen}}$ count valid actions delivered per second after verification and group assembly, and $R_{\mathrm{train}}$ count fresh actions consumed per second. Repeated epochs count the same data only once. Track the cost of cancellations and rejections separately. For sustained utilization without persistent buildup, aim for:

```math
R_{\mathrm{gen}}\approx R_{\mathrm{train}}.
```

Without drops or throttling, the queue grows at the difference between the rates. If it keeps growing, adding rollout GPUs only ages the data. Bound the queue in valid tokens. Near a high-water mark, admit fewer new prompts and prioritize completing existing groups. Resume below a low-water mark to avoid rapid oscillation. Also bound in-flight work or the backlog can simply move to verification. For an often-empty queue, inspect decoding supply, pending verification and incomplete groups separately before buying more rollout capacity.

## 5. In-Flight Updates and Per-Action Versions

### 5.1 When Can We Switch?

Publication has at least three timestamps: learner update completion, transfer completion and activation for requests across the inference group. Record each alongside the acknowledged version. Never let a single forward pass read new weights on some layers or TP ranks while others still use old weights.

**Pin through completion.** Drain old requests before an in-place switch or keep an independent old replica serving unfinished work. The former delays deployment behind long chains; the latter costs memory. Labeling a request with an old version while overwriting weights it still reads does not pin it.

**Switch at a safe boundary.** Pause requests, install every shard, recompute affected prefix KV under the new snapshot and resume decoding. Past actions stay unchanged. With old KV, new parameters would read intermediate states produced by old layers. The new version ID alone could not reproduce that forward pass.

### 5.2 Why Does a Final Trajectory Tag Underreport Lag?

A program first generates a tool call. The learner keeps updating while tests run. When the tool returns, the latest weights generate a revision. Its final version matches the learner, so a single final tag would make the entire trace look fresh. Yet the early decision about which tool to invoke determined which observation became available.

Record selected token, behavior log-prob, sampler configuration and actual weight version per action. Contiguous spans can share metadata via offsets. Denote the figure's version difference $\Delta$ by $\tau$. Use optimizer steps as a common version clock. At consumption the learner is at k and action t came from $v_t$. A maximum-lag rule for the whole trace is:

```math
\tau_t=k-v_t,\qquad \max_t\tau_t\le\tau_{\max}.
```

Reject or regenerate over-age traces under a declared rule and log rejection rates by length and task. Dropping mainly long problems changes the training distribution. Version count is not probability distance either. Three updates can imply very different policy changes at different learning rates.

Even a short queue cannot control tool waits before admission. Time first action to enqueue, queue residence and dequeue to actual update separately. Compare version lag with the probability change on an identical prefix. The latter can remain nonzero even at identical versions. That is the mismatch we isolate next.

**Further reading**

- [HybridFlow](https://arxiv.org/abs/2409.19256) and [verl](https://github.com/verl-project/verl): follow weight layouts through a training-to-generation transition.
- [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) and [AReaL](https://arxiv.org/abs/2505.24298): compare role placement, async scheduling and staleness control.

---

[Previous: 17.1](ch17_rl_systems_infra.md) · [Tutorial Index](../README.md) · [Next: 17.3](ch17c_rl_mismatch_sandboxes.md)
