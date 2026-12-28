[简体中文](../../zh/part3-agentic-rl/ch25_agentic_replay_hybrid.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 25 · Replaying Rare Successes: Online Credit and Imitation

> [!NOTE]
> **Core Question**: How can we reuse yesterday’s one win without inflating today’s success rate?
>
> **Learning Goals**: Distinguish policy shift from selection bias, quantify baseline distortion and separate the two losses.
>
> **Prerequisites & Exercises**: Chapters 18, 21 and 22; revisit Exercise 33.
>
> **Est. Time**: 35 minutes.

## 1. Why This Matters: A Concrete Scenario

A group of eight attempts fails every test. With binary outcomes, each centered reward is $0-0=0$. At a 5% independent success rate this happens with probability $0.95^8\approx0.663$. The agent needs to see a successful recovery, yet the online baseline needs to describe what the agent **actually sampled**. Can Experience Replay do both?

Rare Success Replay stores verified trajectories from earlier checkpoints or stronger policies. A stored win is evidence that a solution exists. It is not evidence that the current agent wins once every eight tries.

Imagine the dashboard jumping from 0 to 12.5% before a single update. Open trace eight: its timestamp is yesterday’s. Remove it from both numerator and denominator. What can it still teach?

## 2. Visual Intuition & Worked Example

Suppose an old run called a tool with a bad path, read the error, corrected the path and fixed the bug. Keep the recovery intact for imitation. Meanwhile, estimate relative credit from the fresh group alone.

```mermaid
flowchart TD
    A["On-policy draws: 0, 0, 0, 0"] --> B["Fresh group only: mean 0"]
    B --> C["RL loss: no contrast here"]
    D["Rare-success replay buffer"] --> E["Reverify and keep full history"]
    E --> F["Weighted NLL: actions only"]
    C --> G["Sum losses, update one policy"]
    F --> G
```

If instead we replace the fourth failure by a guaranteed win, the mean becomes 0.25. Each remaining failure gets $-0.25$ before standardization. No new comparison among the three failures explains which one came closest. The change came entirely from sample selection.

Put the old trace back on the replay path. Mean action NLL of 2 at weight 0.1 adds 0.2 to the loss. The online mean stays zero. **Share parameters, not the sample used for statistics.**

## 3. Core Math & Algorithm Breakdown

| What changed? | Example | Can a policy ratio fix it? |
| --- | --- | --- |
| Sampling policy | Unfiltered old rollouts | Yes with coverage and unchanged environment |
| Selection rule | Only successes retained | No failures left to reconstruct the full law |
| Environment | Different reply distribution for the same query | Observation factors need not cancel |

### Policy shift: who generated the actions?

Start with an **unfiltered** trajectory $\tau$ from behavior policy $\pi_\beta$ on task $x$. Assume coverage of the target distribution and identical initial conditions and environment kernels. Each turn contributes one action probability and one observation probability:

```math
P_\pi(\tau\mid x)=\prod_{k=1}^T\pi(a_k\mid h_k)P_{\mathcal{E}}(o_k\mid h_k,a_k).
```

Take the ratio on the same recorded history. Observation factors cancel; expand each action autoregressively into tokens $z_t$, with $m_t=1$ only for policy actions:

```math
w(\tau)=\frac{P_\theta(\tau\mid x)}{P_{\pi_\beta}(\tau\mid x)}
=\prod_k\frac{\pi_\theta(a_k\mid h_k)}{\pi_\beta(a_k\mid h_k)}
=\prod_{t:m_t=1}\frac{\pi_\theta(z_t\mid z_{\lt t})}{\pi_\beta(z_t\mid z_{\lt t})}.
```

Tool outputs remain in $z_{\lt t}$ even though their probabilities are absent from the product. For a trajectory statistic $f$, multiplying by $w$ converts $\mathbb{E}_ {P_{\pi_\beta}}[wf]$ to $\mathbb{E}_ {P_\theta}[f]$. But even a ratio of 1.01 repeated 1,000 times gives about 20,959. Adding log ratios helps numerical stability, not statistical variance.

### Selection bias: which trajectories survived?

Let $p_\beta(x)\gt 0$ be the behavior policy's pass probability. A buffer keeping only wins samples from

```math
q_+(\tau\mid x)=\frac{P_{\pi_\beta}(\tau\mid x)\mathbf{1}\lbrace R(\tau)=1\rbrace}{p_\beta(x)}.
```

Multiplying this by $w$ leaves the indicator and normalization in place. Even when the policies coincide and $w=1$, no failure can appear. A success-only buffer cannot reconstruct the full rollout distribution by ordinary policy ratios.

For a fixed group size $G$, take one guaranteed success and $G-1$ fresh independent draws with pass probability $p=p_{\theta_{\mathrm{old}}}(x)$. Linearity gives

```math
\bar{R}_{\mathrm{mix}}=\frac{1+\sum_{i=1}^{G-1}R_i}{G},
\qquad \mathbb{E}[\bar{R}_{\mathrm{mix}}]=\frac{1+(G-1)p}{G}
=p+\frac{1-p}{G}.
```

```math
\mathbb{E}[R_i-\bar{R}_{\mathrm{mix}}]=-\frac{1-p}{G}
\quad (i\text{ online}).
```

The replaced draw used to contribute $p$ on average. It now contributes 1. Spread that extra $1-p$ over $G$ slots and you have both the baseline increase and the amount subtracted from each online draw.

With $G=8,p=0.05$, the expected baseline jumps to 0.16875. The shift is largest on hard tasks, precisely where replay is tempting. This calculation concerns **centered rewards**; dividing by a random standard deviation or clipping gradients requires separate analysis.

### Off-Policy Hybrid: combine losses, not groups

Minimize $\mathcal{L}_ {\mathrm{RL}}=-J_{\mathrm{RL}}$ on fresh data. For each verified replay with $N^+=\sum_t m_t\gt 0$, average negative log-likelihood (NLL) over its actions first, then average over trajectories in the fixed buffer $\mathcal{B}_ {+}$:

```math
\mathcal{L}_{\mathrm{hybrid}}=\mathcal{L}_{\mathrm{RL}}
-\lambda_{\mathrm{NLL}}\mathbb{E}_{\tau^+\sim\mathcal{B}_+}
\left[\frac{1}{N^+}\sum_t m_t\log\pi_\theta(z_t\mid z_{\lt t})\right].
```

The buffer is fixed during differentiation. There is no derivative of its sampling probabilities, but the current policy's log probabilities **must** retain gradients:

```math
\nabla_\theta\mathcal{L}_{\mathrm{hybrid}}=\nabla_\theta\mathcal{L}_{\mathrm{RL}}
-\lambda_{\mathrm{NLL}}\mathbb{E}_{\tau^+\sim\mathcal{B}_+}
\left[\frac{1}{N^+}\sum_t m_t\nabla_\theta\log\pi_\theta(z_t\mid z_{\lt t})\right].
```

For $\lambda_{\mathrm{NLL}}\gt 0$, the auxiliary term favors demonstrated actions, as in forward-KL fitting on demonstration prefixes. Length normalization changes the weighting relative to whole-trajectory KL, and the online gradient may oppose imitation. That may make fresh wins frequent enough for online comparisons to resume. This is an intentional auxiliary objective, not an unbiased reconstruction of online RL.

### Alternative: a genuine token mixture

If the behavior distribution at **each token** is actually $\mu_\alpha=(1-\alpha)\pi_{\theta_{\mathrm{old}}}+\alpha\pi_\beta$ for $0\lt \alpha\lt 1$, use its density in the denominator. At a common prefix, nonnegativity of the second component implies

```math
r_t^{\mathrm{mix}}(\theta)=\frac{\pi_\theta(z_t\mid z_{\lt t})}{\mu_\alpha(z_t\mid z_{\lt t})},
\qquad r_t^{\mathrm{mix}}(\theta_{\mathrm{old}})\le\frac{1}{1-\alpha}.
```

At $\alpha=0.2$ this caps a single old-policy ratio at 1.25. It does not bound the entire product by 1.25, hold after arbitrary policy drift, or undo outcome filtering. Choosing one policy once per episode also gives a mixture of products, not this product of mixtures.

## 4. Engineering Insights & Common Pitfalls

- [ ] Toggle replay on a fixed batch: fresh group membership, mean and advantages should not move.
- [ ] Mutate the source batch after insertion and check that the buffer did not change.
- [ ] Check both empty replay and zero replay weight on fixed online draws.

> [!WARNING]
> Check tool versions and rerun the current verifier before trusting old wins. Changed observation kernels invalidate cancellation; changed grading alone can invalidate the success label even when the transcript remains possible.

> [!TIP]
> Log fresh pass rate and replay NLL separately. Falling imitation loss with flat online success is a reason to inspect transfer, not to count stored wins in the online metric.

## 5. Hands-On Exercises & Self-Check

### Revisit Exercise 33: Track a win across batches

[33_agentic_replay.py](../../../exercises/33_agentic_replay.py) · [Tests](../../../tests/test_33_agentic_replay.py) · [Reference](../../../reference/33_agentic_replay.py)

- 33a `rft_loss(log_probs, action_mask, verified)`: use `[B,T]` log probabilities and Boolean action masks with `[B]` terminal labels. Keep even the actions before tool errors in successful recoveries. Skip rejected and empty rows; if none remain, return a differentiable zero.
- 33b `hybrid_replay_loss(online_loss, replay_log_probs, replay_mask, verified, weight)`: add `weight` times 33a to the supplied online loss. Preserve both gradient paths. Do not recompute online advantages.

Check the reduction: for two verified rows with action NLLs `[2]` and `[0,0,0]`, the result is $(2+0)/2=1$, not $2/4$. With online loss 0.7 and weight 0.2 the hybrid loss is 0.9.

**33c `replay_update`.** Require positive `capacity` and `sample_size`. Reuse the same `buffer` list across calls. In Exercise 31 batch order, take verified rows with actions only. Strip right padding, clone each 1D `(input_ids, action_mask)` pair independently and evict oldest first beyond capacity. Keep the actions and observations around a tool error.

Use `randperm` with the supplied `generator` to sample up to `sample_size` entries without replacement. Right-pad just the sample, call `actor(ids, attention_mask=...)` once, apply the causal shift and reduce as in 33a. Step once and return a detached scalar loss. An all-failure batch can still use older entries. An empty buffer skips the forward and update and returns scalar zero.

**Trace the queue.** With capacity two, insert A then B. Both are still available after an all-failure batch. Insert verified C and only B and C remain. The 33c imitation step does not recompute the online term in 33b.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 33
```

### Self-Check

**Check 1.** Why does a buffer collected by the current policy still shift the baseline if it stores only successes?

<details>
<summary>Show answer</summary>

Matching policies removes policy shift only. A filtered draw succeeds with probability 1 rather than $p$. Replacing a fresh draw raises the expected baseline by $(1-p)/G$.

</details>

**Check 2.** With no usable replay, what should happen to the online loss and its gradient?

<details>
<summary>Show answer</summary>

Replay contributes a differentiable zero. The mixed loss equals the online loss, with coefficient one and unchanged online gradient. A standalone 33c call on an empty buffer skips the update.

</details>

## 6. Summary & Further Reading

- A past success establishes feasibility, not the current pass rate.
- Policy ratios cannot recover discarded failures.
- Use fresh groups for relative credit and a separate imitation loss for replay.

Replay preserves experience across runs. Chapter 26 asks what to preserve inside a run when the context fills up.

Revisit [multi-turn objectives](ch22_agentic_mt_grpo.md) for the online side. Compare the sampling assumptions above with [GiGPO's within-task groups](ch23_agentic_tree_gigpo.md).

[ALGORITHMS.md](../../../ALGORITHMS.md)

---

[Previous · 24](ch24_agentic_vapo_vineppo.md) · [Tutorial Index](../README.md) · [Next · 26](ch26_agentic_context_scaling.md)
