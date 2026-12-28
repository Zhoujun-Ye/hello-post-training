[简体中文](../../zh/part3-agentic-rl/ch21_agentic_coldstart.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 21 · Cold Starts, RFT, and Error Recovery

> [!NOTE]
> **Core Question**: How can a student get its first win after a wrong first move?
>
> **Learning Goals**: Estimate the chance of no wins, derive RFT and locate the targets in a recovery trace.
>
> **Prerequisites & Exercises**: Chapters 6, 13 and 18; Exercise 33.
>
> **Est. Time**: 35 minutes.

## 1. Why This Matters: A Concrete Scenario

A teacher always opens the right file. A student opens the wrong one and sees `file not found`. The teacher's perfect demonstrations say nothing about this prefix. **What should the student do on the very next turn?** Cold Start training needs to make a winning path reachable from the histories the student actually visits.

Inspect the next three turns: `open("config.yaml")`, the same call, then the same call again. A single `listdir` would reveal the file under `conf/`. Which demonstration would you keep: the direct route or the one that recovers?

## 2. Visual Intuition & Worked Example

```mermaid
flowchart TD
    X["Find the config"] --> A["Open correct path"] --> V["Verified success"]
    X --> B["Open wrong path"] --> O["Environment: file not found"]
    O --> C["List directory and retry"] --> V
    O --> D["Repeat same call until timeout"] --> F["Reject trajectory"]
    V --> K["RFT: keep both paths, train on actions"]
```

Deleting the failed call and its reply from the recovery path makes listing the directory look spontaneous. Keeping them teaches **Error Recovery** in context. The error message conditions the retry but is not itself a label. The failed call is an action and, under plain RFT, it too gets imitated. This is a real trade-off of selecting whole trajectories.

Sample each path once. The direct route takes one call, the recovery takes three, and the loop times out. RFT keeps two traces with four calls. The recovery accounts for 75% of calls but gets 50% of the trajectory weight in Exercise 33.

## 3. Core Math & Algorithm Breakdown

### Getting the first contrast

Let $\mathcal{T}^+(x)=\lbrace\tau:R(\tau)=1\rbrace$ and $p=P_{\theta_{\mathrm{old}}}(\mathcal{T}^+(x)\mid x)$. If every winning path requires an action with zero sampling probability, $p=0$. All returns and centered advantages then vanish, as does the sampled outcome gradient. For $G$ independent attempts:

```math
P(\text{no pass})=(1-p)^G,\qquad
P(\text{mixed})=1-(1-p)^G-p^G.
```

All failures and all successes are disjoint. Subtract both tails to count the groups that offer contrast.

Even at $p=0.01$, eight attempts miss every success about 92% of the time. The scale $1/G$ is a sampling heuristic, not a hard cutoff. At the opposite extreme, perfect imitation of a single winning script also eliminates contrast on deterministic tasks.

### Why clean cloning compounds errors

Behavior cloning optimizes on expert histories $d_{\pi^{\star}}$, but deployment samples student histories. If the conditional chance of leaving the expert path is $\varepsilon$ at every still-clean step, survival is $(1-\varepsilon)^T$ by the chain rule. With only an upper bound on error this is a **lower bound** on survival. At 2% over 50 turns, survival in the constant-rate example is about 36%.

After a first deviation the remaining decisions can all go wrong. By step $k$ the chance of deviation is at most $k\varepsilon$. Summing bounded per-step excess costs gives the familiar worst-case scaling, not a quadratic probability of terminal failure:

```math
\sum_{k=1}^T k\varepsilon=\frac{\varepsilon T(T+1)}{2}=O(\varepsilon T^2).
```

### Rejection sampling fine-tuning (RFT)

Sample the base policy or teacher in the live sandbox and keep verified successes. For $p_{\mathrm{base}}(x)\gt 0$ this samples a conditional distribution:

```math
q^{\star}(\tau\mid x)=
\frac{P_{\pi_{\mathrm{base}}}(\tau\mid x)\thinspace\mathbf{1}[R(\tau)=1]}
{p_{\mathrm{base}}(x)}.
```

Freeze that target. Expand forward KL using Chapter 18's trajectory factorization:

```math
D_{\mathrm{KL}}(q^{\star} \parallel P_\theta)
=\mathbb{E}_{q^{\star}}\left[\log q^{\star}-\sum_k\log P_{\mathcal{E}}(o_k\mid h_k,a_k)
-\sum_k\log\pi_\theta(a_k\mid h_k)\right].
```

```math
D_{\mathrm{KL}}(q^{\star} \parallel P_\theta)=C-
\mathbb{E}_{q^{\star}}\left[\sum_t m_t\log\pi_\theta(z_t\mid z_{\lt t})\right].
```

The first two terms go into $C$ because neither changes with the student. Thus the trainable term is masked negative log-likelihood (NLL). Missing any positive-mass target path entirely gives infinite forward KL. This favors covering diverse successes but cannot invent a recovery absent from the sample.

### On-policy distillation (OPD)

Another way to reach realistic errors is to let the student act and ask a stronger teacher to score the sampled action tokens. Use a dense reverse-KL signal in the masked gradient:

```math
\hat{A}_{t}^{\mathrm{OPD}}=\log\pi_{\mathrm{teach}}(z_t\mid z_{\lt t})
-\log\pi_{\theta_{\mathrm{old}}}(z_t\mid z_{\lt t}).
```

If the student gives the first token of a directory listing probability 0.1 and the teacher gives it 0.4, the signal is $\log 4$. It favors that choice without promising a successful fix.

If the teacher saw a longer log or a different tool schema, this compares different decisions. Score the same token on exactly the same prefix, including failures.

| Signal | Who reached the prefix? | What happens at an error? |
| --- | --- | --- |
| Clean demonstration | Expert | Only demonstrated histories are covered |
| RFT | Verified sampler | Imitate the recovery and the mistake that preceded it |
| OPD | Student | Compare teacher and student log probabilities on the sampled action |

## 4. Engineering Insights & Common Pitfalls

- [ ] Count all-failure groups from the original start before evaluating intermediate starts.
- [ ] At the same error prefix, compare unchanged retries with directory inspections.
- [ ] Audit a recovery: the error must be visible but never a prediction target.

> [!WARNING]
> At zero base pass rate the RFT denominator vanishes. Use a stronger demonstrator or start from valid intermediate snapshots, then move the start back toward the original task. Report full-start success separately.

> [!TIP]
> Track mixed groups and distinct tool sequences alongside token entropy. Ten paraphrases of the same plan may have high lexical diversity but offer no new recovery strategy.

## 5. Hands-On Exercises & Self-Check

### Exercise 33: Keep the paths that worked

[33_agentic_replay.py](../../../exercises/33_agentic_replay.py) · [Tests](../../../tests/test_33_agentic_replay.py) · [Reference](../../../reference/33_agentic_replay.py)

**33a `rft_loss`.** Use `[B,T]` log probabilities and Boolean `action_mask` with Boolean `verified` labels `[B]`. Score actions on both sides of an error. Keep verified rows with $N_i=\sum_t m_{i,t}\gt 0$ in set $I$. The exercise deliberately **averages within each trajectory** before averaging rows, unlike the sum in the exact KL. Two paths of lengths 2 and 8 with mean NLLs 1 and 3 yield 2, not the pooled-token mean 2.6.

```math
L_{\mathrm{RFT}}=-\frac{1}{|I|}\sum_{i\in I}\frac{1}{N_i}\sum_t m_{i,t}\log p_{i,t},
\qquad L=L_{\mathrm{online}}+wL_{\mathrm{RFT}}.
```

Return a differentiable zero if $I$ is empty.

**33b** In `hybrid_replay_loss` keep the supplied online loss intact and add weighted replay NLL separately. Both branches need gradients. Old successes are not fresh group members.

**33c `replay_update`.** Require positive `capacity` and `sample_size`. Reuse the same `buffer` list across calls. In Exercise 31 batch order, take verified rows with actions only. Strip right padding, clone each 1D `(input_ids, action_mask)` pair independently and evict oldest first beyond capacity. Keep the actions and observations around a tool error.

Use `randperm` with the supplied `generator` to sample up to `sample_size` entries without replacement. Right-pad just the sample, call `actor(ids, attention_mask=...)` once, apply the causal shift and reduce as in 33a. Step once and return a detached scalar loss. An all-failure batch can still use older entries. An empty buffer skips the forward and update and returns scalar zero.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 33
```

### Self-Check

**Check 1.** Which parts of a recovered trajectory disappear from the NLL but remain visible to the policy?

<details>
<summary>Show answer</summary>

Prompts, injected controls and tool replies including errors are context only. The failed call itself was a policy action, so ordinary RFT imitates it on a winning trace.

</details>

**Check 2.** Why might higher cold-start accuracy leave fewer useful groups for RL?

<details>
<summary>Show answer</summary>

As the pass rate approaches one, all-win groups become common. Their centered rewards are zero too. Accuracy and the fraction of informative groups measure different things.

</details>

## 6. Summary & Further Reading

- Sparse rewards first test whether a win is reachable.
- The error conditions recovery; a winning trace may still contain bad actions.
- RFT selects complete runs; OPD gives feedback at student prefixes.

The student finally lists the directory. How much weight goes to that short query versus the long reasoning that follows? Chapter 22 counts both.

[RFT](https://arxiv.org/abs/2308.01825) · [STaR](https://arxiv.org/abs/2203.14465) · [DAgger](https://arxiv.org/abs/1011.0686) · [ALGORITHMS.md](../../../ALGORITHMS.md)

---

[Previous · 20](ch20_agentic_selfplay_worldmodels.md) · [Tutorial Index](../README.md) · [Next · 22](ch22_agentic_mt_grpo.md)
