[简体中文](../../zh/part3-agentic-rl/ch22_agentic_mt_grpo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 22 · Multi-Turn GRPO, DAPO, and GSPO

> [!NOTE]
> **Core Question**: How can a different denominator shift weight between turns on the same rollouts?
>
> **Learning Goals**: Compute turn weights, compare clipping rules and trace task shares after filtering faults.
>
> **Prerequisites & Exercises**: Chapters 9 to 11, 18 and 19; Exercises 34 and 35.
>
> **Est. Time**: 45 minutes.

## 1. Motivation & Core Intuition

Two attempts begin from the same workspace. In the first, a two-token query elicits a 100-token diagnostic. The agent then reasons for eight tokens and succeeds. In the second, it guesses in two tokens and fails. Only 12 of the 112 tokens following the prompts were sampled by the policy.

Even after the action mask excludes the diagnostic, the objective must specify how to distribute the successful attempt's credit. Averaging over tokens assigns more weight to the longer decision. Averaging over turns gives the query and the reasoning equal weight. Neither convention establishes which decision caused the success.

## 2. Visual Intuition & Worked Example

```mermaid
flowchart TD
    X["Same task and snapshot"] --> A["Query 2 → log 100 → reason 8"]
    X --> B["Guess 2"]
    A -->|"Pass 1"| C["MT-GRPO: center within group"]
    B -->|"Fail 0"| C
    C --> D["DAPO: 12 action tokens"] --> F["Query vs reasoning mass: 1 : 4"]
    C --> E["Turn GSPO: 3 active turns"] --> G["Query vs reasoning mass: 1 : 1"]
```

The mean reward is 0.5, so the centered advantages are $+1/2$ and $-1/2$. Evaluate the gradient at the old policy without discounting. All ratios equal one, and clipping is inactive. The entries below sum the signed coefficients of the token log-probability gradients within each turn. The denominators are 12 action tokens and three nonempty turns, respectively.

For the query, count tokens to get $2\cdot(1/2)/12=1/12$. Count turns instead and it gets $(1/2)/3=1/6$, split equally between its two tokens.

| Turn | Token mean | Equal turn mean |
| --- | ---: | ---: |
| Query | $2/24$ | $1/6$ |
| Reason | $8/24$ | $1/6$ |
| Guess | $-2/24$ | $-1/6$ |

Under token averaging, the reasoning turn carries four times the weight of the query. Equal weighting of turns removes this dependence on length, but it does not equalize trajectories: the successful attempt still accounts for two of the three turns.

## 3. Mathematical Formulation & Algorithm

Multi-turn GRPO (MT-GRPO) first compares outcomes across attempts at the same task. We use mean centering only and feed the same episode credit into two different objectives. Holding credit fixed isolates the effect of the reduction.

| Choice | Masked DAPO | Turn-level GSPO variant |
| --- | --- | --- |
| Ratio | One action token | Geometric mean within a turn |
| Clip decision | Once per action token | Once per nonempty turn |
| Batch denominator | Active action tokens | Nonempty turns |

### From rollout to masked DAPO

1. Freeze $\pi_{\theta_{\mathrm{old}}}$. Reset the sandbox per attempt and collect $G$ attempts per prompt. Mark sampled tokens 1 and injected tokens 0. Stop at submission, turn limit or context limit, then verify the final state.
2. Remove infrastructure faults before computing statistics. Dynamic Sampling skips groups with no outcome variation. On retained groups use $\hat{A}_ i=R_i-\bar{R}$ with $\bar{R}$ the valid group mean. Some GRPO variants additionally divide by group standard deviation.
3. Hold the old scores and advantages fixed across update epochs. Recompute new scores with the full prefix, including tool output. For retained trajectories define

```math
N_i=\sum_t m_{i,t},\qquad
r_{i,t}=\frac{\pi_\theta(z_{i,t}\mid z_{i,\lt t})}
{\pi_{\theta_{\mathrm{old}}}(z_{i,t}\mid z_{i,\lt t})}.
```

```math
f(r,A)=\min\left(rA,\mathrm{clip}(r,1-\epsilon_{\mathrm{low}},1+\epsilon_{\mathrm{high}})A\right).
```

```math
\hat{J}_{\mathrm{DAPO}}=\frac{\sum_{i,t}m_{i,t}f(r_{i,t},\hat{A}_i)}{\sum_i N_i}.
```

The denominator counts $N_i$ action tokens per trajectory. At each such position, $r_{i,t}$ compares the policies on an identical prefix. The minimum in $f$ selects the more conservative gain: at $r=1.4$ with cap 1.2 and advantage 0.5, the clipped gain is 0.6 rather than 0.7.

Maximize this batch surrogate or minimize its negative. For positive advantage the upper cap limits further gains; for negative advantage the lower floor limits gains from suppressing the action. Clip-Higher uses $\epsilon_{\mathrm{high}}\gt \epsilon_{\mathrm{low}}$ to leave more room for promising rare actions to grow.

### Length and credit dilution

At $\theta=\theta_{\mathrm{old}}$, $r=1$ is inside the clip interval and $\nabla_\theta r=r\nabla_\theta\log\pi_\theta$. Let $a_{i,k}$ denote action positions in turn $k$, $n_{i,k}$ their count, and $g_{i,k}$ their summed score vector at this point:

```math
g_{i,k}=\sum_{t\in a_{i,k}}\nabla_\theta\log\pi_\theta(z_{i,t}\mid z_{i,\lt t}),
\qquad
\nabla_\theta\hat{J}_{\mathrm{DAPO}}\big|_{\theta_{\mathrm{old}}}
=\frac{\sum_i\hat{A}_{i}\sum_k g_{i,k}}{\sum_j N_j}.
```

The scalar mass grows with length, but vectors may cancel. A separate problem persists even at equal lengths. Suppose only turn $k^{\star}$ is informative. Drop the episode index and separate the unnormalized contribution:

```math
\hat{g}=\hat{A} g_{k^{\star}}+\sum_{k\ne k^{\star}}\hat{A} g_k.
```

Assume the other terms have mean zero, the centered terms are mutually uncorrelated, and each irrelevant turn has variance $\sigma_{\mathrm{noise}}^2$. Only the pivotal term contributes to $\mu=\mathbb{E}[\hat{g}]$, but expanding the squared norm leaves every diagonal variance:

```math
\mathbb{E}[\Vert\hat{g}-\mu\Vert_2^2]=\sigma_{\mathrm{sig}}^2+(T-1)\sigma_{\mathrm{noise}}^2,
\quad
\mathrm{SNR}=\frac{\Vert\mu\Vert_2}{\sqrt{\sigma_{\mathrm{sig}}^2+(T-1)\sigma_{\mathrm{noise}}^2}}.
```

For fixed signal and positive constant noise this falls as $1/\sqrt{T}$. Correlated turns need covariance terms. On an individual failed run even an excellent first query receives negative credit.

### One clip per turn

GSPO can pool over all action tokens in a sequence. The turn variant instead exponentiates the mean log ratio within each nonempty turn:

```math
s_{i,k}=\exp\left(\frac{1}{n_{i,k}}\sum_{t\in a_{i,k}}\log r_{i,t}\right)
=\left(\prod_{t\in a_{i,k}}r_{i,t}\right)^{1/n_{i,k}}.
```

The derivative of the exponential supplies $s_{i,k}$; the old log-probability has zero derivative. For $T_i$ nonempty turns this yields

```math
\nabla_\theta s_{i,k}=\frac{s_{i,k}}{n_{i,k}}\sum_{t\in a_{i,k}}\nabla_\theta\log\pi_\theta(z_{i,t}\mid z_{i,\lt t}),
\qquad
\hat{J}_{\mathrm{GSPO}}=\frac{\sum_{i,k} f(s_{i,k},\hat{A}_i)}{\sum_i T_i}.
```

Ratios 2 and 0.5 give $s=1$: a turn can escape clipping even if both tokens individually lie outside the interval. The geometric mean is length-normalized, not the joint likelihood ratio. The factor $1/n_{i,k}$ explains the equal turn weights in the table.

### From a token coefficient to a task share

Let $N=\sum_i N_i$ and $U=\sum_i T_i$. At ratio one, a token in turn $k$ receives coefficient $\hat{A}_ i/N$ under DAPO. Under turn GSPO, the outer average contributes $1/U$ and the derivative of the mean log ratio contributes $1/n_{i,k}$. Summing the absolute coefficients over a turn therefore gives

```math
M_{i,k}^{\mathrm{tok}}=\frac{n_{i,k}|\hat A_i|}{N},
\qquad
M_{i,k}^{\mathrm{turn}}=\frac{|\hat A_i|}{U}.
```

For task $d$, collect its retained trajectories in $I_d$. Sum over their turns, then divide by the corresponding mass for the whole batch. The common denominators cancel:

```math
S_d^{\mathrm{tok}}=
\frac{\sum_{i\in I_d} N_i|\hat A_i|}{\sum_i N_i|\hat A_i|},
\qquad
S_d^{\mathrm{turn}}=
\frac{\sum_{i\in I_d} T_i|\hat A_i|}{\sum_i T_i|\hat A_i|}.
```

These shares require positive total mass. Taking absolute values first prevents opposing advantages from canceling in the audit. With equal absolute advantages, two tasks contributing 900 and 100 tokens but ten turns each receive shares of 90% and 10% by token, or 50% each by turn. More turns still buy a larger share. With turn-dependent credit, sum the turn masses directly using each turn's own advantage.

### The value of a query

For undiscounted terminal reward, condition on the next reply:

```math
Q^\pi(h,a)=\sum_o P_{\mathcal{E}}(o\mid h,a)V^\pi(h,a,o).
```

A policy that ignores the diagnostic cannot benefit from asking. Improve the continuation policy and the same query can outrank a direct guess. Branches finished by a stronger teacher estimate a different continuation value. Neither a different clip unit nor a longer log resolves this distinction.

## 4. From Math to Code & Engineering Details

The following diagnostic reproduces the table without implementing either clipped loss. Each row is one nonempty turn, padded to eight positions. The variable `delta` represents new minus fixed old log probability. Differentiating at zero recovers **ascent** coefficients.

```python
length = torch.tensor([2, 8, 2])
mask = torch.arange(8)[None, :] < length[:, None]
adv = torch.tensor([0.5, 0.5, -0.5]).detach()
delta = torch.zeros(3, 8, requires_grad=True)
token_gain = (delta.exp() * adv[:, None])[mask].mean()
mean_log = (delta * mask).sum(1) / mask.sum(1)
turn_gain = (mean_log.exp() * adv).mean()
for gain in (token_gain, turn_gain):
    coef, = torch.autograd.grad(gain, delta)
    print(coef.sum(1))               # signed mass per turn
```

For a minimized loss the signs reverse. In a real batch, identify a turn by both trajectory and turn ID. Remove infrastructure faults before centering, but keep a failed attempt that exhausted its budget. Removing it would change the advantage of every other attempt in its group.

**Turn-level discounting** multiplies terminal credit by $\gamma_{\mathrm{turn}}^{T_i-k}$ for consecutive one-based turns. At 0.8 the first of six turns retains $0.8^5\approx0.328$. This imposes a preference for recent decisions even when the first query supplied the decisive evidence.

## 5. Hands-On Exercises & Self-Check

### Exercises 34 and 35: Follow the weights

[34_agentic_objectives.py](../../../exercises/34_agentic_objectives.py) · [Tests](../../../tests/test_34_agentic_objectives.py) · [Reference](../../../reference/34_agentic_objectives.py)

[35_agentic_diagnostics.py](../../../exercises/35_agentic_diagnostics.py) · [Tests](../../../tests/test_35_agentic_diagnostics.py) · [Reference](../../../reference/35_agentic_diagnostics.py)

**34c `group_trajectories(batch, group_size, faults)`.** First reshape the `B*G` prompt-major rows from 31b. Require `G >= 2` and complete groups. Return a dictionary with `input_ids`, `attention_mask`, `action_mask` and `turn_ids` of shape `[B,G,L]`. Sum only rewards selected by `turn_mask` for `outcomes`; both outcomes and Boolean `faults` have shape `[B,G]`. Retain fault rows for audit using explicit `[B*G]` environment flags. **Truncation is not a fault criterion. Do not add the continuation from 32 to these outcomes.**

**34a `turn_gspo_loss`.** New and old log probabilities, Boolean action masks and turn IDs are `[B,T]`. Mask before indexing the supplied `[B,K]` advantages by row and turn. Credit need not be constant across turns. Skip empty turns, compute `exp(mean(new - old))` per turn, clip once symmetrically with `clip_eps` and return the negative mean gain over nonempty turns.

**34b `mt_dapo_loss`.** Use `[B,G,T]` inputs and `[B,G]` outcomes and fault flags. Per prompt, exclude faults (possibly NaN) before centering, keep ordinary budget failures and skip constant groups. Ignore observations (turn -1). Find the last action turn separately for each valid trajectory. Discount centered credit by `gamma ** (last_turn - turn)`. Clip token ratios `exp(new - old)` asymmetrically with `eps_low` and `eps_high` and return negative mean gain over active action tokens. Both losses return differentiable zero if empty; only `new` gets gradients.

**35a `token_coefficients`.** Given `[B,T]` masks and turn IDs and `[B]` episode credit, return detached DAPO then GSPO **ascent** coefficients `[B,T]` at ratio one, not loss derivatives. Compare $\hat{A}_ {i}/\sum_j N_j$ with $\hat{A}_ {i}/(n_{i,k}\sum_j T_j)$ on actions. Count distinct turns per row, ignoring gaps and keeping equal IDs on different rows separate. Zero observations and all-empty batches.

**35b `task_shares`.** Take absolute values of `[B,T]` coefficients before summing by `task_ids [B]` and normalizing to `[num_tasks]`. Zero absent tasks and zero-total batches. These are scalar shares before network Jacobians, not parameter gradient norms.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 34
POSTTRAINLAB_TARGET=exercises bash run-test 35
```

### Self-Check

**Check 1.** In the opening example, what changes if the tool log doubles but all action scores and rewards stay fixed?

<details>
<summary>Show answer</summary>

Neither weight changes: still 12 action tokens and three nonempty turns. Context costs change. In a real replay a longer log may also change action probabilities.

</details>

**Check 2.** Why can equal turn weights still penalize a correct query in a failed episode?

<details>
<summary>Show answer</summary>

Equal weighting changes total coefficient mass per turn, not the sign of episode credit. A later failed edit still sends negative credit to the good query.

</details>

**Check 3.** 34c returns `[1,0,NaN]` for a prompt. The second run exhausted its budget. Only the third is marked faulty. What mean does 34b use?

<details>
<summary>Show answer</summary>

Remove the third row first and keep the budget failure. The mean is 0.5. Dropping the second row too would leave a constant singleton and lose the entire prompt.

</details>

## 6. Summary & Further Reading

- Fix groups and credit before comparing clipping and reduction.
- Equal turns remove within-turn length bias without locating pivotal actions.
- Audit task shares with absolute coefficients after filtering, not prompt counts.

Chapter 23 studies a different comparison: how returns change when alternative actions follow the same history.

[DAPO](https://arxiv.org/abs/2503.14476) · [GSPO](https://arxiv.org/abs/2507.18071) · [GiGPO](https://arxiv.org/abs/2505.10978) · [ALGORITHMS.md](../../../ALGORITHMS.md)

---

[Previous · 21](ch21_agentic_coldstart.md) · [Tutorial Index](../README.md) · [Next · 23](ch23_agentic_tree_gigpo.md)
