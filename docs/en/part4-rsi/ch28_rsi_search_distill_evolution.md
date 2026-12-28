[简体中文](../../zh/part4-rsi/ch28_rsi_search_distill_evolution.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README_EN.md)

# Chapter 28 · Search, Distillation, and Self-Evolution

> [!NOTE]
> **Core Question**: How do you teach a one-shot student with an eight-try solver?
>
> **Learning Goals**: Derive the verified target, bound projection error and implement one round of filtered SFT.
>
> **Prerequisites & Exercises**: Chapters 6, 13 and 27; Exercise 38.
>
> **Est. Time**: 60 minutes.

## 1. Motivation & Core Intuition

A coding assistant can test eight candidate patches during training but must propose a single patch at deployment. Three candidates pass, two of them identical. Keeping both copies estimates how often that solution occurs among successful draws. Deduplicating instead gives each distinct observed solution equal weight.

Expert Iteration separates two sources of performance: search changes the distribution of decisions, and fitting determines how closely a single policy can reproduce that distribution. The probability that search finds a repair measures the first process. Only a fresh, unaided attempt measures the student's success.

## 2. Visual Intuition & Worked Example

![Figure 13: Sample multiple answers, distill accepted sequences and assess one unaided attempt](../../../assets/figures/fig13_rsi_search_distill.svg)

Figure 13 distinguishes the probability that a prompt supplies any training data from the frequencies of solutions conditional on acceptance. The curves illustrate possible learning outcomes, not measurements of the student.

Suppose three answers A, B, C have probabilities $(0.6,0.3,0.1)$ and only B and C pass. One draw succeeds with probability 0.4. Four independent draws find at least one success with probability $1-0.6^4=0.8704$. But the **first passing answer**, conditional on success, is B 75% of the time and C 25%, not 50:50.

| Quantity | In this example | Denominator |
|---|---|---|
| Base success | 0.4 | All single draws |
| Expected coverage | 0.8704 | All groups of four |
| Verified target reward | 1 | Accepted draws only |
| Student success | Unknown | Fresh single draws after fitting |

**From first pass to all passes.** Exercise 38 does not stop at the first pass. Suppose the four draws are A, B, B, C. Replay B, B, C. B accounts for 2/3 of this prompt’s examples. The 75% is a population probability conditional on acceptance, not a quota for each batch. Given the number of passes, each passing draw follows the same conditional law.

Here $N$ caps attempts. In the exercise interface, `k` counts attempts and `N` counts prompts before the split.

## 3. Mathematical Formulation & Algorithm

### 1. Search-Verify-Distill: construct the teacher

Fix $x$, abbreviate the old policy by $\pi$, let $R$ be binary and $p=\sum_y\pi(y)R(y)\gt 0$. For a passing $y$ to be the first success on draw $j+1$, the first $j$ independent draws must fail, and the next must equal that particular answer. The events for different positions are disjoint. Summing the geometric series gives

```math
\mathbb{P}(\text{first pass is }y)=\pi(y)\sum_{j=0}^{N-1}(1-p)^j
=\pi(y)\frac{1-(1-p)^N}{p}.
```

Divide by the probability of any success. The cap disappears from the conditional law, **not** from which prompts reach training:

```math
T_{\mathrm{RS}}(y\mid x)=\frac{\pi(y\mid x)\mathbf{1}[R(x,y)=1]}{p(x)},\qquad
\mu_{\mathrm{solved}}(x)\propto\mu(x)[1-(1-p(x))^N].
```

When $p=0$, rejection sampling supplies no target. For analysis only, extend the teacher to these prompts by retaining the old policy. On the remaining prompts $R^2=R$, so substituting the teacher into the expected reward gives $\sum_y\pi(y)R(y)^2/p$, which reduces to $p/p=1$. The ideal gain is therefore $\mathbb{E}_ \mu[(1-p)\mathbf{1}[p\gt 0]]$.

This gain assumes access to the conditional teacher wherever $p$ is positive. A budget of four with a single-draw success rate of 0.001 covers only about 0.4% of such prompts. In particular, coverage minus base success is a finite-search improvement, not the ideal teacher gain.

For graded rewards, a soft alternative is the Gibbs tilt. Here $\beta$ is **inverse temperature**:

```math
T_\beta(y)=\frac{\pi(y)e^{\beta R(y)}}{Z(\beta)},\qquad
Z(\beta)=\sum_y\pi(y)e^{\beta R(y)}.
```

At zero we recover $\pi$. For binary rewards the passing mass is $pe^\beta/(1-p+pe^\beta)$, so for $p\gt 0$ we recover rejection sampling as $\beta$ tends to infinity. To see why reward improves, differentiate the normalizer twice:

```math
\mathbb{E}_{T_\beta}R=\frac{Z'}{Z},\qquad
\frac{d}{d\beta}\frac{Z'}{Z}=\frac{Z''}{Z}-\left(\frac{Z'}{Z}\right)^2
=\mathrm{Var}_{T_\beta}(R)\ge 0.
```

Averaging $\log(T_\beta/\pi)=\beta R-\log Z$ under the tilted distribution gives the forward KL. Averaging the same expression under the original policy gives the negative reverse KL. Subtraction cancels the log normalizer. For $\beta\gt 0$,

```math
\mathbb{E}_{T_\beta}R-\mathbb{E}_{\pi} R
=\frac{D_{\mathrm{KL}}(T_\beta \parallel \pi)+D_{\mathrm{KL}}(\pi \parallel T_\beta)}{\beta}
\ge\frac{D_{\mathrm{KL}}(T_\beta \parallel \pi)}{\beta}.
```

This is about the reward used for search. Best-of-N and tree search also change the target but need not follow this Gibbs law.

### 2. Distillation: account for projection error

Freeze the search teacher $T$. Project onto the policy class $\Pi$ by minimizing over $q\in\Pi$:

```math
\mathbb{E}_{\mu} D_{\mathrm{KL}}(T \parallel q)
=\mathbb{E}_{\mu}\sum_y T(y\mid x)\log T(y\mid x)
-\mathbb{E}_{\mu,T}\log q(y\mid x).
```

The first term is negative teacher entropy, constant in $q$. Hence maximum likelihood on verified samples approximates forward-KL projection (RFT). OPD instead queries a teacher along student prefixes; online RLVR can use fresh failures as well as successes. STaR can rationalize failed attempts given the correct answer; Exercise 38 does not.

The projection uses the log probability of an **entire sequence**, a sum over tokens. Exercise 38 divides each sum by its own response length and averages only over solved prompts. Both choices affect the distribution of training weight. The following guarantee concerns the resulting student's actual sequence distribution, regardless of how it was fitted.

How much reward can the fitted student lose? For $0\le R\le1$, subtract $1/2$ because $\sum_y(T-q)=0$. Then use Pinsker's inequality:

```math
\left|\sum_y(R-1/2)(T-q)\right|
\le\frac{1}{2}\sum_y|T-q|
=D_{\mathrm{TV}}(T,q)\le\sqrt{D_{\mathrm{KL}}(T \parallel q)/2}.
```

Use natural logarithms and the **same** prompt law $\mu$ throughout. Write $\varepsilon=\mathbb{E}_ {\mu} D_{\mathrm{KL}}(T \parallel q)$ and $J(q)=\mathbb{E}_ {\mu,q}R$. The absolute value of the average gap cannot exceed the average absolute gap. The pointwise bound above and Jensen's inequality for the concave square root then give

```math
\begin{aligned}
|J(T)-J(q)|
&\le \mathbb E_{x\sim\mu}\left|\mathbb E_{T(\cdot\mid x)} R-\mathbb E_{q(\cdot\mid x)} R\right|\\
&\le \mathbb E_{x\sim\mu}\sqrt{D_{\mathrm{KL}}(T(\cdot\mid x)\parallel q(\cdot\mid x))/2}
\le \sqrt{\varepsilon/2}.
\end{aligned}
```

Adding and subtracting the teacher score gives an exact decomposition. Only the last step replaces the signed projection loss by an upper bound:

```math
J(q)-J(\pi)=\underbrace{J(T)-J(\pi)}_{\Delta_{\mathrm{search}}}
-[J(T)-J(q)]\ge\Delta_{\mathrm{search}}-\sqrt{\varepsilon/2}.
```

A gap of 0.12 and residual KL of 0.02 nats guarantee at least 0.02 gain under these assumptions. A negative bound is inconclusive. Training cross-entropy is not residual KL, and neither a different grader nor a new task distribution inherits this guarantee.

For a binary verifier there is a sharper special case. Suppose the teacher passes with probability one on every prompt under evaluation. Let $a(x)$ be the student's passing probability and $q_+$ its conditional distribution over passing sequences. On the teacher's support, $q=a(x)q_+$. With finite KL, substitution gives

```math
D_{\mathrm{KL}}(T\parallel q)
=-\log a(x)+D_{\mathrm{KL}}(T\parallel q_+)
\ge -\log a(x).
```

Thus $a(x)$ is at least the exponential of the negative per-prompt KL. Averaging and using convexity of the exponential gives $J(q)\ge e^{-\varepsilon}$. The second KL measures disagreement **among passing answers**. It can be large even when the student always passes. This special case does not cover prompts on which the teacher can fail.

### 3. Curriculum, archive and policy improvements

In self-play, validate and deduplicate proposed tasks near $0\lt \hat{p}_ k(x)\lt 1$, search them, fit verified targets, then compare with a fixed-pool run. A measured zero in a small pilot is not proof of zero support. Keep old task families in validation.

In an AlphaEvolve-style archive, store triples $(c,s(c),d(c))$: program, measured fitness and niche descriptor. Sample diverse parents $B_t$ from $\mathcal{P}_ t$, propose edits from $\pi(\cdot\mid B_t)$, and admit only correct edits $\mathcal{V}_ t$. With stable scores and elitism in each niche:

```math
\mathcal{P}_{t+1}=\mathrm{Select}(\mathcal{P}_{t}\cup\mathcal{V}_{t}),\qquad
F_{t+1}^{\star}=\max\left(F_t^{\star},\max_{c\in\mathcal{V}_t}s(c)\right)\ge F_t^{\star}.
```

An empty valid set keeps the old best. Even frozen weights enjoy this guarantee. Training on successful parent-edit pairs is a separate intervention.

| Claim | Matched-budget test |
|---|---|
| Better archive | Same proposer, initial vs evolved parents |
| Better proposer | Reset both models to the same archive and hidden inputs |
| Better research loop | Compare validated stack improvements per total cost across generations against frozen training |

## 4. From Math to Code & Engineering Details

A response `[5, 0, 0]` can have mask `[True, True, False]`. The first zero ends the answer; the second is padding. Reconstructing validity with `ids != 0` silently discards the EOS training signal.

Let $S$ be the set of solved training prompts, $P_i$ the indices of passing draws for prompt $i$, and $L_{ij}$ the valid length of a passing response. For a nonempty solved set the empirical loss is

```math
\mathcal L=
-\frac{1}{|S|}\sum_{i\in S}
\frac{1}{|P_i|}\sum_{j\in P_i}
\frac{1}{L_{ij}}\sum_{t=1}^{L_{ij}}
\log q_\theta(y_{ijt}\mid x_i,y_{ij,\lt t}).
```

With two solved prompts contributing three passes and one pass, the first three sequences each receive weight 1/6, the fourth 1/2. Pooling all passes would give each 1/4. In the following audit, `owner` maps each accepted row to its prompt; `nll` contains only accepted rows from differentiable replay.

```python
# accepted: [B, k]; valid, nll: [number of passes, T]
counts = accepted.detach().sum(1)
solved = counts.gt(0)
if solved.any():
    length = valid.sum(1)
    row_weight = 1.0 / (solved.sum() * counts[owner])
    token_weight = row_weight[:, None] / length[:, None]
    weight = (token_weight * valid).detach()
    assert torch.allclose(weight.sum(), weight.new_tensor(1.0))
    loss = (nll[valid] * weight[valid]).sum()
```

Equal weight per solved prompt corrects multiplicity within this batch, not missing coverage. When no prompt is solved, skip replay and the optimizer step. The held-out split measures unaided performance before and after training; using it to select a checkpoint would change the evaluation protocol.

## 5. Hands-On Exercises & Self-Check

Primary exercise 38 · [38_search_distill.py](../../../exercises/38_search_distill.py) · [Tests](../../../tests/test_38_search_distill.py) · [Worked answer](../../../reference/38_search_distill.py)

### Exercise 38: from left padding to one update

```python
def sequence_distill_round(actor, optimizer, prompts, verify, generator, *, k, max_new_tokens,
                           attention_mask, train, heldout, evaluate):
    ...
```

1. **Split.** Integer `prompts` and boolean left-padding `attention_mask` have shape `[N,P]`. Each row needs a nonempty contiguous suffix of valid tokens. Boolean `train` and `heldout` masks of shape `[N]` must each select at least one row and never overlap. Let `B` count training prompts. Raise `ValueError` for invalid splits or nonpositive `k` or `T=max_new_tokens`.
2. **Measure first.** Clear gradients. Under `torch.no_grad()` call `evaluate(actor, heldout_prompts, heldout_mask)` for scalar unaided Pass@1, `before`. Use `prompts[heldout]` and `attention_mask[heldout]`. Never use evaluation scores for selection or training.
3. **Search training prompts only.** Follow [Exercise 04](../../../exercises/04_reinforce_step.py) under `no_grad` with dropout off. Repeat each prompt `k` times consecutively. At temperature 1 use FP32 probabilities and `torch.multinomial(probs, 1, generator=generator)` on unfinished rows only, in original order. Start with `prefill(ids, mask)`. Then use `decode(last_ids, mask, cache)` with only the newest token column and the full prefix mask. When rows drop out, first call `select_cache(cache, local_indices)` with indices local to the current cache. Keep the first EOS 0 valid, then pad with zeros and a false mask. Stop when all finish or after `T` tokens.
4. **Filter before replay.** Under `no_grad` call `verify(ids, mask)` once on the entire response batch. Require boolean `[B,k]` or raise `ValueError`. Select only accepted sequences and their corresponding prompts, keeping duplicates. Use one differentiable teacher-forced forward without caching or resampling. Concatenate prompt and response masks, slice to input width and pass as `attention_mask=`. Position `P-1+t` predicts zero-based response token `t`.
5. **Update.** Compute selected negative log probabilities in FP32. Average valid tokens within each response, then passes within each prompt, then solved prompts. Backpropagate and step once. If none pass, skip the gradient forward, backward and `optimizer.step()` and use scalar zero loss.
6. **Measure again.** Even if no update ran, repeat `evaluate` under `no_grad` on the same held-out inputs for `after`. Return this dictionary with every tensor detached.

| Keys | Shape | Meaning |
|---|---|---|
| `ids`, `mask` | `[B,k,T]` | Response IDs and boolean validity for every draw, excluding prompts |
| `accepted` | `[B,k]` | Boolean decisions per draw |
| `loss`, `coverage` | Scalar each | Pre-step three-level mean NLL; prompts with any pass divided by all `B` training prompts |
| `before`, `after` | Scalar each | Unaided held-out Pass@1 before and after the round |

**Check the reduction by hand.** Three training prompts yield 3, 1 and 0 passes. Keep all three for the first prompt even if identical. The four response weights are 1/6, 1/6, 1/6 and 1/2. With mean NLLs of 1, 1, 1 and 3, `loss` is 2 and `coverage` is 2/3. The third prompt counts only in the coverage denominator.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 38
POSTTRAINLAB_TARGET=reference bash run-test 38
```

### Self-check

1. Why does raising the cap change the mix of prompts but not B's conditional 75% share?

<details>
<summary>Show answer</summary>

B and C have odds of 3:1 on each independent draw. The same factor for earlier failures multiplies both and cancels on conditioning. Prompts differ in their base pass rates, so a higher cap also brings harder prompts into training.

</details>

2. If the archive improves but the new proposer ties the old one from identical parents, which gain is still unproven?

<details>
<summary>Show answer</summary>

The archive contains a better artifact. A tie after resetting the parents does not establish a better proposer, much less more productive training per unit cost.

</details>

## 6. Summary & Further Reading

- More independent attempts change which prompts survive, not the conditional answer mix for a fixed prompt.
- Projection error can consume the search gain. The bound requires the same reward and task distribution.
- Exercise 38 keeps duplicates and averages valid tokens, then passes per prompt, then solved prompts.

Chapter 29 examines how verifier errors change the distribution that the student learns.

**Further reading**

[Expert Iteration](https://arxiv.org/abs/1705.08439) · [RFT](https://arxiv.org/abs/2308.01825) · [STaR](https://arxiv.org/abs/2203.14465) · [AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/)

[Algorithm index](../../../ALGORITHMS.md)

---

[Previous: 27](ch27_rsi_rl_foundations.md) · [Tutorial Index](../README.md) · [Next: 29](ch29_rsi_grounding_limits.md)
