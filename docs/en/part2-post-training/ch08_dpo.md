[简体中文](../../zh/part2-post-training/ch08_dpo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 08 · DPO: Learning from Pairs

> [!NOTE]
> **Core Question**: How can a labeled pair update the policy without a new rollout?
>
> **Learning Goals**: Derive the preference margin, interpret pair weights and cache reference scores correctly.
>
> **Prerequisites & Exercises**: Chapters 06 and 07; Exercises 13 and 14.
>
> **Est. Time**: 30 minutes.

## 1. Why This Matters: A Concrete Scenario

For the same error report, answer A identifies the cause and gives a minimal fix. Answer B suggests reinstalling everything. You have the reviewer’s choice but no test you can run on new answers.

A reviewer chooses A over B for one prompt. A conventional RLHF pipeline could fit a scorer and then generate new answers to optimize its score. Direct Preference Optimization (DPO) asks instead: **how much has the policy improved the winner’s odds relative to the reference?** Updates need neither a separate reward model nor online rollouts.

## 2. Visual Intuition & Worked Example

![Figure 06: RLHF fits a reward model while DPO compares relative scores directly](../../../assets/figures/fig06_dpo_vs_rlhf.svg)

Follow the lower path. Compare policy and reference on each answer, then subtract across answers. The figure includes $\beta$ in the implicit reward; below we factor it out of the difference.

Suppose the reference assigns the winner and loser probabilities 0.20 and 0.10. After an update both fall, to 0.15 and 0.025. Other answers absorb the remaining mass. Set $\beta=1$:

```text
                 winner / loser     relative odds     predicted preference
reference        .20 / .10 = 2       2 / 2 = 1         1 / (1+1) = .50
policy           .15 / .025 = 6      6 / 2 = 3         3 / (1+3) = .75
```

Loss falls from $-\log 0.5$ to $-\log 0.75$. The winner is harder to sample, yet the preference prediction improves. The 0.75 belongs to the comparison model, not the probability of generating the winner.

## 3. Core Math & Algorithm Breakdown

### Step 1: Express reward through the policy

Fix $x$ and abbreviate $q=\pi_{\mathrm{ref}}(\cdot\mid x)$. Restrict policies to its support, take $\beta\gt 0$, and assume finite rewards and a finite partition function. Define

```math
Z(x)=\sum_y q(y)e^{r(x,y)/\beta},\qquad
\pi^{\star}(y\mid x)=\frac{q(y)e^{r(x,y)/\beta}}{Z(x)}.
```

This normalizes by construction. Why is it the unique optimum? Move reward inside the logarithm, then substitute $Z(x)\pi^{\star}$ in the denominator:

```math
\mathbb{E}_{\pi}[r]-\beta D_{\mathrm{KL}}(\pi \parallel q)
=-\beta\mathbb{E}_{\pi}\log\frac{\pi(y)}{q(y)e^{r(x,y)/\beta}}
=\beta\log Z(x)-\beta D_{\mathrm{KL}}(\pi \parallel \pi^{\star}).
```

Apply $-\log u\ge 1-u$ with $u=\pi^{\star}/\pi$ wherever $\pi\gt 0$. The divergence is at least $1-\sum_{y:\pi(y)\gt 0}\pi^{\star}(y)\ge0$, with equality only for identical distributions. This gives a unique Gibbs policy per prompt. Inverting it leaves a prompt-specific offset:

```math
r(x,y)=\beta\log\frac{\pi^{\star}(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).
```

### Step 2: Why not enumerate completions?

Bradley-Terry assumes $P(y_w\succ y_l\mid x)=\sigma(r_w-r_l)$ with $\sigma(z)=1/(1+e^{-z})$. Both answers share $x$, so the offsets cancel. Parameterize the candidate optimal policy by $\pi_\theta$ and write

```math
u_\theta(y)=\sum_{t=1}^{|y|}\log\frac{\pi_\theta(y_t\mid x,y_{\lt t})}{\pi_{\mathrm{ref}}(y_t\mid x,y_{\lt t})},
\qquad \Delta_\theta=\beta(u_\theta(y_w)-u_\theta(y_l)).
```

```math
\mathcal{L}_{\mathrm{DPO}}=-\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}_{\mathrm{pref}}}
[\log\sigma(\Delta_\theta)].
```

Sum rather than average because autoregressive sequence probabilities multiply. Averaging puts answers of different lengths on different scales.

### Step 3: Which pairs matter most?

Since $\sigma'=\sigma(1-\sigma)$, we have $(-\log\sigma(z))'=-\sigma(-z)$. The dataset and reference are fixed. With $g_y=\nabla_\theta\log\pi_\theta(y\mid x)$,

```math
\nabla_\theta\mathcal{L}_{\mathrm{DPO}}
=-\beta\mathbb{E}[\sigma(-\Delta_\theta)(g_{y_w}-g_{y_l})].
```

Pairs ranked worse than the reference receive weight above one half; large positive margins get almost none. The example’s weight falls from 0.5 to 0.25. Winner-only SFT has neither the rejected gradient nor this measure of pair difficulty.

```text
ref_scores = cache_reference_scores(reference, ids, mask)   # once, [B,2]

# Inside dpo_step: only the actor needs a forward pass.
tokens, targets = flatten_pairs(ids, mask)                 # [2B,L]
log_p = log_softmax(actor(tokens)[:, :-1].float(), dim=-1)
token_scores = gather_targets(log_p, tokens[:, 1:])
scores = sum_masked(token_scores, targets[:, 1:]).reshape(B, 2)
relative = scores - ref_scores.detach()
margin = beta * (relative[:, 0] - relative[:, 1])
loss = mean(softplus(-margin))
zero_grad(); backward(loss); step()
```

### What a comparison graph cannot tell us

Suppose the only comparisons are A versus B and C versus D. Double the first component’s probabilities and renormalize everything. Neither edge’s log difference changes. In general add a separate constant to $u_\theta$ per connected component. Normalization removes only one degree of freedom, leaving $K-1$ relative masses unidentified for an unrestricted policy with $K$ components. A hundred more A versus B labels cannot replace one B versus C comparison.

| Update | Responses used in training | Direct signal |
|---|---|---|
| Winner-only SFT | Recorded winner | Log-probability of supervised targets |
| Reward model + PPO | New policy rollouts | Advantages from scores and value estimates |
| DPO | Both recorded answers to one prompt | Pair margin relative to the reference |

## 4. Engineering Insights & Common Pitfalls

Start both scorers from identical weights. Identical inputs and masks should give zero relative margin and a loss near 0.693. After a policy update, swap the answers and their cache columns together: a nonzero margin should change sign. Swapping only the answers exposes a stale alignment.

> [!WARNING]
> Track both absolute log-probs. Shared parameters do not guarantee opposite movements, and generalization across components is not evidence from labels.

> [!NOTE]
> Static pairs miss new failure modes. Iterative DPO can refresh pairs but is not an on-policy gradient with a value baseline. Neither length normalization nor dropping the reference repairs labels confounded by verbosity.

## 5. Hands-On Exercises & Self-Check

- [13_dpo.py](../../../exercises/13_dpo.py) · [Tests](../../../tests/test_13_dpo.py) · [Reference](../../../reference/13_dpo.py)
  `dpo_loss`
- [14_dpo_step.py](../../../exercises/14_dpo_step.py) · [Tests](../../../tests/test_14_dpo_step.py) · [Reference](../../../reference/14_dpo_step.py)
  `cache_reference_scores`, `dpo_step`

### Implementation Checklist

**13 · From scores to loss.** Take four `[B]` sequence scores. Compute chosen minus rejected for each model. Subtract the reference margin from the policy margin, then scale by `beta`. Average stable `-logsigmoid` values without label smoothing. Stay finite for large finite margins and differentiate only the two policy inputs.

**14 · Cache first, then update.** Implement both functions independently with dropout off. `ids` and boolean `mask` are `[B,2,L]`, chosen first and rejected second. Each row starts with an unscored prompt and has a nonempty response. In both passes position i predicts i+1. **Sum** log-probabilities of shifted response targets only, ignoring padding. Compute probabilities, scores and losses in FP32 even for half-precision outputs.

1. `cache_reference_scores(reference, ids, mask)` scores once in a batch under `no_grad`. Return detached FP32 `[B,2]` sums. Shuffle the cache with the pairs. Recompute if reference weights, tokenization or masks change.
2. `dpo_step(actor, optimizer, ids, mask, *, ref_scores, beta=.1)` requires the frozen cache via keyword `ref_scores`, not a reference model. Teacher-force the recorded pairs in a batched forward without generation. Use the objective from 13, clear gradients before backward and update only the actor once. Return the detached scalar pre-step loss.

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 13
bash run-test 14
```

### Self-Check

1. When policy and reference coincide, why is loss $\log 2$ but the gradient not necessarily zero?

<details>
<summary>Show answer</summary>

At equality the margin is zero and the predicted preference is 0.5. The loss derivative in the margin is still $-0.5$. The reference is frozen and the two policy score gradients need not cancel.

</details>

2. Which step breaks if the two answers come from different prompts?

<details>
<summary>Show answer</summary>

Step 2 can no longer cancel $\beta\log Z(x)$. Different prompts need not share a partition function, so the relative scores alone do not determine the reward gap.

</details>

## 6. Summary & Further Reading

- Same-prompt comparisons cancel the prompt-specific offset.
- Better preference prediction does not guarantee a higher winning response probability.
- Keep both cached sequence log-probability sums aligned with the pair.

With automated tests but no preference labels, can one attempt serve as a comparison for another? Chapter 09 introduces GRPO.

**Further reading**

[DPO](https://arxiv.org/abs/2305.18290) · [InstructGPT](https://arxiv.org/abs/2203.02155) · [Algorithm Index](../../../ALGORITHMS.md)

---

[Previous: 07](ch07_ppo.md) · [Tutorial Index](../README.md) · [Next: 09](ch09_grpo.md)
