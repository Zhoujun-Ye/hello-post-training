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

## 1. Motivation & Core Intuition

For the same error report, answer A identifies the cause and gives a minimal fix. Answer B suggests reinstalling everything. You have the reviewer’s choice but no test you can run on new answers.

A reviewer chooses A over B for one prompt. A conventional RLHF pipeline could fit a scorer and then generate new answers to optimize its score. Direct Preference Optimization (DPO) asks instead: **how much has the policy improved the winner’s odds relative to the reference?** Updates need neither a separate reward model nor online rollouts.

Nothing in the label says that A deserves eight points out of ten. A reviewer might dislike both answers and still find A more useful. Conversely, the reference model might already be very reluctant to suggest a reinstall. Finding that A is more likely than B would then tell us little about what training changed. We need two comparisons: how strongly the policy favors A over B, and how much that preference has shifted from the reference.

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

There are three different probabilities here. In free generation the winner has probability 0.15. Conditional on generating one of these two exact strings, its share is $0.15/(0.15+0.025)=6/7$. The preference model predicts a reviewer choice probability of 3/4 because it also accounts for the original odds of two to one. Where does that extra division come from?

## 3. Mathematical Formulation & Algorithm

### The optimal policy under KL regularization

Suppose for a moment that we know the reward of every answer. Maximizing expected reward alone would allow the policy to put all its mass on a single best answer. Charging for departures from the reference changes the problem to

```math
\max_\pi\ \sum_y\pi(y\mid x)
\left[r(x,y)-\beta\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}\right].
```

The terms in brackets are in the same units. An extra $\beta\log 2$ in reward could pay for a doubling of the probability relative to the reference. This suggests exponentiating reward to obtain a multiplier on probability.

Fix $x$ and abbreviate $q=\pi_{\mathrm{ref}}(\cdot\mid x)$. Restrict policies to its support, take $\beta\gt 0$, and assume finite rewards and a finite partition function. Define

```math
Z(x)=\sum_y q(y)e^{r(x,y)/\beta},\qquad
\pi^{\star}(y\mid x)=\frac{q(y)e^{r(x,y)/\beta}}{Z(x)}.
```

The denominator sums the reweighted probabilities, so the candidate has total mass one. To verify optimality, work with one answer at a time. Write the reward as $\beta\log e^{r/\beta}$ and combine logarithms:

```math
\begin{aligned}
r-\beta\log\frac{\pi(y)}{q(y)}
&=-\beta\log\frac{\pi(y)}{q(y)e^{r/\beta}}\\
&=-\beta\log\frac{\pi(y)}{Z(x)\pi^{\star}(y\mid x)}\\
&=\beta\log Z(x)-\beta\log\frac{\pi(y)}{\pi^{\star}(y\mid x)}.
\end{aligned}
```

The second line substitutes the definition of the candidate policy to replace the denominator with $Z(x)\pi^{\star}$. The third separates out the part independent of the answer. Averaging under $\pi$ leaves that constant unchanged and turns the remaining log-ratio into a KL divergence:

```math
\mathbb{E}_{\pi}[r]-\beta D_{\mathrm{KL}}(\pi \parallel q)
=-\beta\mathbb{E}_{\pi}\log\frac{\pi(y)}{q(y)e^{r(x,y)/\beta}}
=\beta\log Z(x)-\beta D_{\mathrm{KL}}(\pi \parallel \pi^{\star}).
```

Apply $-\log u\ge 1-u$ with $u=\pi^{\star}/\pi$ wherever $\pi\gt 0$. The divergence is at least $1-\sum_{y:\pi(y)\gt 0}\pi^{\star}(y)\ge0$, with equality only for identical distributions. This gives a unique Gibbs policy per prompt. Inverting it leaves a prompt-specific offset:

```math
\frac{\pi^{\star}(y\mid x)}{q(y)}
=\frac{e^{r(x,y)/\beta}}{Z(x)}
\quad\Longrightarrow\quad
\log\frac{\pi^{\star}(y\mid x)}{q(y)}
=\frac{r(x,y)}{\beta}-\log Z(x).
```

Move the normalizer to the other side and multiply by $\beta$ to express reward in terms of the optimal policy and the reference:

```math
r(x,y)=\beta\log\frac{\pi^{\star}(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).
```

### Preference likelihood for a shared prompt

The Bradley–Terry model assumes $P(y_w\succ y_l\mid x)=\sigma(r_w-r_l)$ with $\sigma(z)=1/(1+e^{-z})$. Only the reward difference enters. Substitute the recovered reward for the winner and the loser, keeping both normalizers visible:

```math
\begin{aligned}
r_w-r_l
&=\left[\beta\log\frac{\pi^{\star}(y_w\mid x)}{q(y_w)}+\beta\log Z(x)\right]\\
&\quad-\left[\beta\log\frac{\pi^{\star}(y_l\mid x)}{q(y_l)}+\beta\log Z(x)\right]\\
&=\beta\log\frac{\pi^{\star}(y_w\mid x)/\pi^{\star}(y_l\mid x)}
{q(y_w)/q(y_l)}.
\end{aligned}
```

Both copies of $Z(x)$ belong to the very same prompt. They cancel without ever being evaluated. This is the division of six by two in the example. Pairing a winner from a different prompt with this loser would leave two generally different normalizers, even if the reviewers used the same rubric.

No neural network has been fitted yet. Now use $\pi_\theta$ to represent the candidate policy we hope to fit. Expand the sequence probabilities autoregressively and take logs. This gives a relative score per response and then a margin per pair:

```math
u_\theta(y)=\sum_{t=1}^{|y|}\log\frac{\pi_\theta(y_t\mid x,y_{\lt t})}{\pi_{\mathrm{ref}}(y_t\mid x,y_{\lt t})},
\qquad \Delta_\theta=\beta(u_\theta(y_w)-u_\theta(y_l)).
```

Each recorded pair lists the winner first. The model assigns probability $\sigma(\Delta_\theta)$ to that observed choice. Maximizing the likelihood of the observations is equivalent to minimizing their mean negative log-likelihood:

```math
\mathcal{L}_{\mathrm{DPO}}=-\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}_{\mathrm{pref}}}
[\log\sigma(\Delta_\theta)].
```

Sum rather than average because autoregressive sequence probabilities multiply. Averaging puts answers of different lengths on different scales.

### How the margin weights the gradient

```math
\frac{d}{dz}[-\log\sigma(z)]
=-\frac{\sigma'(z)}{\sigma(z)}
=-\frac{\sigma(z)(1-\sigma(z))}{\sigma(z)}
=-(1-\sigma(z)).
```

The magnitude of this derivative is just the probability the comparison model assigns to the other choice. We still need the derivative of the margin with respect to the policy parameters.

The calculation used $\sigma'=\sigma(1-\sigma)$. With $1-\sigma(z)=\sigma(-z)$ this gives $(-\log\sigma(z))'=-\sigma(-z)$. Write $g_y=\nabla_\theta\log\pi_\theta(y\mid x)$. Since the reference stays fixed, differentiating each relative score leaves only the policy score:

```math
\nabla_\theta u_\theta(y)=g_y,\qquad
\nabla_\theta\Delta_\theta=\beta(g_{y_w}-g_{y_l}).
```

Multiply the two factors by the chain rule and average over the fixed offline dataset to obtain

```math
\nabla_\theta\mathcal{L}_{\mathrm{DPO}}
=-\beta\mathbb{E}[\sigma(-\Delta_\theta)(g_{y_w}-g_{y_l})].
```

Pairs ranked worse than the reference receive weight above one half; large positive margins get almost none. The example’s weight falls from 0.5 to 0.25. Winner-only SFT has neither the rejected gradient nor this measure of pair difficulty.

One other cancellation is useful in practice. If the responses start with the same sentence, both the prefixes and tokens match up to the fork. The corresponding score terms cancel exactly. The same word may reappear on both sides later, but now the prefixes differ and its terms generally do not cancel. The pair supplies direct evidence about choices where the paths differ.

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

Fix a prompt $x$. Draw a point for every possible response and an edge for each observed comparison. Suppose the only edges are A versus B and C versus D. Let the probabilities of the four responses be 0.4, 0.2, 0.3 and 0.1. Double the first two and divide all four by 1.6 to restore normalization.

The combined mass of A and B rises from 0.6 to 0.75. Yet A still leads B by two to one and C still leads D by three to one. Neither edge’s likelihood changes. Adding a constant to $u_\theta$ within a connected component preserves every difference there. An unrestricted policy has one such constant for each of $K$ components. Normalization removes just one, leaving $K-1$ degrees of freedom. A hundred more A–B comparisons cannot substitute for one B–C comparison.

| Update | Responses used in training | Direct signal |
|---|---|---|
| Winner-only SFT | Recorded winner | Log-probability of supervised targets |
| Reward model + PPO | New policy rollouts | Advantages from scores and value estimates |
| DPO | Both recorded answers to one prompt | Pair margin relative to the reference |

## 4. From Math to Code & Engineering Details

Factor the example into conditional token probabilities. The winner takes two steps, $0.5\cdot0.3=0.15$, and the loser three, $0.5\cdot0.5\cdot0.1=0.025$. Assume target probabilities have already been gathered. The trailing one is padding. We can isolate the calculation from token scores to predicted preference:

```python
import torch

probs = torch.tensor([[[.5, .3, 1.], [.5, .5, .1]]])
token = probs.log().requires_grad_()              # [B, 2, T]
length = torch.tensor([[2, 3]])
valid = torch.arange(3) < length[..., None]
ref = torch.tensor([[.20, .10]]).log().detach()   # [B, 2]
seq = token.masked_fill(~valid, 0).sum(-1)
relative = seq - ref
margin = relative[:, 0] - relative[:, 1]          # beta = 1
prediction = margin.sigmoid()
loss = torch.nn.functional.softplus(-margin).sum() / margin.numel()
grad, = torch.autograd.grad(loss, token)
torch.testing.assert_close(prediction, torch.tensor([.75]))
```

Read `grad` as annotations on the score table. The winner gets `[-.25, -.25, 0]` and the loser `[.25, .25, .25]`. Every valid position enters its sequence sum in full. The final average counts preference pairs, not the five tokens. These cells are independent leaves here. In a language model their contributions must still be combined through shared parameters.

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

Choosing A tells us how a reviewer ranks two answers to one prompt. DPO makes use of exactly that information: the intractable normalizer is shared, so subtracting implicit rewards leaves only the two sequence scores relative to the reference. For the same reason it pays to monitor both the preference margin and the winner’s absolute probability. In our example the margin improved while the probability fell from 0.20 to 0.15.

With automated tests but no preference labels, can one attempt serve as a comparison for another? Chapter 09 introduces GRPO.

Compare the preference likelihood in DPO with the reward-model training step in InstructGPT. Both must explain the same binary choice. Which parameters represent the reward difference in each case?

[DPO](https://arxiv.org/abs/2305.18290) · [InstructGPT](https://arxiv.org/abs/2203.02155) · [Algorithm Index](../../../ALGORITHMS.md)

---

[Previous: 07](ch07_ppo.md) · [Tutorial Index](../README.md) · [Next: 09](ch09_grpo.md)
