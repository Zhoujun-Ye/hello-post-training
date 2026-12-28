[简体中文](../../zh/part1-foundations/ch03_policy_gradient_baselines.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 03 · Policy Gradients: REINFORCE and Baselines

> [!NOTE]
> **Core Question**: How can a model learn from a pass or fail when the test has no derivative?<br>
> **Learning Goals**: Derive REINFORCE, distinguish unbiasedness from low variance and implement one rollout and update.<br>
> **Prerequisites & Exercises**: Chapters 01–02, chain rule and PyTorch autograd. Exercises 01–04.<br>
> **Est. Time**: 70 min

## 1. Motivation & Core Intuition

You wire the coding assistant to a test runner. One program passes; the other indexes past the end of an array. You turn the two scores into a tensor and call `backward()`. There is no path back to the model. Before rewriting the test runner, look up one more thing in the generation trace: how likely did the model think those tokens were?

A unit test returns a bit. There is no derivative through the test or through a sampled token ID. What **is** differentiable is the probability the model assigned to that answer. REINFORCE uses this fact to update a pretrained or SFT policy directly, without fitting a table of action values for the vocabulary.

Imagine a ledger with one row for every program the model could write. Each row records the probability of the program and the number of tests it passes. Changing a model parameter cannot make the same program pass another test. It can change how often we draw that row. Moving probability toward high-scoring rows raises the average. The computational problem is that we cannot possibly write out the ledger. We get to see only the rows we draw.

The central question is which number to multiply by each token's log-probability gradient. We'll derive three answers: the full return, Reward-to-Go, and a centered return. Their expectations can agree while individual updates look very different.

## 2. Visual Intuition & Worked Example

### The gradient for four equally likely actions

<img src="../../../assets/figures/fig02_policy_gradient_baseline.svg" width="100%" alt="Four equally likely actions earn 8, 9, 11 and 12. Subtracting 10 cuts total logit gradient variance from 76.25 to 1.25.">

Each draw in the figure produces one update. Imagine we can adjust the four logits independently. In the log-softmax, the first logit appears in the numerator only when we choose action 1. It appears in the normalizing denominator on every draw.

```math
\log\pi(a)=z_a-\log\sum_j e^{z_j},\qquad
\frac{\partial\log\pi(a)}{\partial z_1}
=\mathbf{1}\{a=1\}-\frac{e^{z_1}}{\sum_j e^{z_j}}.
```

1. Four equally likely actions have mean return $(8+9+11+12)/4=10$. Subtract that known constant to get weights $(-2,-1,1,2)$.
2. Watch just the first logit. The derivative of log probability with respect to it is $1-0.25=0.75$ when action 1 wins and $-0.25$ otherwise. The original mean update is $(8\cdot0.75-32\cdot0.25)/4=-0.5$.
3. After centering, the mean is $(-2\cdot0.75-2\cdot0.25)/4=-0.5$. Same direction, same size. The estimate no longer relies on large positive and negative contributions canceling across draws.

The figure reports **variance summed over the four logit gradient components**, not the variance of returns. Keep 76.25 and 1.25 in mind. We'll recover both when we derive the optimal baseline.

### A zero-variance estimate with binary rewards

Consider a one-token answer. The correct token has probability $p=0.8$ controlled by a single logit $z$ with $p=1/(1+\exp(-z))$. Differentiating the two log probabilities gives scores $1-p$ and $-p$.

On a success the derivative of the log-probability is $p'(z)/p=p(1-p)/p=1-p$. On a failure the probability inside the logarithm is $1-p$, giving $-p'(z)/(1-p)=-p$. Each row below describes one possible update. We multiply by the probability in the second column only when taking the expectation.

| Outcome | Probability | $R$ | $g$ (score) | $Rg$ | $(R-0.2)g$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pass | 0.8 | 1 | 0.2 | 0.2 | 0.16 |
| Fail | 0.2 | 0 | −0.8 | 0 | 0.16 |

Both weighted columns average to $0.16=p(1-p)$, the exact derivative of expected reward. But the last column gives it on **every draw**. Why is the best baseline here 0.2 when the average reward is 0.8? Keep the large magnitude of the failure score in mind.

## 3. Mathematical Formulation & Algorithm

### Differentiate the distribution

Number tokens from 1, let $s_t=(x,y_{\lt t})$, and use fixed rewards with no explicit parameter dependence. For a bounded completion length and $0\lt \gamma\le1$, maximize

```math
J(\theta)=\mathbb{E}_{x\sim\mathcal{D},\ y\sim\pi_\theta(\cdot\mid x)}[R(x,y)],
\qquad R(x,y)=\sum_{k=1}^T\gamma^{k-1}r_k.
```

Write the ledger as a sum for a single prompt. Since the reward column is fixed, only the probability column contributes a derivative. Multiply and divide each term of positive probability by that same probability:

```math
\begin{aligned}
\nabla_\theta J_x
&=\sum_y R(x,y)\nabla_\theta\pi_\theta(y\mid x)\\
&=\sum_y \pi_\theta(y\mid x) R(x,y)
\frac{\nabla_\theta\pi_\theta(y\mid x)}{\pi_\theta(y\mid x)}.
\end{aligned}
```

The probability out front is what makes the sum an expectation under the model itself. We can estimate it by sampling, without running tests on any program we did not draw.

For a positive likelihood, $\nabla_\theta f=f\nabla_\theta\log f$. At fixed $x$, apply this identity to each completion. The log turns the product from Chapter 01 into a sum of token scores $g_t=\nabla_\theta\log\pi_\theta(y_t\mid s_t)$:

```math
\nabla_\theta\sum_y\pi_\theta(y\mid x)R(x,y)
=\sum_y\pi_\theta(y\mid x)R(x,y)\sum_t g_t
=\mathbb{E}\left[\sum_t\sum_k\gamma^{k-1}g_t r_k\mid x\right].
```

There are two clocks in the last sum. Position $t$ identifies the probability we differentiate. Position $k$ identifies the reward paying for it. Picture a grid of pairs and cross out the cells where the decision came too late.

```math
(g_1+g_2)(r_1+\gamma r_2)
=\underbrace{g_1r_1+\gamma g_1r_2}_{t=1}
+\underbrace{g_2r_1+\gamma g_2r_2}_{t=2}.
```

Both terms in the second bracket adjust the probability of the second action. By the time we draw it, the first reward has already been paid. To drop that term we still owe a proof that its contribution averages to zero.

### Remove the past by causality

At a fixed prefix the mean score vanishes by normalization:

```math
\mathbb{E}[g_t\mid s_t]=\sum_{v\in\mathcal{V}}\pi_\theta(v\mid s_t)
\nabla_\theta\log\pi_\theta(v\mid s_t)
=\nabla_\theta\sum_v\pi_\theta(v\mid s_t)=0.
```

For $k\lt t$, sum over suffixes first: their conditional probabilities add to one. The prefix already determines $r_k$, so $\mathbb{E}[g_t r_k]=\mathbb{E}[r_k\mathbb{E}[g_t\mid s_t]]=0$. These products are noisy, not necessarily zero on one path. For the surviving terms split $\gamma^{k-1}=\gamma^{t-1}\gamma^{k-t}$.

```math
\sum_{k=t}^T\gamma^{k-1}g_t r_k
=g_t\gamma^{t-1}\sum_{k=t}^T\gamma^{k-t}r_k.
```

The inner sum restarts the clock at the current decision. The outer factor discounts that decision back to the start of the trajectory. Averaging over prompts gives the **token-level policy gradient theorem**:

```math
G_t=\sum_{k=t}^T\gamma^{k-t}r_k,\qquad
\nabla_\theta J=\mathbb{E}\left[\sum_{t=1}^T\gamma^{t-1}g_t G_t\right].
```

Try two tokens. Of the four products, causality removes only $g_2 r_1$ in expectation. That leaves $g_1(r_1+\gamma r_2)+\gamma g_2 r_2$. Notice the discount outside the second term.

For rewards $(2,4)$ and $\gamma=0.5$, the returns-to-go are $(4,4)$ but the gradient weights are $(4,2)$. With only a terminal reward and $\gamma=1$, every token gets the same outcome. Each still has its own score vector.

### Subtract an independent baseline

A prefix-only number satisfies $\mathbb{E}[g_t b(s_t)\mid s_t]=b(s_t)\mathbb{E}[g_t\mid s_t]=0$. Averaging over prefixes preserves zero. Hence replacing $G_t$ by $G_t-b(s_t)$ leaves the expected gradient unchanged. With $b=V^\pi$, conditioning on $(s_t,y_t)$ gives $Q^\pi(s_t,y_t)-V^\pi(s_t)=A^\pi(s_t,y_t)$ in expectation.

There are two averages here. Hold the prefix and the action fixed and average over the rest of the program to get $Q^\pi$. Allow the action to vary as well and average those branches under the policy to get $V^\pi$. After subtracting the latter, even a success may carry very little positive weight: success was already likely at this prefix.

For gradient ascent $\theta\gets\theta+\alpha\hat{g}$, minimize the following surrogate on fixed on-policy samples. Stop-gradient $\mathrm{sg}$ keeps the number but blocks its derivative. Set $b=0$ for plain REINFORCE.

```math
L=-\frac{1}{B}\sum_{i=1}^B\sum_{t=1}^{T_i}\gamma^{t-1}
\mathrm{sg}[G_{i,t}-b(s_{i,t})]\log\pi_\theta(y_{i,t}\mid s_{i,t}).
```

```text
repeat:
    prompts = sample(dataset, B)
    answers, mask = rollout_without_grad(policy, prompts)
    r = token_rewards(answers, mask)  # include terminal score
    for each response i:
        G = 0
        for t = last_valid(i) ... 1:
            G = r[i,t] + gamma * G
            weight[i,t] = gamma**(t-1) * (G - baseline(prefix[i,t]))
    logp = replay_with_grad(policy, prompts, answers)
    loss = -sum_valid(stop_gradient(weight) * logp, mask) / B
    zero_grad(); backward(loss); step()
```

This repairs the disconnected graph from the opening. Sampling chooses which tokens to score. Replay recomputes the log probabilities of those fixed tokens. Gradients flow through replay; the test runner supplies the weights.

### Which baseline minimizes variance?

At one state and one step, put $h=g(G-b)$ and $w=\Vert g\Vert_2^2$. The trace of the conditional covariance is $\mathbb{E}[\Vert h\Vert_2^2\mid s]-\Vert\mathbb{E}[h\mid s]\Vert_2^2$. Its second term is independent of $b$. Expand the first term as a quadratic in the baseline:

```math
\mathbb{E}[w(G-b)^2\mid s]
=\mathbb{E}[wG^2\mid s]-2b\,\mathbb{E}[wG\mid s]+b^2\mathbb{E}[w\mid s].
```

At this state every possible draw uses the same scalar $b$, so it can come outside the expectation. The first term is constant in the baseline. The other two determine the slope:

```math
\frac{d}{db}\mathbb{E}[w(G-b)^2\mid s]
=2b\mathbb{E}[w\mid s]-2\mathbb{E}[wG\mid s].
```

The curvature is $2\mathbb{E}[w\mid s]$. When positive, the unique minimizer and its gap from the value baseline are

```math
b^{\star}(s)=\frac{\mathbb{E}[wG\mid s]}{\mathbb{E}[w\mid s]},\qquad
b^{\star}(s)-V^\pi(s)=\frac{\mathrm{Cov}(w,G\mid s)}{\mathbb{E}[w\mid s]}.
```

**Check the figure.** In the four-action case every score has squared norm $0.75^2+3\cdot0.25^2=0.75$, so the optimal baseline is the mean, 10. The mean gradient is $(-0.5,-0.25,0.25,0.5)$ with squared norm 0.625. The second moment of the weights goes from 102.5 to 2.5. Substitution into the covariance trace gives $0.75\cdot102.5-0.625=76.25$ and $0.75\cdot2.5-0.625=1.25$.

In the binary example, $w=0.2^2$ on success and $w=0.8^2$ on failure. Failures account for one draw in five but four fifths of the denominator:

```math
\mathbb{E}[wG]=0.8(0.04)(1)+0.2(0.64)(0)=0.032,\qquad
\mathbb{E}[w]=0.032+0.128=0.16.
```

**Back to pass and fail.** In the binary example the ratio is $0.032/0.16=0.2$. Large failure gradients make errors on failures expensive. Computing individual gradient norms for an LLM is costly, so a learned prefix value is a practical alternative, not a universal variance optimum.

### Sharing information across responses

For $B\ge2$ independent draws from one prompt, hold the other responses fixed. Their leave-one-out (LOO) mean $\bar{R}_ {-i}$ is independent of draw $i$ given the prompt, so the score argument applies. The inclusive mean instead gives

```math
R_i-\bar{R}=R_i-\frac{R_i+(B-1)\bar{R}_{-i}}{B}
=\frac{B-1}{B}(R_i-\bar{R}_{-i}).
```

The expected sequence gradient shrinks by that same factor. For scores of 1 and 0 the centered rewards are $\pm0.5$ instead of $\pm1$. Another cheap option is a scalar EMA: use the old baseline first, **then** update $b\gets\beta b+(1-\beta)\bar{R}$ with $\beta$ typically 0.9 to 0.999. It misses differences between prompts and positions.

## 4. From Math to Code & Engineering Details

We can hand the binary example to autograd. Instead of drawing a large sample, enumerate success and failure and weight them by their exact probabilities. To make the time reduction visible, give the second row one additional valid position: a compulsory end action of probability one. Its log-probability and its gradient are both zero.

```python
import torch

z = torch.tensor(4.).log().requires_grad_()
p = z.sigmoid()
prob = torch.stack((p, 1 - p))                   # [B], B = 2
logp = torch.stack((prob.log(), z.new_zeros(2)), dim=1)
mask = torch.tensor([[True, False], [True, True]])
reward = z.new_tensor([1., 0.])
weight = (reward - 0.2).detach()
seq = logp.masked_fill(~mask, 0).sum(dim=1)      # [B, T] -> [B]
mass = prob.detach()
loss = -(mass * weight * seq).sum() / mass.sum()
slope, = torch.autograd.grad(loss, z)
torch.testing.assert_close(slope, z.new_tensor(-0.16))
```

The same `prob` plays two roles. As a sampling frequency it tells us how often each row occurs and must stay fixed. As the probability being scored it must carry gradients through `log()`. In an actual sampled batch the frequencies are already reflected in which rows appear. Give each occurrence mass `1/B`. Multiplying by its probability again would discount the rare failure twice.

The minus sign comes from minimizing a loss. Replacing `sum(dim=1)` with a mean over valid positions would halve the second row’s gradient, although all we added was an end action over which the policy has no choice.

> [!WARNING]
> **Positive weight does not guarantee higher probability.** For sequence scores $g_i$ and ascent step $\eta\sum_j w_jg_j$, a first-order expansion gives the expression below. Other samples can oppose the self term through shared parameters. Even an offset that cancels in expectation changes a finite batch.

```math
\Delta\log\pi_\theta(y_i\mid x_i)\approx
\eta w_i\Vert g_i\Vert_2^2+\eta\sum_{j\ne i}w_j g_i^\top g_j.
```

> [!WARNING]
> **Trace the baseline back to its data.** Detaching the inclusive mean does not make it independent. Likewise, fitting an optimal baseline on the same observations is a diagnostic, not proof of unbiasedness.

> [!TIP]
> **Compare mean scores by outcome as well as pass rates.** Binary reward variance $p(1-p)$ peaks at pass rate 0.5. For $0\lt p\lt 1$, split the sequence score $g$ by outcome to see why contrast alone is insufficient. Equal conditional means give no direction. At $p=0$ or $1$, exact centering removes every contribution; an inaccurate constant can leave noise.

```math
\mathbb{E}[(R-p)g\mid x]=p(1-p)
\left(\mathbb{E}[g\mid x,R=1]-\mathbb{E}[g\mid x,R=0]\right).
```

## 5. Hands-On Exercises & Self-Check

**[01_returns.py](../../../exercises/01_returns.py)** · [Tests](../../../tests/test_01_returns.py) · [Reference](../../../reference/01_returns.py)

`discounted_returns` scans unpadded `[B,T]` rows backward. Seed with `bootstrap` of shape `[B]` at an open boundary. At termination keep that reward but discard the carry. Return detached values.

**[02_response_log_probs.py](../../../exercises/02_response_log_probs.py)** · [Tests](../../../tests/test_02_response_log_probs.py) · [Reference](../../../reference/02_response_log_probs.py)

Given `[B,T,V]` `logits`, `[B,T]` `input_ids` and a boolean `[B,T]` `response_mask`, return differentiable `[B,T]` scores. `response_log_probs` aligns output to token IDs: logits at column `t-1` predict column `t`. Include EOS; first column, prompt, padding and empty responses score exactly zero. Select valid predictions **before** log-softmax so unused nonfinite logits have zero gradient. Promote FP16/BF16 to FP32, otherwise preserve dtype.

**[03_reinforce.py](../../../exercises/03_reinforce.py)** · [Tests](../../../tests/test_03_reinforce.py) · [Reference](../../../reference/03_reinforce.py)

`reinforce_loss` uses detached terminal rewards minus an external scalar, sums valid log probabilities per response and averages over responses, not tokens. Each row has at least one valid token. Only valid `log_probs` receive gradients. Never fit this loss baseline on the current batch.

The two diagnostics take `[N]` rewards and `[N,D]` score vectors. `optimal_baseline` returns a detached weighted scalar (zero if all scores vanish). `centered_gradients` returns detached mean ascent vectors in inclusive, then LOO order; reject fewer than two samples with `ValueError`.

**[04_reinforce_step.py](../../../exercises/04_reinforce_step.py)** · [Tests](../../../tests/test_04_reinforce_step.py) · [Reference](../../../reference/04_reinforce_step.py)

Implement `reinforce_step` independently, without importing earlier exercises. Turn off actor dropout. Check one update in four stages:

1. **Validate inputs.** Start with integer `prompt_ids` of shape `[B,P]`. Before sampling, raise `ValueError` if `group_size` (`G`) or `max_new_tokens` (`T`) is below 1, or if `temperature` (default 1.0) is nonpositive or nonfinite. The keyword argument `attention_mask` is required: a boolean `[B,P]` mask with left padding only. Reject empty or gapped prompts.
2. **Sample without gradients.** Repeat each prompt consecutively `G` times. At each step, forward only unfinished rows in original order and draw with `torch.multinomial(probs, 1, generator=generator)`. Stop when none remain. Keep the first EOS 0 and pad to `T` with zeros and a false mask. Freeze the old log probabilities recorded during generation.
3. **Score once.** Call `verify(ids, mask)` once on `[B,G,T]` to obtain detached `[B,G]` scores. Raise `ValueError` before updating for any nonfinite used score. Broadcast raw scores to valid positions without a baseline.
4. **Replay and step once.** Replay the fixed full prompt and response in one differentiable batched teacher-forced forward (`P-1+t` predicts response index `t`). Never resample or backpropagate through generation. Divide logits by the same temperature in both passes. Compute probabilities, log probabilities, scores and losses in FP32. Sum valid log probabilities per response, multiply by its score and negate the mean over all `B*G` responses. Clear gradients, backpropagate and step once.

Return a dictionary of detached tensors: response-only `ids`, boolean `mask`, `old_log_probs`, `advantages` of shape `[B,G,T]` (masked entries zero) and pre-step `losses` of shape `[1]`.

**Cache generation only.** Repeat masks with prompts. Call `prefill(ids, mask)`, then always use `decode(last_ids, mask, cache)` with just the latest IDs `[N,1]` but the entire prefix mask. Both return next logits `[N,V]` and a cache. If rows 1 and 3 survive and then only the second of those survives, pass local indices `[1,3]` and then `[1]` to `select_cache` before the respective decodes.

Replay without a cache. Append the response mask to the prompt mask, slice to the input width and pass it as `attention_mask=` to the actor. Attention includes prompts; the loss does not.

Run from the repository root against the learner implementations:

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 1
POSTTRAINLAB_TARGET=exercises bash run-test 2
POSTTRAINLAB_TARGET=exercises bash run-test 3
POSTTRAINLAB_TARGET=exercises bash run-test 4
```

**Check 1** · Which step of the zero-mean proof fails if a baseline sees the current token?

<details><summary><b>Reveal Answer</b></summary>

Given $s_t$, the baseline still varies with $y_t$. It cannot leave the conditional expectation. For an extreme example set it equal to the reward of a one-token answer: every weight becomes zero, erasing the real gradient too.

</details>

**Check 2** · Why does dividing each sequence score by its own length change the update?

<details><summary><b>Reveal Answer</b></summary>

Sequence log probability is a sum. Dividing by length makes an otherwise identical sequence contribution one fifth as large for ten tokens as for two. No single learning-rate change can undo those different scales.

</details>

## 6. Summary & Further Reading

The test runner supplies the outcome. The model supplies the probability of producing it. When we differentiate token log-probabilities on replay, past rewards can be dropped but future rewards still need the correct time discount. The baseline controls how much an individual draw can move the estimate. In the binary example the row that mattered most for variance was precisely the one we rarely drew, because it had such a large score.

Compare the update in Williams with the surrogate loss term by term. Then take the question “Why 0.2 rather than 0.8?” to the baseline analysis by Greensmith and colleagues.

**Next:** The odds of success can change several times between reading the prompt and writing the critical condition. How can a baseline keep up?

[Williams, REINFORCE](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf) · [Greensmith et al., Variance Reduction](https://jmlr.csail.mit.edu/papers/volume5/greensmith04a/greensmith04a.pdf) · [RLOO, §2.3](https://arxiv.org/pdf/2402.14740) · [Algorithm sources](../../../ALGORITHMS.md)

[← Previous 02 Bellman Equations](ch02_bellman.md) · [Next 04 TD and Actor-Critic →](ch04_value_td_actor_critic.md)
