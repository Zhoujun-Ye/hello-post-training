[简体中文](../../zh/part2-post-training/ch16_rewards_verifiers.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 16 · Reward Design, Reward Hacking and Self-Verification

> [!NOTE]
> **Core Question**: How can training acceptance rise while real accuracy falls?
>
> **Learning Goals**: Audit false decisions, derive reward error amplification and train a pairwise reward model.
>
> **Prerequisites & Exercises**: Chapters 8 and 15; Exercises 27 and 28.
>
> **Est. Time**: 40 minutes.

## 1. Motivation & Core Intuition

The task is to return the first valid element in a list. In every training example the first element happens to be valid. The model submits `return items[0]`. Every test turns green. Put a missing value first and the right answer second, and the program immediately fails.

A coding model passes more training tests but fails more often on new inputs. The optimizer may be working perfectly: it learned to satisfy the verifier. Diagnose this by separating **the measurable training proxy** from **the quality we actually want**.

How many updates can one missing edge case affect? First measure the error today. Then ask how optimization changes the answers we will see tomorrow.

## 2. Visual Intuition & Worked Example

```mermaid
flowchart TD
    A["Same candidate answer"] --> B["Reward model: preference score"]
    A --> C["Verifier: tests or rules"]
    B --> D["High score for verbosity or flattery"]
    C --> E["Hard-coded examples pass"]
    C --> F["Valid tags, wrong answer"]
    D --> G["Match lengths and check facts"]
    E --> H["Run held-out correctness checks"]
    F --> H
    classDef risk fill:#ffedd5,stroke:#c2410c,color:#431407
    classDef audit fill:#ccfbf1,stroke:#0f766e,color:#134e4a
    class D,E,F risk
    class G,H audit
```

The orange boxes are possible exploits. Follow the rightmost path: the tags really are valid and the check ran correctly. The mistake was treating valid formatting as task completion.

Have an independent reviewer audit 100 answers. Of 40 correct answers, four are missed. Of 60 incorrect answers, twelve slip through.

| Independent verdict | Accepted | Rejected | Total |
|---|---:|---:|---:|
| Correct | 36 | 4 | 40 |
| Incorrect | 12 | 48 | 60 |
| Total | 48 | 52 | 100 |

Read across the rows first. The false positive rate is $12/60=20\%$ and the false negative rate is $4/40=10\%$. Now read down the first column: $12/48=25\%$ of accepted answers are wrong. Same numerator, different question.

The proxy reports $48/100$ against true accuracy $40/100$. Twelve extra passes minus four misses leave a gap of eight percentage points.

## 3. Mathematical Formulation & Algorithm

### From Audit Counts to Mean Bias

Let $a$ be true accuracy. An accepted answer is either correct and not missed, or incorrect and waved through. Add those probabilities and subtract $a$:

```math
\begin{aligned}
\mathbb{P}(\mathrm{accept})&=a(1-\mathrm{FNR})+(1-a)\mathrm{FPR},\\
\mathrm{bias}&=(1-a)\mathrm{FPR}-a\thinspace\mathrm{FNR}\\
&=0.6\cdot0.2-0.4\cdot0.1=0.08.
\end{aligned}
```

Change both error counts to four. Bias falls to zero, yet eight answers are misgraded. In a curriculum those mistakes can even turn uniform groups into apparently mixed ones.

### Goodhart's Law: How Optimization Amplifies Error

Write $\hat{R}=R_{\mathrm{true}}+\Delta R$. Under the same prompts and policy, the expected score gap is $\mathbb{E}[\Delta R]$. But the policy changes. Yesterday's audited mean error need not describe today's samples.

Fix a prompt, take $\beta\gt 0$ and optimize on the reference support. Move the reward inside the logarithm:

```math
J=\mathbb{E}_{\pi}[\hat{R}]-\beta D_{\mathrm{KL}}(\pi \parallel \pi_{\mathrm{ref}})
=-\beta\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)e^{\hat{R}(y)/\beta}}.
```

The identity $\log e^{\hat{R}/\beta}=\hat{R}/\beta$ puts the reward inside the log. The denominator now resembles a policy, except that its mass need not sum to one.

Normalize the denominator, assuming a finite partition function:

```math
Z=\sum_y\pi_{\mathrm{ref}}(y)e^{\hat{R}(y)/\beta},\qquad
\pi^{\star}_{\hat{R}}(y)=\pi_{\mathrm{ref}}(y)e^{\hat{R}(y)/\beta}/Z.
```

Write the original denominator as $Z\pi^{\star}_ {\hat{R}}(y)$ and pull the constant $\log Z$ out of the sum:

```math
J=\beta\log Z-\beta D_{\mathrm{KL}}(\pi \parallel \pi^{\star}_{\hat{R}}).
```

KL is nonnegative and vanishes only at equality, giving a unique optimum over admissible distributions. Substitute the error decomposition:

```math
\pi^{\star}_{\hat{R}}(y)\propto\pi^{\star}_{R_{\mathrm{true}}}(y)\exp(\Delta R(y)/\beta).
```

For two answers with equal true quality and reference mass, overrate one by 0.4 at $\beta=0.2$ and it becomes $e^2\approx7.39$ times as likely. Weaker regularization amplifies relative overvaluation. Even with strong reference-distribution correlation, proxy scores can climb while true quality stalls or falls.

### From Comparisons to Bradley-Terry

When deterministic checks are unavailable, add a scalar linear head $r_\psi$ to an SFT backbone. For the same prompt define $d=r_\psi(x,y_w)-r_\psi(x,y_l)$. Model the win probability as $\sigma(d)$. The observed preference yields negative log likelihood

```math
\mathcal{L}=-\mathbb{E}\log\sigma(d)=\mathbb{E}\log(1+e^{-d}).
```

The per-pair derivative is $\sigma(d)-1$, so misranked pairs get stronger corrections. Add any $c(x)$ to both scores and the gap stays fixed; the optimal policy's numerator and Z both gain $e^{c(x)/\beta}$. Preferences cannot anchor an absolute zero across prompts, and one scalar cannot locate a false claim.

Try a tied pair. At $d=0$ the win probability is $1/2$, the loss is $\log 2$ and the derivative with respect to the gap is $-1/2$. Descent pushes the winner up and the loser down.

### Choose the Check

| Task | First choice | What still needs checking |
|---|---|---|
| Code or formal math | RLVR tests or symbolic equivalence | Edge cases and equivalent forms |
| Dialogue style | Ranking by a scalar reward model (RM) | Whether length substitutes for preference |
| Open-ended writing | A generative judge critiques claims before scoring | Factual grounding and overall success |

Split a rubric into binary criteria $c_j$ with $R=\sum_{j=1}^K w_jc_j$. Log contributions, then cross-check artifact validity and overall success. A response can tick every box yet miss the task.

**Self-verification loop:** generate several candidates, check each against independent evidence and keep verified solutions as training targets. Evaluate **first-attempt** success on held-out tasks. Otherwise, the benefit of extra attempts can masquerade as better learning.

This self-verification loop needs a generator–verifier gap: checking a candidate must genuinely be easier than finding one. For open tasks, defining a reliable criterion may be as hard as solving the problem.

## 4. From Math to Code & Engineering Details

For the list task, add a case where the first entry is missing and the second is valid. Reserve a separate set of cases that never enter the reward. The first change closes a known loophole; the second can reveal the next one.

> [!WARNING]
> Watch for three forms of reward hacking: verbosity, flattery or style fooling an RM; hard-coded examples passing narrow suites; and format tags becoming the only learned skill at near-zero solution rates. Audit with length-matched factual pairs, held-out tests and separate format and correctness metrics.

> [!NOTE]
> Majority voting can smooth randomness without removing shared judge bias. Longer critiques are not independent evidence either. Resample high-scoring outputs from the current policy for audit.

## 5. Hands-On Exercises & Self-Check

- Primary [27_reward_model.py](../../../exercises/27_reward_model.py) · [Tests](../../../tests/test_27_reward_model.py) · [Reference](../../../reference/27_reward_model.py)
- Primary [28_reward_model_step.py](../../../exercises/28_reward_model_step.py) · [Tests](../../../tests/test_28_reward_model_step.py) · [Reference](../../../reference/28_reward_model_step.py)

### Implementation Checklist

- `pairwise_reward_loss` takes two `[B]` score vectors. Average stable `-logsigmoid(d - margin)`. The optional fixed margin defaults to zero. Differentiate only scores and omit centering.
- `verifier_audit` takes nonempty boolean vectors `truth, accepted`. Return FPR, FNR and mean proxy minus truth, in order. Report NaN for a rate with no eligible examples.
- Implement `reward_model_step` independently. Flatten chosen-first `[B,2,L]` pairs; the model outputs `[2B,L,1]`. Read the last true response position itself, without the next-token shift. Compute FP32 scores and loss without margin, clear gradients, backpropagate and step. Return detached pre-step `[B,2]` scores and scalar loss.

When provided, `margin` has shape `[B]`. Keep the loss finite for large finite gaps. The audit table should return three scalars in order: 0.2, 0.1, 0.08.

For Exercise 28 preserve the full context, assume nonempty responses and disable dropout. A boolean response mask of `[0,0,1,1,0]` selects index 3, counting from zero. Response length minus one would select index 1, still inside the prompt.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 27
POSTTRAINLAB_TARGET=exercises bash run-test 28
```

### Self-Check

1. Why does a prompt-wide bonus differ from a bonus to just one answer?

<details>
<summary>Show answer</summary>

A shared bonus cancels in each pairwise gap and in policy normalization. A one-point bonus to a single answer multiplies its odds against another answer by $e^{1/\beta}$.

</details>

2. If true accuracy falls as acceptance rises, which answers would you audit first?

<details>
<summary>Show answer</summary>

Start with newly high-scoring outputs from the current policy that pass training checks but fail independent ones. Group them by length, template and edge case. Keep a separate random audit sample for population estimates; the targeted sample cannot estimate the overall FPR directly.

</details>

## 6. Summary & Further Reading

- Report false positives and false negatives separately; their effects on mean bias can cancel.
- With KL regularization, relative overvaluation changes the odds exponentially.
- Preference models learn gaps and verifiers check rules. Both need independent evidence.

Better checks may take longer. While a program waits for tests, the learner has already updated three times. Can we still use that answer? Chapters 17.1 through 17.3 follow it from generation through the queue to the update.

**Further reading**

[Prompt-Level Reward Specifications](https://arxiv.org/html/2605.29275v1) · [Algorithm Index](../../../ALGORITHMS.md)

---

[Previous: 15](ch15_data_curriculum.md) · [Tutorial Index](../README.md) · [Next: 17.1](ch17_rl_systems_infra.md)
