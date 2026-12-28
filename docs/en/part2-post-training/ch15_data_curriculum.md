[简体中文](../../zh/part2-post-training/ch15_data_curriculum.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 15 · Data Curation, Difficulty Frontiers and Curriculum

> [!NOTE]
> **Core Question**: With 400 attempts, which problems will give useful contrast and transfer?
>
> **Learning Goals**: Estimate mixed-group yield, compare retry rules and reason about transfer per unit cost.
>
> **Prerequisites & Exercises**: Chapters 9 and 10; revisit Exercise 19.
>
> **Est. Time**: 30 minutes.

## 1. Why This Matters: A Concrete Scenario

Your coding model is learning to handle empty lists. Three training logs contain the same task: return the first valid element.

The same prompt might yield eight failures yesterday, an occasional success today and eight successes next week. For group-relative RLVR, the middle stage offers contrast. Curriculum learning tracks this moving frontier. But **is the prompt most likely to produce disagreement worth the most budget?**

Make a choice before doing the math. You have 400 attempts left today. Spend four per prompt or eight? Eight gives a rare success more chances to appear, but you will see only half as many prompts.

## 2. Visual Intuition & Worked Example

```mermaid
flowchart TD
    A["Draw a prompt from the current mix"] --> B["Sample G independent attempts"]
    B --> C{"Both pass and fail?"}
    C -->|Yes| D["Keep group and compute advantages"]
    C -->|No| E["Log all-pass or all-fail"]
    E -->|Redraw within budget| A
    D --> F["Update policy on a full batch"]
    F -.-> G["Refresh pass rates and next round's mix"]
    E -.-> G
    G -.-> A
    classDef keep fill:#d1fae5,stroke:#047857,color:#123
    classDef skip fill:#fef3c7,stroke:#b45309,color:#123
    class D,F keep
    class E skip
```

Solid arrows show global resampling within a round. Dashed arrows change the curriculum for the next round. Cover those dashed arrows for now and hold the policy and proposal fixed.

Draw equally from two families with current pass rates 0.5 and 0.1. Sample four independent attempts per group and keep only groups with both outcomes.

| Family | Pass rate | All pass | All fail | Mixed | Filtered share |
|---|---:|---:|---:|---:|---:|
| A | 0.5 | 0.0625 | 0.0625 | 0.8750 | 71.8% |
| B | 0.1 | 0.0001 | 0.6561 | 0.3438 | 28.2% |

No need to list every possible order. Subtract the two outcomes without contrast, then average over families:

```math
\begin{aligned}
q_4(A)&=1-0.5^4-0.5^4=0.8750,\\
q_4(B)&=1-0.1^4-0.9^4=0.3438,\\
Z&=(0.8750+0.3438)/2=0.6094.
\end{aligned}
```

Family A now accounts for $0.8750/(0.8750+0.3438)\approx71.8\%$ of accepted groups. The visible curriculum changed without a single edit to the prompt sampler.

With 400 attempts you can draw 100 groups and expect 60.94 accepted groups. Switch to eight attempts and even perfect acceptance yields only 50 groups. Maximizing acceptance per group and maximizing accepted groups per budget differ.

## 3. Core Math & Algorithm Breakdown

### From Variance to Mixed Groups

Fix the policy, decoding settings, length limit and verifier. Let $p=p(x)=\mathbb{P}_ {y\sim\pi_{\mathrm{old}}}(R(x,y)=1)$. Binary rewards satisfy $R^2=R$, so

```math
\mathrm{Var}(R\mid x)=p-p^2=\frac{1}{4}-(p-\frac{1}{2})^2.
```

Completing the square reveals a maximum of $1/4$ at $p=1/2$. That is uncertainty in one attempt. To predict contrast in a group we also need its size.

Conditional on a prompt, all-pass and all-fail are disjoint for G independent attempts. Their complement is the mixed event M. For proposal $\mu$, total probability and Bayes' rule give

```math
q_G(x)=1-p^G-(1-p)^G,\qquad Z=\mathbb{E}_{x\sim\mu}[q_G(x)],
```

```math
\mathbb{E}[N_{\mathrm{mixed}}]=\lfloor B/G\rfloor Z,\qquad
\mathbb{P}(x\mid M)=\frac{\mu(x)q_G(x)}{Z}\quad(Z\gt 0).
```

$q_G(x)$ belongs to a prompt; $Z$ belongs to a random group. Each complete group contributes an acceptance indicator. Adding their expectations gives the yield. The last expression reverses the question: given that a group survived, which prompt did it come from?

Here B counts attempts. G equal to one gives no contrast. If shared randomness correlates attempts, the powers need not describe the joint events.

### Does Dynamic Sampling Rotate the Gradient?

Let $U$ be the group update before reduction. With only group-centered outcomes, $U=0$ outside M. Write $v_x=\mathbb{E}[U\mid x,M]$. Compare three implementations:

| Rule | On all-pass or all-fail | One unit in the mean |
|---|---|---|
| Unfiltered | Count a zero update | Each proposed group |
| Global rejection | Redraw prompt and group until mixed | Each accepted group |
| Per-prompt retry | Keep the prompt and redraw until mixed | One accepted group per original prompt |

Condition on a prompt first. Unmixed groups contribute zero, so $\mathbb{E}[U\mid x]=q_G(x)v_x$. Global rejection averages $v_x$ with the Bayes weights above. Per-prompt retries keep the original proposal weights.

```math
g_{\mathrm{raw}}=\sum_x\mu(x)q_G(x)v_x,\qquad
g_{\mathrm{global}}=\frac{g_{\mathrm{raw}}}{Z},\qquad
g_{\mathrm{retry}}=\sum_x\mu(x)v_x.
```

Since $\mathbb{E}[U]=\mathbb{P}(M)\mathbb{E}[U\mid M]$, at fixed policy, independent fresh proposals and equal group weights, global rejection changes the prompt histogram but only rescales the expected update. Retrying each prompt divides its contribution by its own acceptance rate. For conditional vectors $(1,0),(0,1)$, global rejection gives about $(0.718,0.282)$ versus $(0.5,0.5)$ for retries.

In our example the raw vector is $(0.4375,0.1719)$. Divide both coordinates by 0.6094 and the direction stays put. Per-prompt retries divide by 0.8750 and 0.3438 separately, rotating it. Retries require positive acceptance for every prompt with positive mass; for a never-mixed prompt the raw contribution is simply zero.

### The Quantity We Want Is Transfer

For a small plain step along prompt x's expected ascent direction $g_x$, first-order target gain per unit step size and expected cost $c_x\gt 0$ is

```math
\frac{\nabla_\theta J_{\mathrm{target}}^\top g_x}{c_x}
=\frac{\Vert\nabla_\theta J_{\mathrm{target}}\Vert\thinspace\Vert g_x\Vert\cos\alpha}{c_x}.
```

The target gradient is usually unknown. Pass rate tells us neither the angle $\alpha$ nor the cost of long generations or tool calls. Noisy grading can produce high variance with little transfer.

Imagine two equally costly updates of equal norm. One points along the target gradient; the other is perpendicular. Even if every group for the second prompt is mixed, its first-order gain is zero.

## 4. Engineering Insights & Common Pitfalls

Start with the pre-filter log. Many perfect groups may justify harder prompts. Many all-fail groups call for a different question: did the model fail to solve, run out of space or meet a broken verifier? Logging only mixed groups makes those two extremes indistinguishable.

> [!WARNING]
> The global scaling proof need not hold with KL gradients on discarded groups, random valid-token denominators or changed proposals. Per-prompt retries cost $1/q_G(x)$ groups on average and never finish at zero acceptance.

> [!TIP]
> Deduplicate templates and hold out whole families to test transfer rather than familiarity. Start with short budgets to cut latency, monitor truncation and expand as needed. For broken tool syntax or near-zero success, bridge with demonstrations or [OPD](ch13_opd.md) before returning to outcome rewards.

## 5. Hands-On Exercises & Self-Check

- Revisit [19_group_sampling.py](../../../exercises/19_group_sampling.py) · [Tests](../../../tests/test_19_group_sampling.py) · [Reference](../../../reference/19_group_sampling.py)

Predict both outputs from the table before writing tensor operations. Weight groups equally, omit KL and discard budget remainders that cannot form a group.

- `sampling_stats` takes `[N]` pass rates and normalized proposal weights. Return detached mixed probabilities, a scalar expected count and the filtered distribution. Use zero weights if acceptance is impossible. Raise `ValueError` for G below 1 or negative budget.
- `filter_gradients` receives `updates[N,D]` already conditional on acceptance. Return detached `[D]` vectors in unfiltered, global and per-prompt order. Raise `ValueError` if any positive-mass prompt cannot be accepted.

Now set the group size to 1. `sampling_stats` should give zero mixed probabilities, zero expected groups and zero weights. With positive proposal mass, `filter_gradients` must raise instead. The first asks how much survives; the second would have to describe a retry loop that never terminates.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 19
```

### Self-Check

1. How can the accepted mix change without rotating the expected gradient?

<details>
<summary>Show answer</summary>

Unmixed groups already contribute zero. Under a fixed policy and proposal, independent fresh draws and equal group weights, dropping zeros divides the expected vector by one positive constant. Per-prompt retries lack that property.

</details>

2. How would you distinguish an unsolved task from one whose solutions are truncated?

<details>
<summary>Show answer</summary>

Keep the checkpoint, decoding settings, verifier and prompts fixed. Increase only the length limit. Compare limit hits, complete submissions, pass rates and extra cost. Inspect whether new passes completed previously truncated solutions. If all still fail, audit the verifier too.

</details>

## 6. Summary & Further Reading

- Single-attempt success, mixed-group probability and yield per budget measure different things.
- Global rejection and per-prompt retries preserve different prompt mixtures.
- Measure transfer on held-out families and count generation and tool costs.

A verifier that flips a coin on identical submissions could make a problem look wonderfully informative. Chapter 16 turns the audit on the grader.

**Further reading**

[DeepSeek-V4.1-Flash Sec. 5.1](https://arxiv.org/html/2609.19969v1#S5.SS1) · [Algorithm Index](../../../ALGORITHMS.md)

---

[Previous: 14](ch14_mopd.md) · [Tutorial Index](../README.md) · [Next: 16](ch16_rewards_verifiers.md)
