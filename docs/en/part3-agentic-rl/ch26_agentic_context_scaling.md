[简体中文](../../zh/part3-agentic-rl/ch26_agentic_context_scaling.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 26 · Context Management and Test-Time Scaling

> [!NOTE]
> **Core Question**: With 24 calls left, what evidence should survive and how many runs can we afford?
>
> **Learning Goals**: Audit a summary, compare depth with breadth and distinguish finding a solution from selecting it.
>
> **Prerequisites & Exercises**: Chapters 18, 23 and 24; paper exercise only.
>
> **Est. Time**: 30 minutes.

## 1. Why This Matters: A Concrete Scenario

An agent has enough budget for 24 tool calls. It can spend them following one lead or exploring several. But a call that dumps 8,000 lines may make every later decision harder. **Which evidence should survive, and when is a fresh attempt worth more than another turn?** Neither question requires changing the policy gradient estimator.

Context Management allocates space inside a trajectory. Test-Time Scaling allocates compute across trajectories. They interact: clearing irrelevant output may let a single attempt reach verification at a smaller depth, changing the best number of attempts.

## 2. Visual Intuition & Worked Example

Early in a repair the user says “keep the public API unchanged.” Ten turns later, a long traceback dominates the window. Dropping the oldest messages keeps the latest error but loses the constraint. A patch can now look correct for the wrong task.

```mermaid
flowchart TD
    H["One run: constraints, edits, long trace"] --> F["Fold: first error and log pointer"]
    H --> W["Worker: find API callers"]
    W --> C["Handoff: constraints, evidence, open tests"]
    F --> C
    C --> P["Remeasure success at each depth"]
    P --> B["Available budget: 24 calls"]
    B --> D["Go deep: 2 runs of 12"]
    B --> K["Restart: 4 runs of 6"]
    D --> V["Verify and choose a submission"]
    K --> V
```

A useful handoff might read: “Keep the signature unchanged. Empty input fails at parser line 42. Caller expects a list. Guard added, not yet tested. Full trace in log 7. Three calls left.” Compare “parser investigated.” Only the first lets the next turn choose between inspecting, editing and verifying.

The top half is a handoff within one attempt. The bottom half plans the next batch. Suppose 24 calls remain after overhead, one per step. If a six-step run succeeds 30% of the time, two independent runs both fail with probability $0.7^2=0.49$. One 12-step run must beat 51% to earn those calls. For now, assume perfect verification.

**Context rot** can start before the hard limit. The harness can return a minimal diff, cap verbose outputs and retain retrieval pointers. The policy can ask for a line range or a focused test instead of a directory dump. A useful decision rule: reason internally if the needed facts are present; call a tool when an unknown fact could change the next action.

## 3. Core Math & Algorithm Breakdown

### Memory Folding: preserve beliefs, not wording

A learned Compaction action such as `<fold_memory>` maps $h_k$ to $\tilde{h}_ k=\mathcal{C}(h_k)$ with $\tilde{L}_ k\ll L_k$. For dense full-sequence attention the quadratic term changes from $O(L_k^2)$ to $O(\tilde{L}_ k^2)$. Compressing 16,000 tokens to 4,000 leaves $1/16$ of the pairwise attention work, not necessarily $1/16$ of end-to-end latency.

In a partially observable task, history matters through what it tells us about hidden state. Write $b_h(s)=P_{\mathcal{E}}(s_k^{\mathrm{env}}=s\mid h)$ for the belief over task-relevant states, including constraints and remaining budget. A useful sufficiency criterion is

```math
D_{\mathrm{KL}}(b_{h_k} \parallel b_{\tilde{h}_{k}})
=\sum_s b_{h_k}(s)\log\frac{b_{h_k}(s)}{b_{\tilde{h}_k}(s)}
\approx0
\quad\Longrightarrow\quad
V^{\star}(h_k)\approx V^{\star}(\tilde{h}_k).
```

The left side compares beliefs about **the same hidden state** after the full trace and after the handoff. The right side asks what expected return is still attainable. Neither word count nor keyword overlap appears in this test.

Why? For a fixed future plan, its expected value is the belief-weighted average of its returns from each possible state. Identical beliefs give identical scores for every plan, hence the same maximum. With bounded returns and the same available plans, close beliefs yield close values. A fluent summary that turns “not yet tested” into “passed” can radically change the belief even if only one word changed.

Delegation moves a bounded search into a worker's private trajectory. The parent receives a short answer with evidence rather than every intermediate observation. The same sufficiency test applies: “three callers” may omit the one caller that depends on the old signature. Charge worker calls to the total budget even when they cost no parent context.

### Depth or breadth: start from failure

Choose one cost unit, such as calls or tokens. Allocate $B_{\mathrm{tot}}=KD$ across $K$ independent attempts of depth $D$. Let $p(D)\lt 1$ be the single-attempt success probability. With an exact verifier, only simultaneous failure defeats the whole batch:

```math
P_{\mathrm{pass}}(K,D)=1-(1-p(D))^K.
```

Multiplication hides the cost of each attempt. Taking logs makes the contributions additive, then substituting $K=B_{\mathrm{tot}}/D$ exposes the gain per unit compute:

```math
\log(1-P_{\mathrm{pass}})=K\log(1-p(D))
=B_{\mathrm{tot}}\frac{\log(1-p(D))}{D}.
```

```math
h(D)=\frac{-\log(1-p(D))}{D},\qquad
P_{\mathrm{pass}}=1-\exp(-B_{\mathrm{tot}}h(D)).
```

Maximize $h(D)$, the reduction in log failure probability per unit cost. Only for rare successes does $-\log(1-p)=p+O(p^2)$ justify ranking by $p(D)/D$. The exact criterion compares a deeper run to **all** the shorter runs it displaces.

### Where does another turn stop paying off?

In a smooth relaxation, the derivative of the numerator is $p'(D)/(1-p(D))$. The quotient rule gives

```math
h'(D)=\frac{D\thinspace p'(D)/(1-p(D))+\log(1-p(D))}{D^2}.
```

At an interior optimum the marginal reduction in log failure equals its average per unit cost:

```math
\frac{D^{\star}p'(D^{\star})}{1-p(D^{\star})}=-\log(1-p(D^{\star})).
```

- **Depth-limited**, $h'(D)\gt 0$: an extra turn may finally allow the agent to test a patch. Restarting before this threshold just repeats setup.
- **Breadth-limited**, $h'(D)\lt 0$: once the agent keeps revisiting the same lead, fresh attempts can buy more alternatives and may run in parallel.

These signs are local. Compare endpoints and feasible integer allocations too. For 24 calls, suppose pilot runs give the following illustrative rates:

| $D$ | $K$ | $p(D)$ | $h(D)$ | $\mathrm{pass@}K$ |
|---:|---:|---:|---:|---:|
| 3 | 8 | 0.02 | 0.0067 | 14.9% |
| 6 | 4 | 0.30 | 0.0594 | 76.0% |
| 12 | 2 | 0.45 | 0.0498 | 69.8% |
| 24 | 1 | 0.55 | 0.0333 | 55.0% |

Four six-call attempts win among these options: $1-0.7^4=0.7599$. One 12-call attempt would need to beat $1-0.7^2=0.51$ to displace two six-call attempts. A higher single-run success rate of 0.45 is not enough.

### Finding a solution versus submitting it

Without an exact verifier, let $\eta(K)$ be the probability of selecting a correct answer **given that one exists**. By conditional probability,

```math
P_{\mathrm{submit}}=\eta(K)P_{\mathrm{pass}}(K,D).
```

Submission needs both events: a correct candidate exists and the selector picks one. Selection accuracy is already conditional on the first event; the product needs no independence assumption between the two.

Suppose $\eta(4)=0.75$ and $\eta(2)=0.95$. Four attempts now deliver only $0.75(0.7599)\approx57.0\%$, while two deliver $0.95(0.6975)\approx66.3\%$. The best choice flips without changing a single rollout. Improving selection can be worth more than sampling again.

## 4. Engineering Insights & Common Pitfalls

- [ ] Ask a second reader to recover the constraint, latest evidence and missing test from the summary alone.
- [ ] Follow the log pointer once. Verify it is accessible and refers to the same revision.
- [ ] Report both candidate coverage and submission success at the same net budget.

> [!WARNING]
> Shared faulty summaries or identical seeds can correlate failures. With perfectly correlated outcomes, $K$ copies succeed only with probability $p(D)$. Estimate joint failure on the same task rather than assuming diversity.

> [!TIP]
> Measure $p(D)$ again after changing compression or tool filters. Include summarization, worker and reranking costs before dividing the remaining budget. Compare total compute and elapsed time separately.

## 5. Hands-On Exercises & Self-Check

### Paper exercise: Work from the handoff alone

**Reading only.** No implementation or test command is assigned. For a paper audit, cover the original trace and use only the handoff above. List the next test, the constraint it must respect and the evidence still missing. Then uncover the trace and check whether your next action changes.

### Self-Check

**Check 1.** Why might a shorter summary with an exact log pointer preserve more value than a long summary that omits verification status?

<details>
<summary>Show answer</summary>

“Not tested” makes verification the next decision. The pointer lets you recover details around line 42. Check that empty input returns a list without changing the public signature. Omitting test status might trigger a premature submission.

</details>

**Check 2.** If $\eta(2)=0.95$, how accurate must the four-way selector be to tie two attempts in the table? Use the unrounded pass probabilities.

<details>
<summary>Show answer</summary>

Set $\eta(4)\cdot0.7599=0.95\cdot0.6975$. Then $\eta(4)=0.662625/0.7599\approx0.87199$, about 87.2%. Below that threshold, four runs find solutions more often but submit fewer correct ones.

</details>

## 6. Summary & Further Reading

- Keep facts that can change the next decision.
- At equal budgets with independent runs, compare log failure reduction per unit cost.
- With an imperfect selector, the best candidate coverage may not yield the best submission.

Part III began with who generated a token and ends with who selected the answer. Chapter 27 moves the budget out one level: if an agent can change the training process, how do we show that the next generation learns faster?

Compare [anchor sufficiency](ch23_agentic_tree_gigpo.md) with memory sufficiency: one compresses history to compare past actions, the other to choose future ones. [Branch values](ch24_agentic_vapo_vineppo.md) average continuations to estimate a probability; $\mathrm{pass@}K$ asks whether any continuation succeeds.

[ALGORITHMS.md](../../../ALGORITHMS.md)

---

[Previous · 25](ch25_agentic_replay_hybrid.md) · [Tutorial Index](../README.md) · [Next · 27](../part4-rsi/ch27_rsi_rl_foundations.md)
