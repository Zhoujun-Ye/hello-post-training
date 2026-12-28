[简体中文](../../zh/part3-agentic-rl/ch20_agentic_selfplay_worldmodels.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 20 · Self-Play, World Models, and the Era of Experience

> [!NOTE]
> **Core Question**: If new tasks look hard and simulations run fast, what counts as progress?
>
> **Learning Goals**: Separate the two rewards, compute small-group bias and bound simulation error.
>
> **Prerequisites & Exercises**: Chapters 10, 11 and 19; paper exercise only.
>
> **Est. Time**: 30 minutes.

## 1. Why This Matters: A Concrete Scenario

A coding agent passes every exercise in its pool. Repeating the suite produces plenty of tokens and no within-task contrast. Meanwhile each new build takes minutes. These are different bottlenecks: **Self-Play changes which tasks we try; a World Model changes where we try them.** Neither gets to redefine success.

Replace build output with predicted text. Soon the agent discovers an unfamiliar flag and gets a green build every time. The real build stops at `unknown option`. To debug the curve, test task selection separately from next-log prediction.

## 2. Visual Intuition & Worked Example

```mermaid
flowchart TD
    P["Proposer: task and verifier"] --> V["Sandbox: valid and repeatable?"]
    V -->|"No: zero reward"| P
    V -->|"Yes"| S["Solver: G independent runs"]
    S --> R["Real grades"] --> D["Difficulty reward"] --> P
    R --> U["Solver update"]
    S --> L["Real transitions"] --> M["World model: predict replies"]
    M --> B["Short simulated branches"] -->|"Try candidates for real"| S
```

Imagine proposing a parser repair. Four clean attempts get `[1,0,1,0]`. The solver gets four separate grades; the proposer gets the maximum score of $4\cdot0.5\cdot0.5=1$ for finding a boundary of competence. Once the solver handles the edge case every time, the very same task stops paying the proposer.

The lower loop starts from a real failing build, simulates several edits and sends candidates back to the sandbox. **A predicted `PASS` never enters the four real grades above.**

## 3. Core Math & Algorithm Breakdown

### A curriculum, not a zero-sum game

The asymmetric roles may share parameters but use different prompts and rewards. Let $p(x)=\mathbb{E}_ {\pi_{\mathrm{solv}},\mathcal{E}}[R\mid x]$ for binary $R$. Holding the other role fixed, each maximizes its own objective:

```math
J_{\mathrm{solv}}=\mathbb{E}_{x\sim\pi_{\mathrm{prop}}}[p(x)],
\qquad J_{\mathrm{prop}}=\mathbb{E}_{x\sim\pi_{\mathrm{prop}}}[R_{\mathrm{prop}}(x)].
```

Paying $1-p$ invites impossible tasks. Instead, reject invalid, trivial or unstable tasks with zero reward. For a valid task use rescaled empirical variance:

```math
\hat{p}=\frac{1}{G}\sum_{i=1}^G R_i,\quad
R_{\mathrm{prop}}=4\hat{p}(1-\hat{p})=1-(2\hat{p}-1)^2.
```

With four attempts, zero through four passes pay 0, 0.75, 1, 0.75, 0. But the reward **at the mean** is not the **mean reward**. For independent trials at fixed $x$, $G\hat{p}$ is binomial, so

```math
\mathbb{E}[\hat{p}]=p,\quad
\mathbb{E}[\hat{p}^2]=p^2+\mathrm{Var}(\hat{p})=p^2+\frac{p(1-p)}{G}.
```

```math
\mathbb{E}[R_{\mathrm{prop}}\mid x]
=4(p-\mathbb{E}[\hat{p}^2])=4\frac{G-1}{G}p(1-p).
```

The deduction is exactly four times the variance of the sample mean. Even at ideal difficulty, a small group can easily get all wins or all losses.

At $p=1/2,G=4$ expect 0.75, not 1. With one attempt all tasks tie at zero. After validation and scoring, update both sets of rollouts with their respective rewards, for example using DAPO or GSPO, then propose again against the new solver.

### How far can we simulate?

Fit $\hat{P}_ {\psi}(o\mid h,a)$ on real transitions. A Dyna-style loop mixes simulated experience with actual execution and refreshes the model as the policy changes. To see why, compare the **same** policy in reality and simulation, with trajectory laws $P,Q$ and the same terminal reward in $[0,R_{\max}]$.

Since the signed mass sums to zero, subtracting half the reward range changes nothing. The centered reward has magnitude at most half the range, giving total variation (TV):

```math
|J_P-J_Q|=\left|\sum_\tau(P(\tau)-Q(\tau))(R(\tau)-R_{\max}/2)\right|
\le R_{\max} D_{\mathrm{TV}}(P,Q),
```

```math
D_{\mathrm{TV}}(P,Q)=\frac{1}{2}\sum_\tau|P(\tau)-Q(\tau)|.
```

### Replace the simulator one turn at a time

TV measures the probability mass that cannot be matched between the two laws. To bound that mass for a whole trajectory, start with a three-turn bridge.

Replace one simulated turn at a time. $P^{(m)}$ uses the real kernel for the first $m$ turns and the simulated kernel thereafter. The policy acts throughout.

| Trajectory law | Turn 1 | Turn 2 | Turn 3 |
| --- | --- | --- | --- |
| $P^{(0)}$ | Simulated | Simulated | Simulated |
| $P^{(1)}$ | Real | Simulated | Simulated |
| $P^{(2)}$ | Real | Real | Simulated |
| $P^{(3)}$ | Real | Real | Real |

Telescope $P-Q=\sum_{m=1}^T(P^{(m)}-P^{(m-1)})$ and apply the triangle inequality. Adjacent rows share the real prefix through action $a_m$. For each possible reply they also share a conditional simulated suffix whose probabilities sum to one. Summing out that suffix leaves exactly one local discrepancy:

```math
D_{\mathrm{TV}}(P^{(m)},P^{(m-1)})=
\mathbb{E}_{(h_m,a_m)\sim P}
[D_{\mathrm{TV}}(P_{\mathcal{E}}(\cdot\mid h_m,a_m),\hat{P}_\psi(\cdot\mid h_m,a_m))]
=\delta_m.
```

```math
|J_P-J_Q|\le R_{\max}\sum_{m=1}^T\delta_m
\le R_{\max}T\max_m\delta_m.
```

For unit terminal reward and per-turn error at most 0.02 on real visits, five turns give an upper bound of 0.10, not a prediction of 10% loss. With bounded rewards every turn, apply the bound to each prefix: $\sum_{k=1}^T k=T(T+1)/2$ explains the quadratic worst-case scaling.

## 4. Engineering Insights & Common Pitfalls

- [ ] Fix group size when comparing proposers so sampling noise does not reward a change of budget.
- [ ] Compare predicted replies and real exit codes separately for unfamiliar flags.
- [ ] Retest the solver on fixed tasks outside the proposal loop.

> [!WARNING]
> A coin-flip verifier has the ideal pass rate and no skill signal. Repeat identical submissions before interpreting a mixed group as evidence of learnability. The variance reward is a curriculum proxy, not a proof of progress.

> [!TIP]
> The expectation in $\delta_m$ uses the current policy's real visits, not an old validation log. Keep branches short, execute novel actions for real under sandbox constraints, and refresh the model. Otherwise the solver may learn where the simulator is wrong.

## 5. Hands-On Exercises & Self-Check

### Paper exercise: Locate the first difference

No coding exercise or test command is assigned. Cover turn 3 in the table. Compare rows $P^{(1)}$ and $P^{(2)}$ and mark the first reply that can differ.

### Self-Check

**Check 1.** With $p=1/2$, why does increasing $G$ from 2 to 8 raise the expected proposer reward without changing the task?

<details>
<summary>Show answer</summary>

The expectation rises from $1-1/2=0.5$ to $1-1/8=0.875$. The empirical pass rate varies less; the solver is no better.

</details>

**Check 2.** Why can the simulated suffix be summed out even though two different replies may trigger completely different next actions?

<details>
<summary>Show answer</summary>

Turn 2 is the first possible disagreement. For each fixed reply both rows use the same continuation policy and simulator. That conditional suffix sums to one. Actions need not match across different replies.

</details>

## 6. Summary & Further Reading

- Grade the solver per attempt and the proposer per group.
- Even at fixed difficulty, the variance reward depends on group size.
- Simulation errors accumulate; check short branches against real transitions.

What if a valid task never yields a single success? Chapter 21 starts with a tool call to the wrong path.

[Absolute Zero](https://arxiv.org/abs/2505.03335) · [R-Zero](https://arxiv.org/abs/2508.05004) · [Model-Based Policy Optimization](https://arxiv.org/abs/1906.08253) · [ALGORITHMS.md](../../../ALGORITHMS.md)

---

[Previous · 19](ch19_agentic_environments.md) · [Tutorial Index](../README.md) · [Next · 21](ch21_agentic_coldstart.md)
