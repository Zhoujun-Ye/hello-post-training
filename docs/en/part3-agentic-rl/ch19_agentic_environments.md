[简体中文](../../zh/part3-agentic-rl/ch19_agentic_environments.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 19 · Interactive Environments and Verifiable Tasks

> [!NOTE]
> **Core Question**: When the same patch gets two grades, how do we isolate reset, execution and grading errors?
>
> **Learning Goals**: Design an isolated verification loop, quantify grading noise and implement a multi-turn update.
>
> **Prerequisites & Exercises**: Chapters 16 and 18 and Exercise 31b; Exercise 32.
>
> **Est. Time**: 40 minutes.

## 1. Why This Matters: A Concrete Scenario

Two agents receive the same issue. The first writes a patch but runs out of time. The second starts in the same directory, runs the tests and passes without editing anything. **What did the reward measure?** Without a clean reset, even a perfectly accurate test can credit the wrong policy behavior.

Leave the trainer alone for a moment. Run the second agent’s first command on a clean snapshot. It fails. Compare the two starting directories and there is the first patch. A cheap control would have caught it: **does doing nothing pass?**

A Verifiable Environment must make actions consequential, evidence useful and outcomes comparable. Scaling the number of prompts before checking those properties scales the errors too.

## 2. Visual Intuition & Worked Example

```mermaid
flowchart TD
    S["Frozen snapshot"] --> W["Fresh workspace per run"] --> A["Action: edit or test"]
    A --> E["Sandbox execution"]
    E --> O["Public diagnostics and exit code"] --> A
    E -->|"Submit"| V["Test oracle: final state and trace"]
    H["Hidden tests and references"] --> V
    V --> R["Reward: pass 1, fail 0"]
```

Follow the arrows backwards from the score. A submission can change the files being judged but cannot rewrite the criteria. A useful failure says `column user_id missing`, not simply `failed`. It narrows the next query without disclosing hidden answers.

**Try the no-op control.** Of four workspaces, one gets a genuine fix and another inherits it. The scores `[1,1,0,0]` average 0.50. Replay the same actions on independent snapshots: `[1,0,0,0]` averages 0.25. One leaked patch changed the baseline even for the two failures.

## 3. Core Math & Algorithm Breakdown

### Five contracts

```math
\mathcal{I}=(x,s_0^{\mathrm{env}},\mathcal{T}_{\mathcal{E}},
\mathcal{O}_{\mathcal{E}},V),\qquad V(s_T^{\mathrm{env}},\tau)\in\lbrace0,1\rbrace.
```

The instruction and snapshot fix the starting problem. The transition kernel describes what changes; the observation kernel describes what is revealed. They need not coincide: a database write can succeed even if the reply times out.

1. Grade the actual outcome, not a claim of completion.
2. Split $s=(s^{\mathrm{work}},s^{\mathrm{ver}})$. Isolate grading data from reads and enforce the write invariant below for every allowed action.
3. Reset cheaply to the same snapshot for all $G$ attempts. Control or log external randomness separately.
4. Return enough diagnostics to distinguish recoverable errors.
5. Give tools information absent from the prompt that can change the best action. A query that just echoes the prompt teaches little about when to investigate.

```math
\mathcal{T}_{\mathcal{E}}((s')^{\mathrm{ver}}=s^{\mathrm{ver}}\mid s,a)=1
\qquad \forall a\in\mathcal{A}.
```

| Domain | Evidence gathering | Independent check | Behavior reinforced |
| --- | --- | --- | --- |
| Coding | Search files, edit, run tests | Hidden integration tests | Test a debugging hypothesis |
| Research | Search, fetch, compute | Exact answer or rubric with citations | Cross-check several hops |
| OS and tools | GUI, API, SQL | Database, DOM or file diff | Recover without side effects |

### What noisy grading does to the gradient

Assume error rates depend only on true binary success $R^{\star}$: a false negative with probability $\alpha$, a false positive with probability $\beta$. Conditioning on the trajectory gives two cases in one line:

```math
q=\mathbb{E}[\tilde{R}\mid\tau]=(1-\alpha)R^{\star}+\beta(1-R^{\star})
=(1-\alpha-\beta)R^{\star}+\beta.
```

Substitute success and failure to get $1-\alpha$ and $\beta$. Their difference tells us how much real improvement is visible.

For $S=\nabla_\theta\log P_\theta(\tau\mid x)$, the score has mean zero because $\sum_\tau\nabla_\theta P_\theta(\tau\mid x)=\nabla_\theta 1$. Average over grader randomness first:

```math
\mathbb{E}[\tilde{R} S]=\mathbb{E}[qS]
=(1-\alpha-\beta)\nabla_\theta J^{\star}+\beta\mathbb{E}[S]
=(1-\alpha-\beta)\nabla_\theta J^{\star}.
```

That is the average direction. Regrade one fixed trajectory and the score is still a Bernoulli variable:

```math
\mathrm{Var}(\tilde{R}\mid\tau)=q(1-q)
=\alpha(1-\alpha)R^{\star}+\beta(1-\beta)(1-R^{\star}).
```

At $\alpha=0.2,\beta=0.1$, a true pass-rate improvement from 0.4 to 0.6 appears as 0.38 to 0.52. The gap shrinks to 70% while individual grades still fluctuate. At $\alpha+\beta=1$ the signal disappears; above one the direction reverses.

### Admit tasks by execution

For a historical patch run both suites on both snapshots. The new tests must expose the bug (`FAIL_TO_PASS`); existing regressions must stay green (`PASS_TO_PASS`). A test already green before the fix cannot demonstrate the repair.

```math
(V_{\mathrm{new}}(s_{\mathrm{pre}}),V_{\mathrm{new}}(s_{\mathrm{post}}))=(0,1),
\quad (V_{\mathrm{reg}}(s_{\mathrm{pre}}),V_{\mathrm{reg}}(s_{\mathrm{post}}))=(1,1).
```

For reverse synthesis, start with a unique research answer and remove each evidence hop in turn to test for shortcuts. Or introduce a semantic bug into passing code and write the issue from its trace. For open tasks check both required changes and untouched regions; for prose tie each rubric item to evidence.

## 4. Engineering Insights & Common Pitfalls

- [ ] Run a no-op and a known fix on fresh snapshots. Expect failure and success respectively.
- [ ] Separate public diagnostics from hidden criteria; inspect logs for leaked answers.
- [ ] After a timeout check the state before retrying: a write may already have succeeded.

> [!WARNING]
> If long solutions time out more often, the error rate depends on the trajectory. The offset can no longer be treated as a constant and the gradient may favor short solutions for the wrong reason. The derivation concerns raw reward gradients, not arbitrary normalized advantages.

> [!TIP]
> Regrade a fixed submission repeatedly, then replay the same actions from fresh snapshots. The first check isolates grader instability; the second also exercises reset and tool behavior.

## 5. Hands-On Exercises & Self-Check

### Exercise 32: From sandbox replay to one update

[32_agentic_step.py](../../../exercises/32_agentic_step.py) · [Tests](../../../tests/test_32_agentic_step.py) · [Reference](../../../reference/32_agentic_step.py)

```python
def agentic_batch_step(actor, optimizer, envs, collect, generator, *,
                       max_turns, max_action_tokens, gamma=1., bootstrap=None): ...
```

1. **Collect.** Raise `ValueError` if either limit is nonpositive. Inject 31b’s `collect_span_batch` as `collect` and call `collect(envs, policy, max_turns)` under `no_grad`. Observations are nonempty tuples. Starting from the full history each turn, sample one token at a time autoregressively with `torch.multinomial` and the supplied `generator`. Stop at 0 (include it) or the action length limit. EOS ends only the action; environment flags and the turn budget govern the episode.
2. **Back up returns.** Only for truncated rows, call `bootstrap(history_tuple)` on the complete unpadded tuple through the last observation for a scalar continuation. Default to zero. At true termination use zero without calling it. Skip masked turns using `turn_mask` and leave padded returns zero.
3. **Update.** Discount once per turn and broadcast its return via `turn_ids` to all its action tokens. Replay the batch once with `input_ids[:, :-1]` and `attention_mask=attention[:, :-1]`. Align the resulting logits directly with `input_ids[:, 1:]` and `action_mask[:, 1:]`. Sum over actions per trajectory, then average the batch. Backpropagate and step once. Return `(batch, returns, loss)` with detached `[B,K]` returns and detached scalar loss.

Let $k(t)$ be the turn containing action token $t$. The continuation after the last turn seeds the backward pass; it never occupies a padding slot. Minimize:

```math
G_{i,k}=r_{i,k}+\gamma G_{i,k+1},\qquad
L=-\frac{1}{B}\sum_i\sum_{t:m_{i,t}=1}G_{i,k(t)}\log\pi_\theta(z_{i,t}\mid z_{i,\lt t}).
```

Try the test fixture at $\gamma=0.5$. The first row terminates after rewards `[1,2]`, so returns are `[2,2]` and both first-turn tokens get 2. The second truncates after reward 3. With `bootstrap((1,0,2))` returning 4, its returns are `[5,0]`. The zero is padding, not another turn.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 32
```

### Self-Check

**Check 1.** Why is a read-only hidden test file still a potential leak?

<details>
<summary>Show answer</summary>

Read-only prevents modification, not disclosure. Seeing expected outputs lets a policy copy them instead of fixing the general case. Isolate grader reads too.

</details>

**Check 2.** Can a grader produce mixed groups when the expected gradient is zero? Give error rates.

<details>
<summary>Show answer</summary>

Yes. Independent false positives and false negatives at rates 0.5 each make the grade a fair coin. Two trials disagree half the time even though the grades convey no skill information.

</details>

**Check 3.** A terminal run has returns 3 and 4 and action lengths 2 and 1. With five equally likely tokens, what is the single-trajectory loss?

<details>
<summary>Show answer</summary>

The three weights are 3, 3 and 4. Each target contributes $\log 5$ before weighting, so the loss is $10\log 5$. Do not divide by three tokens or two turns.

</details>

## 6. Summary & Further Reading

- Independent resets let us credit the current attempt.
- Constant error rates scale the expected gradient; mixed grades need not signal skill.
- Action EOS, turn budgets and true termination govern different boundaries.

Once grading works, the solver can exhaust the task pool. Chapter 20 asks a proposer to find the next task worth sandbox time.

[ReAct](https://arxiv.org/abs/2210.03629) · [REINFORCE](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf) · [ALGORITHMS.md](../../../ALGORITHMS.md)

---

[Previous · 18](ch18_agentic_pomdp.md) · [Tutorial Index](../README.md) · [Next · 20](ch20_agentic_selfplay_worldmodels.md)
