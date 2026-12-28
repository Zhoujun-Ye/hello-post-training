[简体中文](../../zh/part3-agentic-rl/ch23_agentic_tree_gigpo.md) · **English** · [Tutorial Index](../README.md) · [Repository Home](../../../README.md)

# Chapter 23 · Step-Level Credit Assignment: Tree-GRPO and GiGPO

> [!NOTE]
> **Core Question**: How do we score a good edit that was later overwritten?
>
> **Learning Goals**: Distinguish leaves, edges and visits, derive the leave-one-out correction and diagnose mismatched anchors.
>
> **Prerequisites & Exercises**: Chapters 3 and 22; Exercise 36.
>
> **Est. Time**: 45 minutes.

## 1. Motivation & Core Intuition

An agent locates a defect, makes the right edit, then overwrites it. The final test fails. An episode advantage assigns the same credit to the edit and its reversal. To evaluate the edit separately, we need a comparison with another decision made after a similar investigation. An attempt that never found the file provides little evidence.

Tree-GRPO constructs alternatives by branching from shared prefixes. GiGPO (Group-in-Group Policy Optimization) identifies comparable visits in recorded trajectories. Both use sampled returns without a learned critic, but their units of comparison differ. A tree supplies complete leaves for scoring; an anchor identifies individual visits, each with its own remaining return.

## 2. Visual Intuition & Worked Example

![Figure 12: fork a shared prefix on the left or pool visits to an anchor across runs on the right](../../../assets/figures/fig12_tree_grpo_gigpo.svg)

In the left panel each child has one leaf. Their returns, 1 and 0, average to 0.5. Subtracting this mean yields edge contrasts of +0.5 and −0.5. This is the **local diagnostic in 36a** applied to a sampling tree. Tree-GRPO in 36c instead scores each complete leaf against two groups.

The right panel illustrates a comparison that requires no rollback. Three visits to one anchor have returns +1, −1 and 0, with mean zero. GiGPO standardizes each visit's deviation and adds the weighted result to its episode advantage.

Freeze the workspace just after reproducing a bug. From that snapshot try three actions, then finish each in two ways. A leaf records a verifier result, not a judgment about the first action.

| Root action | Two outcomes | Child mean | Minus parent mean 0.5 |
| --- | --- | --- | --- |
| Fix parser | 1, 1 | 1 | +0.5 |
| Inspect input | 1, 0 | 0.5 | 0 |
| Retry unchanged | 0, 0 | 0 | -0.5 |

The middle action leads to both a win and a loss. Its **local edge** score is zero, yet the two **complete trajectories** can have opposite scores. No comparison here tells us whether reproducing the bug was necessary: every branch already did it.

## 3. Mathematical Formulation & Algorithm

| Estimator | Comparison set | Score assigned to |
| --- | --- | --- |
| Tree-GRPO (36c) | Leaves within tree and across prompt | Whole trajectory |
| Local split (36a) | Valid leaves under one parent | Child edge |
| GiGPO (36b) | Visits to one anchor within task | Actions of that turn |

### Tree-GRPO: two comparisons per leaf (36c)

Let $\mathcal{T}_ j$ contain the completed trajectories of tree $j$ and $\mathcal{P}$ all completed trajectories for the same prompt. Count each sampled leaf once, even when rewards repeat. For a trajectory $H$ define the population mean and standard deviation of rewards in group $S$ as $\mu_S,\sigma_S$. Equations 6–7 give

```math
Z_S(H)=\frac{R(H)-\mu_S}{\sigma_S+\delta},
\qquad \hat{A}(H)=Z_{\mathcal{T}_{j}}(H)+Z_{\mathcal{P}}(H),\quad \delta\gt 0.
```

For a fixed prompt, let $m_j$ be the valid leaf count of tree $j$ and $M=\sum_j m_j$. Partitioning the prompt sum by tree gives

```math
\mu_{\mathcal P}=\frac{1}{M}\sum_j m_j\mu_{\mathcal T_j},
\qquad
\sigma_{\mathcal P}^2=\frac{1}{M}\sum_j m_j
\left[\sigma_{\mathcal T_j}^2+(\mu_{\mathcal T_j}-\mu_{\mathcal P})^2\right].
```

To obtain the variance, split each deviation into the residual from its tree mean and the displacement of that mean from the prompt mean. The cross term sums to zero within each tree. The prompt term can therefore distinguish trees even when every tree has zero internal variance.

For trees `[1,1]` and `[0,0,0,0]`, both within-tree terms vanish. The pooled mean is $1/3$, not $1/2$. Ignoring the tiny stabilizer, the winners still get $\sqrt{2}$ and the losers $-1/\sqrt{2}$. Branching changes the sample structure; it does not make this a per-edge formula.

### One split: where the shrinkage comes from (36a)

Write $M_b$ for the valid leaf count below child $v_b$. Average within a child, then weight children by their leaf counts to recover the mean over the entire parent subtree:

```math
Y_b=\hat{V}(v_b)=\frac{1}{M_b}\sum_{\tau\in\mathcal{L}(v_b)}R(\tau),
\quad \hat{V}(u)=\frac{\sum_b M_bY_b}{\sum_b M_b},
\quad C_b=Y_b-\hat{V}(u).
```

For a branch with one success and another with three failures, the parent mean is 0.25. The contrasts 0.75 and −0.25 sum to zero only when weighted by counts 1 and 3. More generally, let $w_b=M_b/\sum_j M_j$. Separating the scored branch from the rest gives

```math
C_b=Y_b-\left(w_bY_b+(1-w_b)\frac{\sum_{j\ne b}M_jY_j}{\sum_{j\ne b}M_j}\right).
```

For $B\ge2$ equally sized branches, each weight is the reciprocal of the branch count. Factoring the remaining coefficient gives the leave-one-out contrast:

```math
C_b=\frac{B-1}{B}Y_b-\frac{1}{B}\sum_{j\ne b}Y_j
=\frac{B-1}{B}\left(Y_b-\frac{\sum_{j\ne b}Y_j}{B-1}\right)
=\frac{B-1}{B}C_b^{\mathrm{LOO}}.
```

Each additional point earned by a branch raises its own baseline by $1/B$. To interpret this algebra in expectation, assume a fixed number of unbiased continuations per sibling, with no selection based on their returns.

Why does leave-one-out matter? Fix $h=h_u$, sample independent sibling actions and subtrees under $\pi=\pi_{\theta_{\mathrm{old}}}$ and the same environment. Set $g_b=\nabla_\theta\log\pi_\theta(a^{(b)}\mid h)$ at the old parameters. The score has mean zero because differentiating the sum of action probabilities gives $\nabla_\theta 1=0$. Thus for $j\ne b$,

```math
\mathbb{E}[Y_jg_b\mid h]=\mathbb{E}[Y_j\mid h]\mathbb{E}[g_b\mid h]=0,
\qquad \mathbb{E}[Y_b\mid h,a^{(b)}]=Q^\pi(h,a^{(b)}).
```

Condition first on the sampled action in the surviving term. Subtracting $V^\pi(h)$ there costs nothing by the same zero-mean identity:

```math
\mathbb{E}[C_bg_b\mid h]
=\frac{B-1}{B}\mathbb{E}[(Q^\pi(h,a^{(b)})-V^\pi(h))g_b\mid h].
```

LOO restores the exact conditional policy gradient. This proof is for **unstandardized local contrasts**, not the two random z-scores in 36c. The benefit of matching prefixes follows by writing $R=(R-V^\pi(h))+V^\pi(h)$. The residual has zero conditional mean, so the cross term vanishes:

```math
\mathrm{Var}(R\mid x)=
\mathbb{E}[\mathrm{Var}(R\mid h)\mid x]
+\mathrm{Var}(V^\pi(h)\mid x).
```

Sibling differences cancel the common starting value. Later actions and tool randomness still contribute to the conditional variance. The independence argument also requires care: forcing distinct sibling actions, as a tree expansion can do, need not produce independent policy draws. The algebraic contrasts still exist, but the expectation identity requires its own sampling assumptions.

### GiGPO: reuse visits, not snapshots (36b)

For one task, compute Episode Credit $\hat{A}_ {i}^{\mathrm{ep}}$ across rollouts. Then work backwards through rewards and group **visits**, even at different turn indices, by an Anchor State $s=\phi(h_{i,k})$:

A visit enters the group once, even when its episode visits the same anchor again. The anchor is computed **before** the action. For example, an inspection on turn two and one on turn five can share an anchor; two visits on turn two with different pending edits may require distinct anchors. Compute the population moments of the returns in this group, then carry the resulting score back to the original visit:

```math
G_{i,k}=\sum_{m=k}^{T_i}\gamma^{m-k}r_{i,m},
\qquad \mathcal{G}(s)=\lbrace(j,l):\phi(h_{j,l})=s\rbrace.
```

```math
\hat{A}_{i,k}^{\mathrm{step}}=\frac{G_{i,k}-\bar{G}_{\mathcal{G}(s)}}{\sigma_{\mathcal{G}(s)}+\delta},
\qquad \hat{A}_{i,k}=\hat{A}_{i}^{\mathrm{ep}}+\omega\hat{A}_{i,k}^{\mathrm{step}}.
```

A singleton or constant group adds zero. For visits with returns 0 and 1, the local terms are approximately $-1,+1$. A failed episode with credit $-0.6$ but a locally strong turn gets $-0.6+0.8=0.2$ at $\omega=0.8$. Broadcast only to that turn's action tokens for the clipped update. Setting $\omega=0$ restores episode-only GRPO.

**Does a repeated screen mean the same decision?** With enough representative visits, iterated expectation gives the limiting baseline $b_s=\mathbb{E}[G\mid s]=\mathbb{E}[V^\pi(H)\mid\phi(H)=s]$. Add and subtract the specific history value before standardizing:

```math
\mathbb{E}[G-b_s\mid h,a]=Q^\pi(h,a)-b_s
=A^\pi(h,a)+\underbrace{V^\pi(h)-b_s}_{\text{anchor mismatch}}.
```

The last term vanishes for every history precisely when the anchor preserves the conditional mean return. Suppose two equally frequent histories look identical but have five turns versus one left, with values 0.8 and 0.2. The common baseline 0.5 gives even an average action in the first history a spurious +0.3. More samples estimate that wrong comparison more precisely.

## 4. From Math to Code & Engineering Details

A useful audit is to inspect the actual comparison sets before computing any scores. For one prompt, `leaf_r` and `leaf_ok` index trees and leaves; `G`, `anchor` and `valid` index episodes and turns. The two masks exclude padding before any reduction.

```python
# One leaf per valid slot, including repeated rewards.
leaves = leaf_r.detach()[leaf_ok]
if leaves.numel():
    print("prompt", leaves.mean(), leaves.std(unbiased=False))
for row, ok in zip(leaf_r.detach(), leaf_ok):
    if ok.any():
        print("tree", ok.sum(), row[ok].mean())
# One return per visit, even across different turn indices.
for key in anchor[valid].unique():
    visits = valid & anchor.eq(key)
    values = G.detach()[visits]
    print(key, visits.sum(), values.std(unbiased=False))
```

The two constant trees above should report a pooled standard deviation of about 0.471. For anchors, measure the fraction of valid visits whose group has positive variance. A low fraction can reflect overly specific keys, such as timestamps. A high fraction warrants checking that repeated screens really share permissions, pending edits and remaining budget.

## 5. Hands-On Exercises & Self-Check

### Exercise 36: Identify the scoring unit

[36_agentic_credit.py](../../../exercises/36_agentic_credit.py) · [Tests](../../../tests/test_36_agentic_credit.py) · [Reference](../../../reference/36_agentic_credit.py)

- 36a `tree_branch_advantages`: `[K,S]` to `[K]`. For `[1]` versus `[0,0,0]`, expect `[0.75,-0.25]`. The leaf-weighted sum, not the ordinary sum, is zero.
- 36b `gigpo_advantages`: `returns` is already discounted. Group valid `[B,G,T]` entries within each task, then broadcast `[B,G]` episode advantages. Never let padding inherit them.
- 36c `tree_grpo_advantages`: retain `[B,M,S]`, ignore empty trees. Both 36b and 36c use population std plus `std_eps` and zero padding. Detach all three outputs.

**36d `sample_tree`.** Require positive `max_depth` and at least one root child. Under `no_grad`, visit the distinct IDs returned by `expand(prefix_tuple, generator)` depth-first in their given order. An empty result marks a leaf; never expand at the new-token depth limit. Call `evaluate(tuple)` once per leaf or depth-limited prefix. Return root child IDs `[K]`, zero-padded float32 leaf returns and Boolean mask `[K,S]` by root branch, then the 36a edge advantages `[K]`.

Each child in 36a has a valid leaf. In 36b scale local credit by `step_weight`; singletons retain episode credit. In 36c mask padding (possibly NaN) before computing and adding tree and prompt z-scores. A constant group zeros only its own term. Both 36b and 36c default to `std_eps=1e-6`.

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 36
```

### Self-Check

**Check 1.** With two equal branches, why is the inclusive gradient half the LOO gradient?

<details>
<summary>Show answer</summary>

With two children the inclusive contrast is $Y_1-(Y_1+Y_2)/2=(Y_1-Y_2)/2$, versus $Y_1-Y_2$ for LOO. Multiplication by the same score vector preserves the factor for raw local contrasts.

</details>

**Check 2.** Which term could still reward a uniformly successful tree, and why can't a local split do so?

<details>
<summary>Show answer</summary>

The prompt-wide z-score stays positive if another tree has failures. Every child in a perfect tree has the parent mean of 1, so local contrasts vanish. If the entire prompt is perfect both terms vanish.

</details>

## 6. Summary & Further Reading

- Tree sampling does not imply edge scoring.
- Weight the parent by leaf count; including oneself shrinks equal-size branch contrasts.
- Anchors must preserve return-relevant information. Identical screens can hide different prospects.

Chapter 24 considers histories that rarely recur and estimates values before and after an action.

[Tree-GRPO](https://arxiv.org/html/2509.21240#S3) · [GiGPO](https://arxiv.org/pdf/2505.10978) · [ALGORITHMS.md](../../../ALGORITHMS.md)

---

[Previous · 22](ch22_agentic_mt_grpo.md) · [Tutorial Index](../README.md) · [Next · 24](ch24_agentic_vapo_vineppo.md)
