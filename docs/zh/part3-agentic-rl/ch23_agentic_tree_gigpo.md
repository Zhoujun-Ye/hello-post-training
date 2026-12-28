**简体中文** · [English](../../en/part3-agentic-rl/ch23_agentic_tree_gigpo.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 23 章 · 步骤级信用分配：Tree-GRPO 与 GiGPO

> [!NOTE]
> **核心问题**：找到缺陷、修好、又覆盖，最后失败的三步该怎么分别评价？
>
> **学习目标**：区分叶子、边与访问，算清留一基线的作用，识别锚点错配。
>
> **先修与练习**：第 3、22 章；练习 36。
>
> **预计用时**：45 分钟。

## 1. 问题背景与核心直觉

智能体找到了缺陷，正确修改了代码，却又覆盖了这次修改。最终测试失败，整条轨迹的优势给修改和撤销分配了相同的信用。若要单独评价修改，理想的对照是在相似的排查过程之后做出的另一个决策。一次连文件都没找到的尝试很难提供这种证据。

Tree-GRPO 在采样时从共享前缀分叉，构造可供比较的轨迹。GiGPO（Group-in-Group Policy Optimization）则在已有轨迹中寻找可比的访问记录。两者都用采样回报代替学习得到的价值估计，但比较单位不同：前者给完整的叶轨迹评分，后者按锚点归并访问记录，每次访问都有自己的剩余回报。

## 2. 图解与数值示例

![图 12：左边从共享前缀分叉，右边把不同轨迹对同一锚点的访问归组](../../../assets/figures/fig12_tree_grpo_gigpo.svg)

左图中，两个子节点各有一片叶子，回报分别为 1 和 0，均值为 0.5。减去均值后，两条边的局部差值为 +0.5 和 −0.5。这是练习 **36a 的局部诊断**。练习 36c 的 Tree-GRPO 则将每条完整的叶轨迹放入两个组中评分。

右图的比较无须回滚工作区。三次访问同一锚点的回报为 +1、−1、0，均值为零。GiGPO 将每次访问相对均值的偏差标准化，加权后再加到该轨迹的整局优势上。

复现错误后，保存工作区快照。从这里尝试三个动作，每个动作再续跑两次。叶子记录的是最终验证结果，并非验证器直接给第一个动作打的分。

| 根动作 | 两次终奖 | 子均值 | 减去父均值 0.5 |
| --- | --- | --- | --- |
| 修解析器 | 1, 1 | 1 | +0.5 |
| 检查输入 | 1, 0 | 0.5 | 0 |
| 原样重试 | 0, 0 | 0 | -0.5 |

中间的动作一胜一负，**局部边**的分数为零，两条**完整轨迹**却可以一正一负。至于复现错误这一步是否必要，这次分叉没有提供任何对照，因为所有分支都已经做过了。

## 3. 数学推导与算法原理

| 估计量 | 拿谁作比较 | 分数给谁 |
| --- | --- | --- |
| Tree-GRPO（36c） | 同树、同题的有效叶子 | 完整轨迹 |
| 局部分叉（36a） | 同一父节点下的有效叶子 | 子边 |
| GiGPO（36b） | 同题同锚点的有效访问 | 该轮动作 |

### Tree-GRPO：每片叶子做两次比较（36c）

记 $\mathcal{T}_ j$ 为第 $j$ 棵树的完整轨迹组， $\mathcal{P}$ 为同一提示下所有完整轨迹组成的大组。即使奖励相同，每片采出的叶子也单独计数。用 $\mu_S,\sigma_S$ 表示组 $S$ 的奖励均值与总体标准差，论文公式 6–7 给完整轨迹 $H$ 的分数为

```math
Z_S(H)=\frac{R(H)-\mu_S}{\sigma_S+\delta},
\qquad \hat{A}(H)=Z_{\mathcal{T}_{j}}(H)+Z_{\mathcal{P}}(H),\quad \delta\gt 0.
```

对固定提示，记第 $j$ 棵树的有效叶子数为 $m_j$，总数为 $M=\sum_j m_j$。将提示组中的求和按树拆开，有

```math
\mu_{\mathcal P}=\frac{1}{M}\sum_j m_j\mu_{\mathcal T_j},
\qquad
\sigma_{\mathcal P}^2=\frac{1}{M}\sum_j m_j
\left[\sigma_{\mathcal T_j}^2+(\mu_{\mathcal T_j}-\mu_{\mathcal P})^2\right].
```

推导方差时，将每片叶子相对提示均值的偏差拆成两项：叶子相对树均值的残差，以及树均值相对提示均值的偏移。每棵树内残差之和为零，展开平方后的交叉项随之消失。因此，即使每棵树的内部方差都为零，提示组仍能区分不同树的表现。

若两棵树分别为 `[1,1]` 和 `[0,0,0,0]`，树内项都为零。把叶子合起来，均值为 $1/3$，而非两棵树均值的平均数 $1/2$。忽略极小的稳定项，赢家仍得 $\sqrt{2}$，输家得 $-1/\sqrt{2}$。树形采样改变了样本结构，这条公式的计分单位仍是轨迹。

### 单处分叉：为什么信号会缩小（36a）

设子节点 $v_b$ 下有 $M_b$ 片有效叶子。先求各子树均值，再按叶子数加权，就能还原父节点下所有叶子的均值：

```math
Y_b=\hat{V}(v_b)=\frac{1}{M_b}\sum_{\tau\in\mathcal{L}(v_b)}R(\tau),
\quad \hat{V}(u)=\frac{\sum_b M_bY_b}{\sum_b M_b},
\quad C_b=Y_b-\hat{V}(u).
```

若一个分支有一次成功，另一个分支有三次失败，父均值为 0.25。两个差值 0.75 和 −0.25 按叶子数 1 和 3 加权后，和才为零。一般地，令 $w_b=M_b/\sum_j M_j$，把待评价的分支从基线中单独拆出：

```math
C_b=Y_b-\left(w_bY_b+(1-w_b)\frac{\sum_{j\ne b}M_jY_j}{\sum_{j\ne b}M_j}\right).
```

若有 $B\ge2$ 个等大分支，每个权重都是分支数的倒数。提取公因子后，括号内恰好是留一法的差值：

```math
C_b=\frac{B-1}{B}Y_b-\frac{1}{B}\sum_{j\ne b}Y_j
=\frac{B-1}{B}\left(Y_b-\frac{\sum_{j\ne b}Y_j}{B-1}\right)
=\frac{B-1}{B}C_b^{\mathrm{LOO}}.
```

一个分支的均值每提高一分，它自己的基线也会提高 $1/B$ 分。要将这个代数关系用于期望梯度，还需假设各分支的续采次数固定，续采回报无偏，且不按结果筛选样本。

为什么要留一法（leave-one-out）？固定 $h=h_u$，在同一环境下，用 $\pi=\pi_{\theta_{\mathrm{old}}}$ 独立采样各兄弟动作及后续子树。令 $g_b$ 为旧参数处的 $\nabla_\theta\log\pi_\theta(a^{(b)}\mid h)$。动作概率之和为 1，求导得 $\nabla_\theta 1=0$，所以这个对数梯度的期望为零。对 $j\ne b$ 有

```math
\mathbb{E}[Y_jg_b\mid h]=\mathbb{E}[Y_j\mid h]\mathbb{E}[g_b\mid h]=0,
\qquad \mathbb{E}[Y_b\mid h,a^{(b)}]=Q^\pi(h,a^{(b)}).
```

对剩下的自身项，先给定采到的动作求期望。利用同一个零均值恒等式，还可以减去 $V^\pi(h)$ 而不改变结果：

```math
\mathbb{E}[C_bg_b\mid h]
=\frac{B-1}{B}\mathbb{E}[(Q^\pi(h,a^{(b)})-V^\pi(h))g_b\mid h].
```

因此 LOO 恢复了精确的条件策略梯度。这一证明针对**未标准化的局部差值**，不能直接套到 36c 的两个随机标准化项上。共享前缀的好处也能算出来：把 $R$ 拆成 $(R-V^\pi(h))+V^\pi(h)$，前一项的条件均值为零，交叉项消失：

```math
\mathrm{Var}(R\mid x)=
\mathbb{E}[\mathrm{Var}(R\mid h)\mid x]
+\mathrm{Var}(V^\pi(h)\mid x).
```

兄弟分支作差抵消了共同起点的价值，条件方差中仍有后续动作和工具随机性的影响。还要区分独立采样与树展开：若强制各分支动作互异，样本未必是从策略独立抽取的。此时差值的代数关系依旧成立，期望梯度的结论却需要另行验证采样假设。

### GiGPO：复用访问记录，不用快照（36b）

先在同一任务的轨迹之间算出 Episode Credit $\hat{A}_ {i}^{\mathrm{ep}}$。再倒推每轮剩余回报，按 Anchor State $s=\phi(h_{i,k})$ 归并**访问记录**，不要求轮次相同：

每次访问单独计数，同一轨迹重复到访也不合并。锚点取自动作**之前**的历史。第二轮与第五轮的检查可能属于同一组；两次同在第二轮的检查，若尚未提交的改动不同，反而可能需要分组。计算组内剩余回报的均值和总体标准差后，再把分数写回原来的访问位置：

```math
G_{i,k}=\sum_{m=k}^{T_i}\gamma^{m-k}r_{i,m},
\qquad \mathcal{G}(s)=\lbrace(j,l):\phi(h_{j,l})=s\rbrace.
```

```math
\hat{A}_{i,k}^{\mathrm{step}}=\frac{G_{i,k}-\bar{G}_{\mathcal{G}(s)}}{\sigma_{\mathcal{G}(s)}+\delta},
\qquad \hat{A}_{i,k}=\hat{A}_{i}^{\mathrm{ep}}+\omega\hat{A}_{i,k}^{\mathrm{step}}.
```

单例组或常数组的局部项为零。若两次访问回报为 0 和 1，局部项约为 $-1,+1$。即使失败轨迹的整局优势为 $-0.6$，其中表现较好的那一轮在 $\omega=0.8$ 时仍可得到 $-0.6+0.8=0.2$。做裁剪更新时只广播给该轮动作 token。令 $\omega=0$ 就回到只看整局的 GRPO。

**相同画面等于相同决策点吗？** 当代表性访问足够多时，由迭代期望可得极限基线 $b_s=\mathbb{E}[G\mid s]=\mathbb{E}[V^\pi(H)\mid\phi(H)=s]$。在标准化之前，加减当前历史的价值：

```math
\mathbb{E}[G-b_s\mid h,a]=Q^\pi(h,a)-b_s
=A^\pi(h,a)+\underbrace{V^\pi(h)-b_s}_{\text{anchor mismatch}}.
```

末项处处为零的条件是锚点保留了回报的条件均值。假设两个历史画面相同、出现频率相等，却分别剩五轮和一轮，价值为 0.8 和 0.2。共用基线 0.5 后，第一个历史里表现平平的动作也会凭空多得 0.3。多采样只会把这个不恰当的基线估得更准。

## 4. 从公式到代码与工程细节

在计算分数之前，可以先核对实际进入各组的样本。对同一提示，`leaf_r` 和 `leaf_ok` 的两维依次为树和叶子；`G`、`anchor` 和 `valid` 的两维依次为轨迹和轮次。两种掩码都在归约前排除填充。

```python
# 每个有效位置计一片叶子，相同奖励也分别计数。
leaves = leaf_r.detach()[leaf_ok]
if leaves.numel():
    print("prompt", leaves.mean(), leaves.std(unbiased=False))
for row, ok in zip(leaf_r.detach(), leaf_ok):
    if ok.any():
        print("tree", ok.sum(), row[ok].mean())
# 每次访问计一个剩余回报，允许轮号不同。
for key in anchor[valid].unique():
    visits = valid & anchor.eq(key)
    values = G.detach()[visits]
    print(key, visits.sum(), values.std(unbiased=False))
```

上例中两棵常数树合并后，总体标准差约为 0.471。对锚点，可统计所在组方差为正的访问占有效访问的比例。比例低可能是时间戳等字段让分组过细；比例高时仍需抽查，确认相同画面背后的权限、未提交改动和剩余预算确实可比。

## 5. 配套练习与思考题

### 练习 36：先确定分数的单位

[36_agentic_credit.py](../../../exercises/36_agentic_credit.py) · [测试](../../../tests/test_36_agentic_credit.py) · [参考实现](../../../reference/36_agentic_credit.py)

- 36a `tree_branch_advantages`：从 `[K,S]` 到 `[K]`。用 `[1]` 对比 `[0,0,0]`，应得 `[0.75,-0.25]`。为零的是按叶子数加权的和，不是普通和。
- 36b `gigpo_advantages`：`returns` 已折扣。在每个任务内对 `[B,G,T]` 的有效位置分组，再广播 `[B,G]` 的整局优势，别让填充位置也分到分数。
- 36c `tree_grpo_advantages`：保持 `[B,M,S]`，忽略空树。36b、36c 都用总体标准差加 `std_eps`，填充位置输出零。三个函数的结果都要脱离计算图。

**36d `sample_tree`。** 要求 `max_depth` 为正且根至少有一个孩子。在 `no_grad` 下调用 `expand(prefix_tuple, generator)`，按返回的互异 ID 顺序深度优先遍历。返回为空即叶子；达到新增 token 深度上限就不再展开。每个叶子或到限前缀只调用一次 `evaluate(tuple)`。依次返回根孩子 ID `[K]`、按根分支补零的 float32 叶回报与布尔掩码 `[K,S]`、36a 的局部优势 `[K]`。

36a 每个孩子至少有一片有效叶。36b 用 `step_weight` 缩放局部项，单例只保留整局优势。36c 先屏蔽填充（可能是 NaN），再分别算树内和题内标准分，相加时常数组只清零自身项。36b、36c 的 `std_eps` 默认均为 `1e-6`。

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 36
```

### 互动自测

**自测 1。** 两个等大分支时，为什么包含自身的基线让梯度只剩 LOO 的一半？

<details>
<summary>查看解答</summary>

两个孩子时，含自身的差是 $Y_1-(Y_1+Y_2)/2=(Y_1-Y_2)/2$；留一差是 $Y_1-Y_2$。乘同一得分向量后仍差一倍，结论限于未标准化的局部差。

</details>

**自测 2。** 哪个项还能奖励一棵全胜的树？为什么局部分叉做不到？

<details>
<summary>查看解答</summary>

若同题其他树有失败，题目级标准分仍为正。全胜树内部每个子均值都等于父均值 1，局部差只能为零；若同题全胜，两项都为零。

</details>

## 6. 本章小结与延伸阅读

- 树形采样不等于逐边打分。
- 父均值按叶子数加权；等大分支中，自身参与会缩小局部差。
- 锚点应保留影响未来回报的信息，重复画面未必可比。

第 24 章讨论历史很少重复时，如何估计动作前后的价值。

[Tree-GRPO](https://arxiv.org/html/2509.21240#S3) · [GiGPO](https://arxiv.org/pdf/2505.10978) · [ALGORITHMS.md](../../../ALGORITHMS.md)

---

[上一章 · 22](ch22_agentic_mt_grpo.md) · [教程目录](../README.md) · [下一章 · 24](ch24_agentic_vapo_vineppo.md)
