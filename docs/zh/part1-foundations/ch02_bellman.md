**简体中文** · [English](../../en/part1-foundations/ch02_bellman.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 02 章 · Bellman 方程

> [!NOTE]
> **核心问题**：只向前看一步，怎样算出整段回答的价值？<br>
> **学习目标**：手算一次 Bellman 回推，区分评估与控制，证明折扣下的收敛性。<br>
> **先修与练习**：第 01 章、矩阵乘法和等比级数；纸笔推演。<br>
> **预计用时**：30 分钟

## 1. 为什么需要它？一个真实场景

代码助手写完了主循环，还没处理空数组。此时它可以输出 EOS 交卷，也可以再补一行。你想知道改掉「过早交卷」的习惯能提高多少分。同事递给你一份缓存：每个下一步前缀都有一个续写分数。还需要为每个前缀重新跑测试吗？

先问清缓存里的分数是谁写下去能拿到的。**照旧写**和**从此每步都选最优**，回答的是两个不同的问题。把眼前的奖励与缓存里的后续价值合起来，就做了一次 Bellman 回推（backup）。

## 2. 一图看懂与直觉推导

在 $s$，模型可以立即交卷拿 0.6 分，也可以继续，眼前得 0 分，到达 $u$ 后唯一的动作会拿 1 分并结束。设 $\gamma=0.9$，当前策略有 0.75 的概率立即交卷。

```mermaid
flowchart LR
    S["V(s)"] --> F["Q(s, a): 交卷"]
    S --> C["Q(s, a): 继续"]
    F --> T["V(s') = 0"]
    C --> U["V(s') = V(u) = 1"]
    class S,T,U state
    class F,C action
    classDef state fill:#e5f6f3,stroke:#14675e,color:#102e31,stroke-width:2px
    classDef action fill:#e8f1ff,stroke:#28568b,color:#142f50,stroke-width:2px
```

**从左往右看选择，从右往左算分数。** 左边是尚未选择的前缀，中间固定一个动作，右边是执行动作后的状态。图中右上角的 0 是交卷后还剩的价值，交卷那一步的 0.6 分另算。

1. **填右栏。** 终点没有下一步，价值为 0。 $u$ 只剩一个得 1 分的动作，所以 $V^\pi(u)=1$。
2. **填中栏。** 交卷值 $0.6+0.9\cdot0=0.6$，继续值 $0+0.9\cdot1=0.9$。
3. **填左栏。** 评估当前策略，得到 $0.75(0.6)+0.25(0.9)=0.675$。最优控制取较大值 0.9。此处后续没有选择，所以只改第一步就能多得 $0.9-0.675=0.225$。

假如缓存一开始全是零呢？把每一轮的旧表盖上一张透明纸，在纸上写新值，不许偷看刚写的数字。这就是同步价值迭代。

| 最优回推轮次 | $V_k(u)$ | $V_k(s)$ | 这一轮在 $s$ 看到了什么 |
| --- | ---: | ---: | --- |
| 0 | 0 | 0 | 初值 |
| 1 | 1 | 0.6 | $V_1(s)=0.6$，此时读的是旧的 $V_0(u)$ |
| 2 | 1 | 0.9 | 终于读到 $V_1(u)=1$ |

## 3. 核心数学与算法拆解

### Bellman 期望方程

把回报的首项提出，余项令 $m=k-1$。此时还没求期望，等式对每条轨迹都成立：

```math
G_t=R_{t+1}+\gamma\sum_{m=0}^{T-t-2}\gamma^m R_{t+m+2}
=R_{t+1}+\gamma G_{t+1},\qquad G_T=0.
```

这一步没有用到策略的好坏。它只是把同一串账单分成「现在付」和「以后付」两部分，后者整体晚一步，所以多乘一次折扣。

固定 $(s,a)$ 后求期望。第一项变成 $r(s,a)$。第二项先按 $S_{t+1}=s'$ 分组：根据马尔可夫性，知道后继状态后，更早的历史不再改变后续回报的条件均值，因此组内均值是 $V^\pi(s')$。

```math
Q^\pi(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s').
```

对**当前**动作取平均，得到状态价值方程；把后继价值按**下一个**动作展开，得到动作价值方程：

```math
V^\pi(s)=\sum_a\pi(a\mid s)\left[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')\right].
```

```math
Q^\pi(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\sum_b\pi(b\mid s')Q^\pi(s',b).
```

生成文本时，选好 token 就确定了新前缀。若奖励也确定，只需对 token 抽样取平均：

```math
V^\pi(x,y_{\lt t})=\mathbb{E}_{y_t\sim\pi(\cdot\mid x,y_{\lt t})}
[r_t+\gamma V^\pi(x,y_{\le t})].
```

当 $\gamma=1$ 且中途没有奖励时，结算前的前缀价值构成鞅（martingale）：下一步预测可以大幅跳动，但条件均值等于当前预测。结算那一步要算上奖励，终止状态本身已没有剩余价值。

### 有限表格中的精确解

按策略对奖励和转移求平均。把终止状态写成零奖励的吸收态，那么 $P^\pi$ 每行之和都是 $\sum_a\pi(a\mid s)\cdot 1=1$。

```math
r^\pi(s)=\sum_a\pi(a\mid s)r(s,a),\qquad
P^\pi(s,s')=\sum_a\pi(a\mid s)P(s'\mid s,a).
```

```math
V^\pi=r^\pi+\gamma P^\pi V^\pi
\quad\Longleftrightarrow\quad (I-\gamma P^\pi)V^\pi=r^\pi.
```

在小例子里， $s$ 这一行可以直接读成 $V^\pi(s)=0.45+0.9\cdot0.25 V^\pi(u)$。其中 $0.45=0.75\cdot0.6$ 是期望即时奖励，只有四分之一的概率能到达 $u$。把 $V^\pi(u)=1$ 代回，还是 0.675。

为什么 $\gamma\lt 1$ 时可逆？记 $M=\gamma P^\pi$。矩阵元素非负，最大绝对行和 $\Vert P^\pi\Vert_\infty=1$，故 $\Vert M^k\Vert_\infty\le\gamma^k$。展开乘积，中间各次幂正负抵消：

```math
(I-M)\sum_{k=0}^{N-1}M^k=I-M^N.
```

级数绝对收敛，且 $M^N$ 趋于零。这样得到的 Neumann 级数还有直观含义：第 $k$ 项正是经过 $k$ 次转移后那一步的期望奖励折现值。

```math
V^\pi=(I-\gamma P^\pi)^{-1}r^\pi
=\sum_{k=0}^\infty(\gamma P^\pi)^k r^\pi.
```

### 最优性与不动点

在有限折扣 MDP 中，记所有策略能达到的最大价值为 $V^{\star},Q^{\star}$。任何策略的平均都满足 $V^\pi(s)\le\max_a Q^\pi(s,a)\le\max_a Q^{\star}(s,a)$。反过来，第一步选使 $Q^{\star}$ 最大的动作，往后遵循最优策略，就能达到这个上界。因此 $V^{\star}(s)=\max_a Q^{\star}(s,a)$。代回一步展开式，得到两条最优方程：

```math
V^{\star}(s)=\max_a\left[r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^{\star}(s')\right].
```

```math
Q^{\star}(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\max_b Q^{\star}(s',b).
```

注意最大值的位置：下一步可以看见后继状态后再选动作。为方便迭代，定义 $F_V(s,a)=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V(s')$。对任意候选价值表，两个 Bellman 算子分别为

```math
(\mathcal{T}^\pi V)(s)=\sum_a\pi(a\mid s)F_V(s,a),\qquad
(\mathcal{T}^{\star} V)(s)=\max_a F_V(s,a).
```

### 初值都猜错了，为什么还能收敛？

想象两张表，最离谱的一格相差 10 分。折扣为 0.9 时，一次回推后差距最多 9 分。难点是两张表可能选出不同的最优动作。

**压缩性证明。** 令 $d=\Vert U-V\Vert_\infty=\max_s|U(s)-V(s)|$。两表相减时即时奖励抵消，概率加权平均不会放大最大误差，因此逐项有 $|F_U-F_V|\le\gamma d$。再做一次平均仍满足上界。即使最优动作发生切换，取最大也不会放大误差：先写 $f(a)\le\max_b g(b)+\max_b|f(b)-g(b)|$，左边取最大，再交换 $f,g$，即得

```math
|\max_a f(a)-\max_a g(a)|\le\max_a|f(a)-g(a)|.
```

于是两个算子都满足 $\Vert\mathcal{T}U-\mathcal{T}V\Vert_\infty\le\gamma d$。有限维表格空间完备，当 $\gamma\lt 1$ 时，由 Banach 不动点定理，各自存在唯一解 $W$ （即 $V^\pi$ 或 $V^{\star}$）。每轮同步更新都和 $\mathcal{T}W=W$ 比较，反复代入就有：

```math
\Vert V_k-W\Vert_\infty\le\gamma\Vert V_{k-1}-W\Vert_\infty
\le\gamma^k\Vert V_0-W\Vert_\infty.
```

**价值迭代（Value Iteration）**，采用同步更新，容差为正：

```text
V = zeros(states)
repeat:
    for s in nonterminal_states:
        new[s] = max_a F_V(s, a)
    new[terminal_states] = 0
    change = max_s abs(new[s] - V[s])
    V = copy(new)
until change < tolerance
for s in nonterminal_states:
    policy[s] = argmax_a F_V(s, a)
return V, policy
```

## 4. 工程实战与常见踩坑

> [!WARNING]
> **求逆时报矩阵奇异？先查折扣和终点。** $\gamma=1$ 时，上面的严格压缩性不再成立。有长度上限的前缀树可以固定终点值，再逐层倒推，每层都由下一层唯一确定。不要在折扣为 1 时直接对包含吸收态的完整系统求逆。

> [!TIP]
> **准备建表前，先估算规模。** 设状态数为 $n$、动作数为 $m$，稠密线性求解约需 $O(n^3)$，稠密扫描一轮需 $O(n^2m)$。即使拼接转移很便宜，单个提示词也可能展开成 $|\mathcal{V}|^T$ 条长度为 $T$ 的序列。采样和价值函数近似让我们不必存整棵树。

> [!TIP]
> **第一轮就算出了 0.9？** 打印读取的后继值。若先写回了 `u`，再计算 `s`，就做成了原地更新。它可以更快，但不能再逐轮对照上面的同步表。

## 5. 动手实现与互动自测

本章只需阅读。把开头的折扣改成 $\gamma=0.5$，分别尝试同步更新和先原地更新 $u$。

从零表开始，第一轮同步回推给「继续」估了 0 分，先更新 $u$ 则估了 0.5 分。两种顺序最后都选 0.6 分的「交卷」。只看获胜动作的价值，会错过这次差异。

**自测 1** · 折扣取多少时两个动作恰好打平？

<details><summary><b>查看参考思路</b></summary>

继续的价值为 $\gamma\cdot1$，立即交卷得 0.6，所以 $\gamma=0.6$ 时打平。低于这个值就更愿意立即交卷。

</details>

**自测 2** · 既然前缀价值是鞅，为何某个 token 仍能提高价值？

<details><summary><b>查看参考思路</b></summary>

鞅约束的是条件平均，不是每条路径。第 01 章的例子里，75% 的概率上升 0.1，25% 的概率下降 0.3，平均变化为零。这里要求不折扣、这一步没有奖励。

</details>

## 6. 本章小结与延伸阅读

- 回报可以拆成当步奖励与折扣后的剩余回报。对它求条件期望，就得到 Bellman 方程。
- 策略评估按动作概率加权，最优控制选最大值。两者都要对环境转移求平均。
- 折扣小于 1 时，回推会压缩最大误差；有限前缀树也可以从终点逐层倒推。

**下一章：** 词表太大，连一层的动作价值也算不完。只拿到一次采样和一个分数，能不能直接更新策略？

[Sutton & Barto, Ch. 3–4](https://www.andrew.cmu.edu/course/10-703/textbook/BartoSutton.pdf) · [算法与出处](../../../ALGORITHMS.md)

[← 上一章 01 强化学习基础](ch01_fundamentals.md) · [下一章 03 策略梯度与基线 →](ch03_policy_gradient_baselines.md)
