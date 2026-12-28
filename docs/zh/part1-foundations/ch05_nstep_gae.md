**简体中文** · [English](../../en/part1-foundations/ch05_nstep_gae.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 05 章 · 多步回报与 GAE

> [!NOTE]
> **核心问题**：想让终局奖励传回前面的 token，又不想把整条轨迹的噪声都传回去，怎么办？<br>
> **学习目标**：从多步回报推导 GAE，区分两种偏差，写出能处理窗口边界的倒序递推。<br>
> **先修与练习**：第 03–04 章、等比级数；完成练习 05。<br>
> **预计用时**：50 分钟

## 1. 为什么需要它？一个真实场景

上一章留下了一条奇怪的日志：回答通过了测试，第二个 token 的一步优势却是 $-0.1$。你把最后一步的好消息 $+0.4$ 往前传一半，第二步就变成了 $-0.1+0.5\cdot0.4=+0.1$。**同一份回答，同一份奖励，只换了估计方法，连符号都变了。**

一步 TD 只看一个 token 就把未来交给 Critic；蒙特卡洛则等整份答案写完。假如开头的价值预测还不准，采到的结局又很不稳定，怎么办？我们可以自己决定**沿样本走多远，再切回预测**。广义优势估计（Generalized Advantage Estimation，GAE）只需一次倒扫，就能综合许多种选择。

## 2. 一图看懂与直觉推导

<img src="../../../assets/figures/fig03_td_gae_spectrum.svg" width="100%" alt="从一步 TD 到完整蒙特卡洛回报，GAE 按衰减权重混合不同步长的估计。">

这次看图中央的三条路径。每个方块都是一次选择：在这里停下，借用 Critic 的预测；或者再看一个真实奖励。 $n$ 指定走几步， $\lambda$ 决定不同步长在混合里各占多少。

### 正着算：在三个位置停下来

沿用第 04 章的回答，奖励为 $(0,0,1)$，前缀价值为 $(0.4,0.7,0.6,0)$， $\gamma=1$。从第一个 token 出发，停在三个不同位置，算出的结果也不同：

| 步长 | 观察到的奖励 | 自举值 | 回报 | 减去 0.4 后的优势 |
| --- | --- | ---: | ---: | ---: |
| 1 | 0 | 0.7 | 0.7 | 0.3 |
| 2 | 0 + 0 | 0.6 | 0.6 | 0.2 |
| 3 及以上 | 0 + 0 + 1 | 0 | 1.0 | 0.6 |

取 $\lambda=0.5$，一步的权重为 0.5，两步为 0.25，**剩下的全部权重** 0.25 都归完整回报。混合优势为 $0.5(0.3)+0.25(0.2)+0.25(0.6)=0.35$，加回起点预测，价值目标就是 $0.35+0.4=0.75$。

### 倒着算：让每一步传回一半

还有条捷径。把上一章的 TD Error $(0.3,-0.1,0.4)$ 从右向左读：

1. $\hat{A}_ 3=0.4$
2. $\hat{A}_ 2=-0.1+0.5\cdot0.4=0.1$
3. $\hat{A}_ 1=0.3+0.5\cdot0.1=0.35$

两种算法完全一致。要看清原因，先看中间价值如何抵消，再数一数每项残差究竟在哪些步长里出现。

## 3. 核心数学与算法拆解

### 多步优势只剩首尾两个价值项

记第 $t$ 个 token 之前的预测为 $V_t=V_\phi(S_t)$。对长度为 $T$ 的完整回合，超过 $T$ 的奖励和价值都补零。给定整数 $n\ge1$，先看 $n$ 个奖励，把余下预测折现 $n$ 步，再减去起点价值：

```math
G_t^{(n)}=\sum_{k=0}^{n-1}\gamma^k r_{t+k}+\gamma^n V_{t+n},
\qquad \hat{A}_t^{(n)}=G_t^{(n)}-V_t.
```

设 $\delta_t^V=r_t+\gamma V_{t+1}-V_t$。先展开两步，第一项里的正 $\gamma V_{t+1}$ 会和第二项里的负项抵消：

```math
\delta_t^V+\gamma\delta_{t+1}^V
=r_t+\gamma V_{t+1}-V_t+\gamma r_{t+1}+\gamma^2 V_{t+2}-\gamma V_{t+1}.
```

把数字代回去看得更清楚： $(0.7-0.4)+(0.6-0.7)=0.6-0.4=0.2$。中间预测 0.7 在两个括号里各出现一次，一正一负。

推广到 $n$ 步，把正的价值项下标平移一位，从 1 到 $n-1$ 的各项就都出现了一正一负两次：

```math
\sum_{\ell=0}^{n-1}\gamma^\ell\delta_{t+\ell}^V
=\sum_{\ell=0}^{n-1}\gamma^\ell r_{t+\ell}
+\sum_{j=1}^n\gamma^j V_{t+j}-\sum_{j=0}^{n-1}\gamma^j V_{t+j}
=G_t^{(n)}-V_t.
```

这就是望远镜求和。取 $n=1$ 得到 TD(0) 的误差，取 $n\ge T-t+1$ 得到 $G_t-V_t$。若时域无限但价值有界且 $\gamma\lt 1$，随着 $n$ 增大， $\gamma^n V_{t+n}$ 同样趋于零。

### 从混合步长到累加残差

取 $0\le\lambda\lt 1$，令 $w_n=(1-\lambda)\lambda^{n-1}$。这组几何权重之和为 1。把上面的望远镜恒等式代入 GAE 的定义：

```math
\hat{A}_{t}^{\mathrm{GAE}}=\sum_{n=1}^\infty w_n\hat{A}_{t}^{(n)}
=\sum_{n=1}^\infty w_n\sum_{\ell=0}^{n-1}\gamma^\ell\delta_{t+\ell}^V.
```

隔了 $\ell$ 步的残差，只有在 $n\ge\ell+1$ 时才会出现。它拿到的总权重，正是步长足以走到这里的概率：

```math
\sum_{n=\ell+1}^\infty w_n=(1-\lambda)\lambda^\ell\sum_{j=0}^\infty\lambda^j
=\lambda^\ell.
```

这也解释了两种算法中看起来不同的系数。取 $\lambda=0.5$，**恰好走两步**的权重是 0.25，**至少走两步**的权重却是 0.5。第二个残差属于后者，所以倒扫时乘的是 0.5。

奖励与价值有界时，残差绝对值有上界 $C$。若 $\gamma\lambda\lt 1$，所有贡献的绝对值之和不超过 $C/(1-\gamma\lambda)$，因此可以交换求和次序。完整有限回合的残差到 $T$ 就结束。于是

```math
\hat{A}_{t}^{\mathrm{GAE}}=\sum_{\ell=0}^\infty(\gamma\lambda)^\ell\delta_{t+\ell}^V.
```

提出滞后为零的项，把剩余部分平移一位，就得到完整回答上的倒序递推：

```math
\hat{A}_{t}=\delta_t^V+\gamma\lambda\hat{A}_{t+1},
\qquad \hat{A}_{T+1}=0.
```

$\lambda=0$ 只保留当步 TD 误差。 $\lambda=1$ 要取极限或直接用有限递推，不能硬代进几何权重公式。完整回合上，逐项抵消后得到 MC 优势。

### 哪些 Critic 误差会让策略梯度有偏

先把策略和 Critic 都固定住。现在做一个思想实验：只把起点的价值预测调高 0.1。每个动作的估计优势都会降低 0.1，动作之间的差距却不变。如果改的是某个动作独有的后继预测，结论还成立吗？

固定 $(S_t,A_t)=(s,a)$，记 $e(s)=V_\phi(s)-V^\pi(s)$。将真实回报展开 $n$ 步。根据马尔可夫性，给定 $S_{t+n}$ 后，余下回报的均值就是 $V^\pi(S_{t+n})$。因此

```math
Q^\pi(s,a)=\mathbb{E}_{\pi}\left[
\sum_{k=0}^{n-1}\gamma^k r_{t+k}+\gamma^n V^\pi(S_{t+n})\mid s,a\right].
```

把首尾的精确价值都换成 $V^\pi+e$，只多出两项误差。记条件优势偏差为 $B_n$：

```math
B_n=\mathbb{E}_{\pi}[\hat{A}_{t}^{(n)}\mid s,a]-A^\pi(s,a)
=\gamma^n\mathbb{E}_{\pi}[e(S_{t+n})\mid s,a]-e(s).
```

再对步长取加权平均。起点误差每个步长都有，因此总权重仍为 1：

```math
B_{\mathrm{GAE}}=(1-\lambda)\sum_{n=1}^\infty
\lambda^{n-1}\gamma^n\mathbb{E}_{\pi}[e(S_{t+n})\mid s,a]-e(s).
```

现在乘上 $g_t=\nabla_\theta\log\pi_\theta(A_t\mid S_t)$ 再求平均。由第 03 章可知 $\mathbb{E}[g_t e(S_t)]=0$。对单步 score 项，先不计时间位置的外层折扣，剩余梯度偏差为

```math
\mathbb{E}_{\pi}[g_t(\hat{A}_{t}-A^\pi(S_t,A_t))]
=\mathbb{E}_{\pi}\left[g_t(1-\lambda)\sum_{n=1}^\infty
\lambda^{n-1}\gamma^n e(S_{t+n})\right].
```

这里要分清两件事。即使用 MC，不准的起点预测仍会平移**优势估计**，却不会让期望**策略梯度**有偏。若 Critic 精确，任何 $\lambda$ 下尾项都为零。完整有限轨迹上，非终止误差只有有限项，所以 $\lambda\to1$ 时尾项同样消失。

### 还原 Critic 的 λ-return

每个步长都减去了同一个 $V_t$。权重之和为 1，因此把它加回**未经缩放**的优势，恰好得到加权回报：

```math
Y_t=\hat{A}_{t}+V_t=\sum_{n=1}^\infty w_n G_t^{(n)}=G_t^\lambda.
```

代入优势递推，消去 $-V_t+V_t$，再把 $\hat{A}_ {t+1}$ 换成 $Y_{t+1}-V_{t+1}$：

```math
Y_t=r_t+\gamma V_{t+1}+\gamma\lambda(Y_{t+1}-V_{t+1})
=r_t+\gamma[(1-\lambda)V_{t+1}+\lambda Y_{t+1}].
```

Critic 在下一步预测与下一步目标之间加权，再拟合 $L_V=\frac{1}{2}(V_\phi(S_t)-\mathrm{sg}[Y_t])^2$。只要 $\gamma\lambda\gt 0$，终局反馈就能在一次倒扫中传到第一个 token，不必等每一层都单独更新一次 Critic。

回到第一个 token，先用第二步的优势加回旧价值，得到 $Y_2=0.1+0.7=0.8$。再用上式算 $Y_1=0+1\cdot(0.5\cdot0.7+0.5\cdot0.8)=0.75$。现在，按步长混合、倒扫残差、递推目标三条路都算到了同一个数。

### 在采样窗口内倒扫

下面改用从 0 开始的数组下标，逐行独立计算，全程不追踪梯度。多出的一列价值用于预测窗口之后的回报。即便这个值非零，窗口外也没有可用的**采样残差**。

```text
for each row:
    carry = 0
    for t = T-1 ... 0:
        if terminated[t]:
            next_v = 0
            carry = 0
        else:
            next_v = values[t+1]
        delta = rewards[t] + gamma * next_v - values[t]
        carry = delta + gamma * lam * carry
        advantages[t] = carry
        value_targets[t] = carry + values[t]
return advantages, value_targets
```

每行耗时 $O(T)$，除输出外只需常数空间。想独立核对，可以从每个起点显式累加至多 $n$ 个奖励。遇到终止奖励就收手，否则即使窗口提前用完，也要加上第一个未继续采样的状态价值并折现。

## 4. 工程实战与常见踩坑

> [!WARNING]
> **窗口结束不等于回合终止。** 末步奖励为 0，当前价值 0.4，下一价值 0.7， $\gamma=1$。若只是窗口结束，优势为 0.3、目标为 0.7；若真正终止，则分别为 $-0.4$ 和 0。终止时要同时切断自举和后续残差，不能抹掉即时奖励。窗口未终止时，即使 $\lambda=1$ 也可能保留自举偏差。

> [!TIP]
> **改参数前，先问要改哪件事。** $\gamma$ 折扣真实奖励，改变优化目标； $\lambda$ 调节估计器。减小后者会削弱远处残差，通常能减少采样波动，但更依赖近处预测。即使 $\gamma\lambda$ 相同，优势也未必相同，因为每个 TD Error 内部还用到了 $\gamma$。

> [!TIP]
> **核对目标的单位。** 先构造 Critic 目标，再考虑 Actor 侧的标准化。若顺序颠倒，加回旧价值也无法还原原始奖励尺度下的 λ-return。

## 5. 动手实现与互动自测

**[05_gae.py](../../../exercises/05_gae.py)** · [测试](../../../tests/test_05_gae.py) · [参考实现](../../../reference/05_gae.py)

`gae(rewards, values, terminated, gamma, lam)` 返回无梯度的 `(advantages, value_targets)`，均为 `[B,T]`。奖励和终止标记是 `[B,T]`，价值是 `[B,T+1]`。两个系数都在 `[0,1]` 内。题中没有填充或窗口内的时间上限截断；不要跨行混合或标准化。开头例子的目标应为 `[0.75, 0.8, 1.0]`。

本例应先得到 `advantages=[[0.35,0.1,0.4]]`。把 `values` 的最后一列从 0 改成 9，若最后一步确实标为终止，结果不应改变。

`n_step_returns(rewards, values, terminated, gamma, n)` 返回一个无梯度的 `[B,T]` 张量。`n < 1` 时抛出 `ValueError`。每行每个起点最多走 $n$ 步。实际走了 $h$ 步就遇到未终止的窗口边界时，加的是 $\gamma^h V_{t+h}$，不能按原定步长折扣。真终止则保留当步奖励，停止累加，不用下一价值。

先比较 `n=1` 与 `lam=0` 的目标，再比较 `n>=T` 与 `lam=1` 的目标，别漏掉末尾未终止的窗口。在仓库根目录测试练习实现：

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 5
```

**自测 1** · 还剩三步时，为什么完整回报的权重是 $\lambda^2$ 而非 $(1-\lambda)\lambda^2$？

<details><summary><b>查看参考思路</b></summary>

走到第三步就结束了。所有 $n\ge3$ 的回报相同，因此把它们的权重都给完整回报： $\sum_{n=3}^{\infty}(1-\lambda)\lambda^{n-1}=\lambda^2$ （当 $\lambda\lt1$ 时）。若 $\lambda=1$，取极限得到 1。

</details>

**自测 2** · 采样窗口提前结束时，哪一端的价值误差可能留在期望策略梯度中？

<details><summary><b>查看参考思路</b></summary>

起点误差只依赖当前前缀，乘 score 后平均为零。窗口末端的状态却可能取决于当前动作。即使 $\lambda=1$，走了 $h$ 步后， $\gamma^h e(S_{t+h})$ 仍可能与当前 score 相关。

</details>

## 6. 本章小结与延伸阅读

- 多步优势是折扣 TD 误差之和，中间的价值预测两两抵消。
- GAE 用几何权重混合不同步长，一次倒扫就能算出所有位置的优势和价值目标。
- 真终止切断自举和后续残差；窗口结束只切断后续残差，仍要用边界价值。

**进入第二部分：** 我们已经知道怎样从模型自己的回答里学习。第 06 章回到训练起点，看中期训练和 SFT 如何塑造这份初始策略，又该怎样评估它。

[Schulman et al., GAE, §3](https://arxiv.org/pdf/1506.02438) · [Sutton & Barto, §7.1 and Ch. 12](https://www.andrew.cmu.edu/course/10-703/textbook/BartoSutton.pdf) · [算法与出处](../../../ALGORITHMS.md)

[← 上一章 04 TD 与 Actor-Critic](ch04_value_td_actor_critic.md) · [下一章 06 中期训练、SFT 与评估 →](../part2-post-training/ch06_sft_midtraining.md)
