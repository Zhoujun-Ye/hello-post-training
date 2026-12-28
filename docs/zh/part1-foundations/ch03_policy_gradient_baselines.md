**简体中文** · [English](../../en/part1-foundations/ch03_policy_gradient_baselines.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 03 章 · Policy Gradient、REINFORCE 与 Baseline

> [!NOTE]
> **核心问题**：测试程序不可导，模型如何从一次通过或失败中学习？<br>
> **学习目标**：推导 REINFORCE，区分无偏与低方差，完成一次采样、回放和更新。<br>
> **先修与练习**：第 01–02 章、链式法则、PyTorch 自动求导；练习 01–04。<br>
> **预计用时**：70 分钟

## 1. 为什么需要它？一个真实场景

你把代码助手接上测试器。第一份程序全过，第二份越界。你把两个分数装成张量，调用 `backward()`，却发现计算图根本没连到模型。先别重写测试器。生成时还有一条记录值得翻出来：模型当初有多大把握写出这些 token？

单元测试只返回通过或失败。测试程序没法求导，抽到的 token ID 也没法求导。但有个量**可以求导**：模型给这份回答分配的概率。REINFORCE 正是从这里入手，直接更新预训练或 SFT 策略，不必先为整个词表拟合动作价值表。

每个 token 的对数概率梯度该乘上什么数？我们依次推导整条轨迹的回报、从当前步开始的 Reward-to-Go，以及减掉基线（Baseline）的回报。它们可以给出相同的期望梯度，单次更新却大不相同。

## 2. 一图看懂与直觉推导

### 四个动作：减去 10，为什么方向没变？

<img src="../../../assets/figures/fig02_policy_gradient_baseline.svg" width="100%" alt="四个等概率动作的回报为 8、9、11、12。减去基线 10 后，logit 梯度的总方差从 76.25 降至 1.25。">

1. 四个动作等概率，平均回报是 $(8+9+11+12)/4=10$。把这个已知的常数当基线，权重变为 $(-2,-1,1,2)$。
2. 只看第一个 logit。抽中动作 1 时，对数概率对它的导数为 $1-0.25=0.75$；抽中其余动作时均为 $-0.25$。原来的平均更新是 $(8\cdot0.75-32\cdot0.25)/4=-0.5$。
3. 减掉 10 后，平均更新是 $(-2\cdot0.75-2\cdot0.25)/4=-0.5$。同一个方向、同一个大小，估计时却不再需要用几个很大的数互相抵消。

图里的方差是**四个 logit 梯度分量的方差之和**，不是回报的方差。先记下 76.25 和 1.25，推导最优基线时我们会把它们算出来。

### 两个动作：失败也能给出正确的梯度

先看只有一个 token 的回答。正确选项概率 $p=0.8$，由一个 logit $z$ 控制， $p=1/(1+\exp(-z))$。分别对两个选项的对数概率求导，得到分数函数（score） $1-p$ 和 $-p$。

| 结果 | 概率 | $R$ | $g$ （score） | $Rg$ | $(R-0.2)g$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 通过 | 0.8 | 1 | 0.2 | 0.2 | 0.16 |
| 失败 | 0.2 | 0 | −0.8 | 0 | 0.16 |

后两列按概率加权都得到 $0.16=p(1-p)$，恰好是期望奖励的导数。最后一列更特别，**每一次抽样**都给出精确答案。明明平均奖励是 0.8，为什么最好的基线却是 0.2？留意失败时 score 的绝对值有多大。

## 3. 核心数学与算法拆解

### 对分布求导

从 1 开始编号，令 $s_t=(x,y_{\lt t})$。先假设奖励函数本身不显含策略参数，回答长度有上限， $0\lt \gamma\le1$。我们要最大化

```math
J(\theta)=\mathbb{E}_{x\sim\mathcal{D},\ y\sim\pi_\theta(\cdot\mid x)}[R(x,y)],
\qquad R(x,y)=\sum_{k=1}^T\gamma^{k-1}r_k.
```

对正的似然有 $\nabla_\theta f=f\nabla_\theta\log f$。固定 $x$，逐项使用这个恒等式。取对数把第 01 章的概率连乘变成求和，记各 token 的 score 为 $g_t=\nabla_\theta\log\pi_\theta(y_t\mid s_t)$：

```math
\nabla_\theta\sum_y\pi_\theta(y\mid x)R(x,y)
=\sum_y\pi_\theta(y\mid x)R(x,y)\sum_t g_t
=\mathbb{E}\left[\sum_t\sum_k\gamma^{k-1}g_t r_k\mid x\right].
```

这里有两个求和下标。 $t$ 指「动哪个 token 的概率」， $k$ 指「拿哪一步的奖励来加权」。把它们排成一张表，先划掉不可能存在因果关系的格子。

### 用因果性去掉过去的奖励

固定前缀后，概率之和恒为 1，所以 score 的条件均值为零：

```math
\mathbb{E}[g_t\mid s_t]=\sum_{v\in\mathcal{V}}\pi_\theta(v\mid s_t)
\nabla_\theta\log\pi_\theta(v\mid s_t)
=\nabla_\theta\sum_v\pi_\theta(v\mid s_t)=0.
```

当 $k\lt t$ 时，先把所有后缀求和，它们的条件概率之和为 1。此时前缀已经确定了 $r_k$，所以 $\mathbb{E}[g_t r_k]=\mathbb{E}[r_k\mathbb{E}[g_t\mid s_t]]=0$。单条轨迹上这些乘积未必是零，留下它们只会引入过去奖励的波动。对剩余项拆出 $\gamma^{k-1}=\gamma^{t-1}\gamma^{k-t}$，再对提示词取平均，得到 **token 级策略梯度定理**：

```math
G_t=\sum_{k=t}^T\gamma^{k-t}r_k,\qquad
\nabla_\theta J=\mathbb{E}\left[\sum_{t=1}^T\gamma^{t-1}g_t G_t\right].
```

拿两个 token 试一试。展开后有四项，只有 $g_2 r_1$ 的期望因果上必然为零。剩下 $g_1(r_1+\gamma r_2)+\gamma g_2 r_2$，第二步前面的折扣不能丢。

奖励为 $(2,4)$、 $\gamma=0.5$ 时，Reward-to-Go 是 $(4,4)$，梯度权重却是 $(4,2)$。若只有终局奖励且 $\gamma=1$，所有 token 共享一个结果，但各自的梯度向量依然不同。

### 减去不依赖当前动作的基线

只看前缀的数满足 $\mathbb{E}[g_t b(s_t)\mid s_t]=b(s_t)\mathbb{E}[g_t\mid s_t]=0$。再对前缀求平均仍为零。因此把 $G_t$ 换成 $G_t-b(s_t)$ 不改变期望梯度。取 $b=V^\pi$ 时，给定 $(s_t,y_t)$ 后，新权重的条件均值恰好是 $Q^\pi(s_t,y_t)-V^\pi(s_t)=A^\pi(s_t,y_t)$。

要实现梯度上升 $\theta\gets\theta+\alpha\hat{g}$，可以固定当前策略采出的样本，最小化下面的代理损失。停止梯度 $\mathrm{sg}$ 保留数值但截断求导路径。令 $b=0$ 就是基础版 REINFORCE。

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

回到开头断掉的计算图。采样决定了要给哪些 token 打分，回放则重新计算这些固定 token 的对数概率。梯度沿回放这条路径走，测试器只提供权重。

### 哪个基线最能降低方差

固定一个状态和一步决策，记 $h=g(G-b)$， $w=\Vert g\Vert_2^2$。各参数方向的方差之和，即条件协方差矩阵的迹，为 $\mathbb{E}[\Vert h\Vert_2^2\mid s]-\Vert\mathbb{E}[h\mid s]\Vert_2^2$。第二项与 $b$ 无关，只需对第一项求导：

```math
\frac{d}{db}\mathbb{E}[w(G-b)^2\mid s]
=2b\mathbb{E}[w\mid s]-2\mathbb{E}[wG\mid s].
```

二阶导数为 $2\mathbb{E}[w\mid s]$。当它为正时，唯一最优解及其与价值基线的差为

```math
b^{\star}(s)=\frac{\mathbb{E}[wG\mid s]}{\mathbb{E}[w\mid s]},\qquad
b^{\star}(s)-V^\pi(s)=\frac{\mathrm{Cov}(w,G\mid s)}{\mathbb{E}[w\mid s]}.
```

**核对图中的两个数。** 四动作例子里，每个 score 的平方范数都是 $0.75^2+3\cdot0.25^2=0.75$，所以最优基线就是均值 10。平均梯度为 $(-0.5,-0.25,0.25,0.5)$，平方范数为 0.625。居中前后，权重的二阶矩分别为 102.5 和 2.5。代入协方差的迹，得到 $0.75\cdot102.5-0.625=76.25$ 和 $0.75\cdot2.5-0.625=1.25$。

**再看通过与失败。** 二选一的例子里，比值是 $0.032/0.16=0.2$。失败样本的梯度大，给它配错权重的代价也更高。逐样本计算大模型梯度范数很贵，因此常用学习得到的前缀价值做基线，但它不一定是方差最小的选择。

### 同一道题的多份答案如何互相参照

同一个提示词独立抽 $B\ge2$ 份回答。固定其余回答，它们的留一均值（LOO） $\bar{R}_ {-i}$ 在给定提示词后与第 $i$ 份回答独立，因此可以用零均值证明。若把自己也算进来，便有

```math
R_i-\bar{R}=R_i-\frac{R_i+(B-1)\bar{R}_{-i}}{B}
=\frac{B-1}{B}(R_i-\bar{R}_{-i}).
```

期望序列梯度也按同一比例缩小。两份奖励为 1 和 0，包含自身时权重为 $\pm0.5$，留一则是 $\pm1$。另一个便宜的做法是标量 EMA：先用旧基线算权重，**再**更新 $b\gets\beta b+(1-\beta)\bar{R}$， $\beta$ 常取 0.9 到 0.999。代价是无法区分题目难度和前缀位置。

## 4. 工程实战与常见踩坑

> [!WARNING]
> **权重为正，概率也可能下降。** 记序列 score 为 $g_i$，沿 $\eta\sum_j w_jg_j$ 更新，一阶展开如下。共享参数使其他样本的梯度有机会抵消自身项。即使某个偏移量在期望中消失，它仍会影响有限批次的更新。

```math
\Delta\log\pi_\theta(y_i\mid x_i)\approx
\eta w_i\Vert g_i\Vert_2^2+\eta\sum_{j\ne i}w_j g_i^\top g_j.
```

> [!WARNING]
> **检查基线的数据来源。** 对包含自身的均值做 detach 并不能创造统计独立性。同样，在本批样本上拟合最优基线适合做诊断，不能据此声称本批梯度无偏。

> [!TIP]
> **除了通过率，也比较两组的平均 score。** 二元奖励方差 $p(1-p)$ 在通过率为 0.5 时最大。对 $0\lt p\lt 1$，按成败拆开序列 score $g$ 就能看出，有对比未必有学习方向。两组均值相同则梯度为零。若 $p=0$ 或 $1$，精确居中后每个样本都为零，错误的常数基线却仍可能留下噪声。

```math
\mathbb{E}[(R-p)g\mid x]=p(1-p)
\left(\mathbb{E}[g\mid x,R=1]-\mathbb{E}[g\mid x,R=0]\right).
```

## 5. 动手实现与互动自测

**[01_returns.py](../../../exercises/01_returns.py)** · [测试](../../../tests/test_01_returns.py) · [参考实现](../../../reference/01_returns.py)

`discounted_returns` 逐行倒扫无填充的 `[B,T]`。窗口末端未终止时，从 `[B]` 的 `bootstrap` 起算；遇到终止转移，保留当步奖励，丢掉后续累积量。返回值不带梯度。

**[02_response_log_probs.py](../../../exercises/02_response_log_probs.py)** · [测试](../../../tests/test_02_response_log_probs.py) · [参考实现](../../../reference/02_response_log_probs.py)

给定 `[B,T,V]` 的 `logits`、`[B,T]` 的 `input_ids` 和布尔 `response_mask`，返回可微的 `[B,T]`。`response_log_probs` 按 token ID 对齐输出：第 `t-1` 列 logits 预测第 `t` 列。计入 EOS，首列、提示词、填充和空回答都应精确为零。先选有效预测，**再**做 log-softmax，避免未用位置的非有限值污染梯度。FP16/BF16 提升到 FP32，其他类型保持不变。

**[03_reinforce.py](../../../exercises/03_reinforce.py)** · [测试](../../../tests/test_03_reinforce.py) · [参考实现](../../../reference/03_reinforce.py)

`reinforce_loss` 用截断梯度的终局奖励减去外部标量，回答内有效对数概率求和，回答间求平均，不除以回答长度。每行至少一个有效 token，只有有效 `log_probs` 接收梯度，不能用本批奖励拟合损失中的基线。

另外两个诊断函数接收 `[N]` 的奖励和 `[N,D]` 的 score 向量。`optimal_baseline` 返回无梯度的加权标量（score 全零时返回零）。`centered_gradients` 依次返回包含自身和留一的平均上升向量，均不带梯度；样本不足两个时抛出 `ValueError`。

**[04_reinforce_step.py](../../../exercises/04_reinforce_step.py)** · [测试](../../../tests/test_04_reinforce_step.py) · [参考实现](../../../reference/04_reinforce_step.py)

独立实现 `reinforce_step`，不导入前面几题。关掉 Actor 的 dropout。把一次更新分成四段，每段都可以单独核对：

1. **检查输入。** `prompt_ids` 为整数 `[B,P]`。采样前，若 `group_size`（`G`）或 `max_new_tokens`（`T`）小于 1，或 `temperature`（默认 1.0）非正或非有限，抛出 `ValueError`。必传布尔关键字参数 `attention_mask`，形状为 `[B,P]`，只允许左填充，拒绝空行和中间有缺口的提示。
2. **无梯度采样。** 每条提示词连续重复 `G` 次。每步按原顺序仅对未结束行前向，用 `torch.multinomial(probs, 1, generator=generator)` 抽样，全部结束即停。保留首个 EOS 0，其后补零至 `T`，填充位置的 mask 为假。冻结生成时的旧对数概率。
3. **只评分一次。** 对 `[B,G,T]` 调一次 `verify(ids, mask)`，得到无梯度的 `[B,G]` 分数。若使用的分数非有限，更新前抛出 `ValueError`。把原始分数广播到有效位置，不减基线。
4. **回放并更新一次。** 固定完整提示词与回答，做一次可求导的批量教师强制前向（`P-1+t` 预测回答下标 `t`）。不重采样，不通过生成过程反传。两次 logits 均除以相同温度，概率、对数概率、分数和损失均用 FP32。每条回答先对有效对数概率求和，再乘分数，对全部 `B*G` 条回答取平均并取负。清梯度，反传，只更新一次。

返回字典，所有张量都不带梯度：`ids`、布尔 `mask`、`old_log_probs`、`advantages` 仅含回答，形状均为 `[B,G,T]`（屏蔽位置归零），`losses` 为形状 `[1]` 的更新前损失。

**缓存只用于生成。** 提示与掩码一起复制，先调用 `prefill(ids, mask)`。后续必须用 `decode(last_ids, mask, cache)`，只传最新的 `[N,1]` 个 ID，掩码仍覆盖完整前缀。两者都返回下一步 logits `[N,V]` 和缓存。若先剩第 1、3 行，随后只剩其中第二行，两次解码前传给 `select_cache` 的局部索引依次是 `[1,3]`、`[1]`。

回放不用缓存。将提示掩码与回答掩码拼接，按输入宽度截取并作为 `attention_mask=` 传给 actor。提示参与注意力，但只有回答参与损失。

在仓库根目录针对练习实现运行：

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 1
POSTTRAINLAB_TARGET=exercises bash run-test 2
POSTTRAINLAB_TARGET=exercises bash run-test 3
POSTTRAINLAB_TARGET=exercises bash run-test 4
```

**自测 1** · 基线若看到了当前 token，零均值证明的哪一步会失效？

<details><summary><b>查看参考思路</b></summary>

给定 $s_t$ 后基线还会随 $y_t$ 变化，不能把它提到条件期望外。极端情况下，让基线直接等于单 token 的奖励，所有权重都变成零，连真正的梯度也丢了。

</details>

**自测 2** · 每份回答的 score 都除以各自长度，为什么会改变更新？

<details><summary><b>查看参考思路</b></summary>

序列对数概率是逐 token 对数概率之和。分别除以长度会让同样大的序列贡献在 10 个 token 时只有 2 个 token 时的五分之一，不能用一次全局学习率调整抵消。

</details>

## 6. 本章小结与延伸阅读

- 只对模型赋给已采样 token 的对数概率求导。因果性允许删去过去奖励，外层折扣要保留。
- 与当前动作无关的基线保持期望梯度。最小方差基线还要考虑 score 的平方范数。
- 采样保留旧统计量，回放建立计算图。每条回答内部求和，回答之间取平均。

**下一章：** 一道题从读题到写完关键判断，成功概率可能已经变了好几次。怎样让基线也跟着前缀一起变？

[Williams, REINFORCE](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf) · [Greensmith et al., Variance Reduction](https://jmlr.csail.mit.edu/papers/volume5/greensmith04a/greensmith04a.pdf) · [RLOO, §2.3](https://arxiv.org/pdf/2402.14740) · [算法与出处](../../../ALGORITHMS.md)

[← 上一章 02 Bellman 方程](ch02_bellman.md) · [下一章 04 TD 与 Actor-Critic →](ch04_value_td_actor_critic.md)
