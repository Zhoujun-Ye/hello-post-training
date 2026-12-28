**简体中文** · [English](../../en/part2-post-training/ch08_dpo.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 08 章 · DPO：从一对回答学偏好

> [!NOTE]
> **核心问题**：只有偏好对，怎样在不采样新回答的情况下更新策略？
>
> **学习目标**：推导偏好分差，解释梯度权重，正确缓存参考分数。
>
> **先修与练习**：第 06、07 章；练习 13、14。
>
> **预计用时**：约 30 分钟。

## 1. 问题背景与核心直觉

同一段报错，回答 A 解释了原因并给出最小修改，回答 B 只建议重装环境。你手里有评审的选择，却没有可以反复运行的测试。

同一道题，标注者选了 A 而不是 B。常规 RLHF 可以先学一个打分器，再让策略生成新回答去争取高分。Direct Preference Optimization（DPO）直接问：**相对于参考策略，当前策略把胜者的胜算提高了多少？** 更新时既不需要单独训练奖励模型，也不必在线采样。

这条标注里并没有“A 值 8 分”这样的信息。即使评审对两份回答都不满意，仍然可以判断 A 更有用。反过来，假如参考模型原本就极少建议重装环境，仅仅发现模型更常写出 A，也还看不出训练产生了多大变化。要尊重标注所能告诉我们的事，需要比较两次：先看 A 相对 B 有多大优势，再看这个优势比原来多了多少。

## 2. 图解与数值示例

![图 06：RLHF 先拟合奖励模型，DPO 直接比较两条回答的相对分数](../../../assets/figures/fig06_dpo_vs_rlhf.svg)

顺着下方的 DPO 路径看，先在每个回答上比较策略与参考，再在两个回答之间作差。图中的隐式奖励含 $\beta$，下文把它提到分差外面。

假设参考策略给胜者和败者的概率是 0.20 和 0.10。更新后两者都下降，分别为 0.15 和 0.025。其余概率分给了未比较的回答。设 $\beta=1$：

```text
                 winner / loser     relative odds     predicted preference
reference        .20 / .10 = 2       2 / 2 = 1         1 / (1+1) = .50
policy           .15 / .025 = 6      6 / 2 = 3         3 / (1+3) = .75
```

损失从 $-\log 0.5$ 降到 $-\log 0.75$。胜者更难采到了，偏好预测却更准了。这里的 0.75 是比较模型的预测，不是生成胜者的概率。

把三个容易混淆的数放在一起。自由生成时，抽中胜者的概率只有 0.15。若只保留恰好抽到这两份回答的样本，胜者占 $0.15/(0.15+0.025)=6/7$。而偏好模型预测评审选胜者的概率是 3/4，因为它把原来已有的二比一也考虑进去了。下面推导这个除法从哪里来。

## 3. 数学推导与算法原理

### KL 正则化下的最优策略

暂时假设我们知道每份回答的奖励。如果只求平均奖励最高，策略可以把全部概率集中在一份最高分答案上。加上偏离参考的代价后，问题变成：

```math
\max_\pi\ \sum_y\pi(y\mid x)
\left[r(x,y)-\beta\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}\right].
```

方括号里两项的单位相同。如果一条回答的奖励多出 $\beta\log 2$，它就能负担相对概率翻倍的代价。这提示我们用指数把奖励换算成概率的倍数。

固定 $x$，简记 $q=\pi_{\mathrm{ref}}(\cdot\mid x)$。在 $q$ 的支持集内优化，设 $\beta\gt 0$，奖励有限且配分函数有限。定义

```math
Z(x)=\sum_y q(y)e^{r(x,y)/\beta},\qquad
\pi^{\star}(y\mid x)=\frac{q(y)e^{r(x,y)/\beta}}{Z(x)}.
```

分母把所有加权后的概率加起来，所以候选策略的总质量恰为 1。要证明它确实最优，先只看一份回答，把奖励写成 $\beta\log e^{r/\beta}$，再合并对数：

```math
\begin{aligned}
r-\beta\log\frac{\pi(y)}{q(y)}
&=-\beta\log\frac{\pi(y)}{q(y)e^{r/\beta}}\\
&=-\beta\log\frac{\pi(y)}{Z(x)\pi^{\star}(y\mid x)}\\
&=\beta\log Z(x)-\beta\log\frac{\pi(y)}{\pi^{\star}(y\mid x)}.
\end{aligned}
```

第二行根据候选策略的定义把分母换成 $Z(x)\pi^{\star}$，第三行把与回答无关的部分分离出来。按 $\pi$ 求平均时，常数保持不变，剩下的对数比恰好给出一个 KL：

```math
\mathbb{E}_{\pi}[r]-\beta D_{\mathrm{KL}}(\pi \parallel q)
=-\beta\mathbb{E}_{\pi}\log\frac{\pi(y)}{q(y)e^{r(x,y)/\beta}}
=\beta\log Z(x)-\beta D_{\mathrm{KL}}(\pi \parallel \pi^{\star}).
```

在 $\pi\gt 0$ 处应用 $-\log u\ge 1-u$，取 $u=\pi^{\star}/\pi$，可知散度至少为 $1-\sum_{y:\pi(y)\gt 0}\pi^{\star}(y)\ge0$。等号要求两分布一致。于是对每个问题都得到唯一的 Gibbs 策略；反解却有一个只依赖问题的偏移：

```math
\frac{\pi^{\star}(y\mid x)}{q(y)}
=\frac{e^{r(x,y)/\beta}}{Z(x)}
\quad\Longrightarrow\quad
\log\frac{\pi^{\star}(y\mid x)}{q(y)}
=\frac{r(x,y)}{\beta}-\log Z(x).
```

移项，再乘回 $\beta$，就把奖励写成了最优策略与参考策略的函数：

```math
r(x,y)=\beta\log\frac{\pi^{\star}(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).
```

### 同一提示下的偏好似然

Bradley–Terry 模型设 $P(y_w\succ y_l\mid x)=\sigma(r_w-r_l)$，其中 $\sigma(z)=1/(1+e^{-z})$。它只使用奖励差。把刚反解出的奖励分别代入胜者和败者，暂时把两个归一化常数都写出来：

```math
\begin{aligned}
r_w-r_l
&=\left[\beta\log\frac{\pi^{\star}(y_w\mid x)}{q(y_w)}+\beta\log Z(x)\right]\\
&\quad-\left[\beta\log\frac{\pi^{\star}(y_l\mid x)}{q(y_l)}+\beta\log Z(x)\right]\\
&=\beta\log\frac{\pi^{\star}(y_w\mid x)/\pi^{\star}(y_l\mid x)}
{q(y_w)/q(y_l)}.
\end{aligned}
```

两次出现的是同一道题的同一个 $Z(x)$，因此无需计算它。这也解释了例子里的 6 除以 2。若把第一份回答换成另一道题的优选回答，即使两位评审采用同一套标准，两个归一化常数也未必相等。

到这里还没有训练神经网络。现在用 $\pi_\theta$ 表示待拟合的候选策略。把上式中的序列概率按自回归方式展开，取对数后，每份回答得到一个相对分数，两份分数再合成一个分差：

```math
u_\theta(y)=\sum_{t=1}^{|y|}\log\frac{\pi_\theta(y_t\mid x,y_{\lt t})}{\pi_{\mathrm{ref}}(y_t\mid x,y_{\lt t})},
\qquad \Delta_\theta=\beta(u_\theta(y_w)-u_\theta(y_l)).
```

数据里每一对都按胜者在前排列，观测到这个选择的概率是 $\sigma(\Delta_\theta)$。最大化这些观测的似然，等价于最小化平均负对数似然：

```math
\mathcal{L}_{\mathrm{DPO}}=-\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}_{\mathrm{pref}}}
[\log\sigma(\Delta_\theta)].
```

这里求和而不是平均，因为自回归序列概率是连乘。换成平均会让长度不同的两条回答按不同尺度参与比较。

### 分差如何调节梯度

```math
\frac{d}{dz}[-\log\sigma(z)]
=-\frac{\sigma'(z)}{\sigma(z)}
=-\frac{\sigma(z)(1-\sigma(z))}{\sigma(z)}
=-(1-\sigma(z)).
```

最后这个数的绝对值，正是比较模型分给另一种选择的概率。还要乘上分差对参数的导数，才能知道策略怎样更新。

上面用了 $\sigma'=\sigma(1-\sigma)$。再用 $1-\sigma(z)=\sigma(-z)$，就得到 $(-\log\sigma(z))'=-\sigma(-z)$。记 $g_y=\nabla_\theta\log\pi_\theta(y\mid x)$。参考模型固定，因此每条相对分数求导后只剩策略的 score：

```math
\nabla_\theta u_\theta(y)=g_y,\qquad
\nabla_\theta\Delta_\theta=\beta(g_{y_w}-g_{y_l}).
```

按链式法则把这两个因子相乘，再对固定的离线数据取平均，就得到

```math
\nabla_\theta\mathcal{L}_{\mathrm{DPO}}
=-\beta\mathbb{E}[\sigma(-\Delta_\theta)(g_{y_w}-g_{y_l})].
```

相对参考排得更差时，权重大于一半；优势很大时权重趋零。示例中的权重从 0.5 变成 0.25。只对胜者做 SFT 既没有败者梯度，也不知道这对样本是否已经很容易。

还有一种很有用的抵消。假如两份回答的第一句完全相同，那么在分叉以前，词元和前缀都相同，两个序列 score 中对应的项逐一相消。分叉后即使再次出现同一个词，前缀已经不同，通常就不能抵消了。偏好对能直接区分的是两条路径上不同的决策。

```text
ref_scores = cache_reference_scores(reference, ids, mask)   # once, [B,2]

# Inside dpo_step: only the actor needs a forward pass.
tokens, targets = flatten_pairs(ids, mask)                 # [2B,L]
log_p = log_softmax(actor(tokens)[:, :-1].float(), dim=-1)
token_scores = gather_targets(log_p, tokens[:, 1:])
scores = sum_masked(token_scores, targets[:, 1:]).reshape(B, 2)
relative = scores - ref_scores.detach()
margin = beta * (relative[:, 0] - relative[:, 1])
loss = mean(softplus(-margin))
zero_grad(); backward(loss); step()
```

### 从比较图看缺失的信息

固定提示 $x$，把候选回答画成点，标注者比较过的两个点之间连一条边。假设只有 A 与 B、C 与 D 两条边。策略原本给四个回答的概率依次为 0.4、0.2、0.3、0.1。现在把 A 和 B 的概率都乘二，再给四个数一起除以 1.6，恢复归一化。

A 和 B 的总概率从 0.6 升到 0.75，可 A 与 B 仍是二比一，C 与 D 仍是三比一。两条边的偏好似然完全不变。在每个连通分量上给 $u_\theta$ 加一个常数，都能保持分量内部的差值。若策略能自由分配概率， $K$ 个分量有 $K$ 个这样的常数，归一化只消去一个，剩下 $K-1$ 个自由度。再标一百次 A 与 B，也替代不了一次 B 与 C 的比较。

| 训练方式 | 训练时使用的回答 | 直接优化的信号 |
|---|---|---|
| 胜者 SFT | 记录的胜者 | 有效目标的对数概率 |
| 奖励模型 + PPO | 策略新生成的回答 | 来自评分和价值估计的优势 |
| DPO | 同题的两条记录 | 相对参考的胜负分差 |

## 4. 从公式到代码与工程细节

把数值例子拆成逐 token 的条件概率。胜者有两步， $0.5\cdot0.3=0.15$；败者有三步， $0.5\cdot0.5\cdot0.1=0.025$。假设已经取出了目标 token 的概率，末尾的 1 只是填充值。只检查从词元分数到偏好概率的这段计算：

```python
import torch

probs = torch.tensor([[[.5, .3, 1.], [.5, .5, .1]]])
token = probs.log().requires_grad_()              # [B, 2, T]
length = torch.tensor([[2, 3]])
valid = torch.arange(3) < length[..., None]
ref = torch.tensor([[.20, .10]]).log().detach()   # [B, 2]
seq = token.masked_fill(~valid, 0).sum(-1)
relative = seq - ref
margin = relative[:, 0] - relative[:, 1]          # beta = 1
prediction = margin.sigmoid()
loss = torch.nn.functional.softplus(-margin).sum() / margin.numel()
grad, = torch.autograd.grad(loss, token)
torch.testing.assert_close(prediction, torch.tensor([.75]))
```

把 `grad` 看成对这张分数表的批注。胜者一行是 `[-.25, -.25, 0]`，败者一行是 `[.25, .25, .25]`。每个有效位置都完整地进入序列和；最后平均的单位是偏好对，不是五个 token。这里各格可以独立求导。接回同一个语言模型后，还要沿共享参数把这些贡献加起来。

用同一份权重分别做参考缓存和首次策略评分。相同输入与掩码应产生零分差和约 0.693 的损失。更新策略后，再交换两边的回答及其缓存列，分差应变号。只交换回答可以暴露缓存错位。

> [!WARNING]
> 同时看胜者和败者的绝对 log-prob。共享参数并不保证它们反向移动，也不能把跨分量的泛化当成标注证据。

> [!NOTE]
> 静态数据看不到新策略的新失误。迭代 DPO 可以更新偏好对，但不等于带价值基线的 on-policy 梯度。若标注者总偏爱长回答，改长度归一化或去掉参考也修不好标签。

## 5. 配套练习与思考题

- [13_dpo.py](../../../exercises/13_dpo.py) · [测试](../../../tests/test_13_dpo.py) · [参考实现](../../../reference/13_dpo.py)
  `dpo_loss`
- [14_dpo_step.py](../../../exercises/14_dpo_step.py) · [测试](../../../tests/test_14_dpo_step.py) · [参考实现](../../../reference/14_dpo_step.py)
  `cache_reference_scores`, `dpo_step`

### 实现清单

**13 · 从分数到损失。** 输入四个 `[B]` 序列分数。分别算策略和参考的胜者减败者分差，前者减后者再乘 `beta`。用稳定的 `-logsigmoid` 取批均值，不平滑标签。即使分差很大也应保持有限，只对两路策略分数求导。

**14 · 先缓存，再更新。** 独立实现两个函数，关闭 dropout。`ids` 和布尔 `mask` 都是 `[B,2,L]`，优选在前、拒选在后。每行以不计分的提示开头，回答非空。两次评分都让位置 i 预测 i+1，只对移位后的有效回答目标求对数概率**和**，排除填充。即使模型输出半精度，概率、分数和损失也用 FP32。

1. `cache_reference_scores(reference, ids, mask)` 在 `no_grad` 下批量评分一次，返回脱图的 FP32 `[B,2]`。打乱数据时缓存跟着走；参考权重、分词或掩码改变后重算。
2. `dpo_step(actor, optimizer, ids, mask, *, ref_scores, beta=.1)` 必须通过关键字 `ref_scores` 接收冻结缓存，不接收参考模型。只对记录的回答对做批量教师强制，不采样。按 13 的目标清梯度、反传，只更新 actor 一次，返回脱图的更新前标量损失。

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 13
bash run-test 14
```

### 互动自测

1. 策略与参考完全相同时，为何损失是 $\log 2$ 而梯度不一定为零？

<details>
<summary>查看答案</summary>

两者相同时分差为零，偏好概率为 0.5。损失对分差的导数仍为 $-0.5$；参考冻结，胜者和败者的策略梯度不一定抵消。

</details>

2. 把不同问题的回答配成一对，推导的哪一步会失效？

<details>
<summary>查看答案</summary>

第二步无法消去 $\beta\log Z(x)$。不同提示的配分函数不必相同，不能把两条相对分数之差直接当作奖励差。

</details>

## 6. 本章小结与延伸阅读

评审选了 A，给出的是同一道题上两份回答的相对次序。DPO 正好利用了这一点：两份隐式奖励里难算的归一化常数相同，作差后只剩两条序列相对参考的分数。也正因为如此，训练时要同时看偏好分差和胜者的绝对概率。例子里前者改善，后者却从 0.20 降到了 0.15。

若没有人工偏好对，只有能自动判题的测试，能否让模型与自己的其他答案比较？第 09 章介绍 GRPO。

把 DPO 论文中的偏好似然与 InstructGPT 中训练奖励模型的步骤并排看。两者都要解释同一个二选一标签，差别在于用哪些参数来表示奖励差。

[DPO](https://arxiv.org/abs/2305.18290) · [InstructGPT](https://arxiv.org/abs/2203.02155) · [算法索引](../../../ALGORITHMS.md)

---

[上一章: 07](ch07_ppo.md) · [教程目录](../README.md) · [下一章: 09](ch09_grpo.md)
