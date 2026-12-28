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

## 1. 为什么需要它？一个真实场景

同一段报错，回答 A 解释了原因并给出最小修改，回答 B 只建议重装环境。你手里有评审的选择，却没有可以反复运行的测试。

同一道题，标注者选了 A 而不是 B。常规 RLHF 可以先学一个打分器，再让策略生成新回答去争取高分。Direct Preference Optimization（DPO）直接问：**相对于参考策略，当前策略把胜者的胜算提高了多少？** 更新时既不需要单独训练奖励模型，也不必在线采样。

## 2. 一图看懂与直觉推导

![图 06：RLHF 先拟合奖励模型，DPO 直接比较两条回答的相对分数](../../../assets/figures/fig06_dpo_vs_rlhf.svg)

顺着下方的 DPO 路径看，先在每个回答上比较策略与参考，再在两个回答之间作差。图中的隐式奖励含 $\beta$，下文把它提到分差外面。

假设参考策略给胜者和败者的概率是 0.20 和 0.10。更新后两者都下降，分别为 0.15 和 0.025。其余概率分给了未比较的回答。设 $\beta=1$：

```text
                 winner / loser     relative odds     predicted preference
reference        .20 / .10 = 2       2 / 2 = 1         1 / (1+1) = .50
policy           .15 / .025 = 6      6 / 2 = 3         3 / (1+3) = .75
```

损失从 $-\log 0.5$ 降到 $-\log 0.75$。胜者更难采到了，偏好预测却更准了。这里的 0.75 是比较模型的预测，不是生成胜者的概率。

## 3. 核心数学与算法拆解

### 第一步：把奖励写回策略

固定 $x$，简记 $q=\pi_{\mathrm{ref}}(\cdot\mid x)$。在 $q$ 的支持集内优化，设 $\beta\gt 0$，奖励有限且配分函数有限。定义

```math
Z(x)=\sum_y q(y)e^{r(x,y)/\beta},\qquad
\pi^{\star}(y\mid x)=\frac{q(y)e^{r(x,y)/\beta}}{Z(x)}.
```

这自然归一化。为什么它是唯一最优解？把奖励移进对数，再用 $Z(x)\pi^{\star}$ 替换分母：

```math
\mathbb{E}_{\pi}[r]-\beta D_{\mathrm{KL}}(\pi \parallel q)
=-\beta\mathbb{E}_{\pi}\log\frac{\pi(y)}{q(y)e^{r(x,y)/\beta}}
=\beta\log Z(x)-\beta D_{\mathrm{KL}}(\pi \parallel \pi^{\star}).
```

在 $\pi\gt 0$ 处应用 $-\log u\ge 1-u$，取 $u=\pi^{\star}/\pi$，可知散度至少为 $1-\sum_{y:\pi(y)\gt 0}\pi^{\star}(y)\ge0$。等号要求两分布一致。于是对每个问题都得到唯一的 Gibbs 策略；反解却有一个只依赖问题的偏移：

```math
r(x,y)=\beta\log\frac{\pi^{\star}(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).
```

### 第二步：为什么不用遍历所有回答？

Bradley-Terry 模型设 $P(y_w\succ y_l\mid x)=\sigma(r_w-r_l)$，其中 $\sigma(z)=1/(1+e^{-z})$。两份回答的 $x$ 相同，偏移相减正好消失。用 $\pi_\theta$ 参数化候选最优策略，定义

```math
u_\theta(y)=\sum_{t=1}^{|y|}\log\frac{\pi_\theta(y_t\mid x,y_{\lt t})}{\pi_{\mathrm{ref}}(y_t\mid x,y_{\lt t})},
\qquad \Delta_\theta=\beta(u_\theta(y_w)-u_\theta(y_l)).
```

```math
\mathcal{L}_{\mathrm{DPO}}=-\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}_{\mathrm{pref}}}
[\log\sigma(\Delta_\theta)].
```

这里求和而不是平均，因为自回归序列概率是连乘。换成平均会让长度不同的两条回答按不同尺度参与比较。

### 第三步：哪些样本最有影响？

由 $\sigma'=\sigma(1-\sigma)$ 得 $(-\log\sigma(z))'=-\sigma(-z)$。离线数据和参考不求导，记 $g_y=\nabla_\theta\log\pi_\theta(y\mid x)$，于是

```math
\nabla_\theta\mathcal{L}_{\mathrm{DPO}}
=-\beta\mathbb{E}[\sigma(-\Delta_\theta)(g_{y_w}-g_{y_l})].
```

相对参考排得更差时，权重大于一半；优势很大时权重趋零。示例中的权重从 0.5 变成 0.25。只对胜者做 SFT 既没有败者梯度，也不知道这对样本是否已经很容易。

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

若只比较过 A 与 B、C 与 D，把第一组的所有概率乘二，再给全部答案重新归一化，两条边上的对数差都不变。一般地，在每个连通分量上给 $u_\theta$ 加独立常数，归一化只消去一个自由度。无限制策略有 $K$ 个分量就剩 $K-1$ 个未确定的相对质量。再标一百次 A 与 B，也替代不了一次 B 与 C 的比较。

| 训练方式 | 训练时使用的回答 | 直接优化的信号 |
|---|---|---|
| 胜者 SFT | 记录的胜者 | 有效目标的对数概率 |
| 奖励模型 + PPO | 策略新生成的回答 | 来自评分和价值估计的优势 |
| DPO | 同题的两条记录 | 相对参考的胜负分差 |

## 4. 工程实战与常见踩坑

用同一份权重分别做参考缓存和首次策略评分。相同输入与掩码应产生零分差和约 0.693 的损失。更新策略后，再交换两边的回答及其缓存列，分差应变号。只交换回答可以暴露缓存错位。

> [!WARNING]
> 同时看胜者和败者的绝对 log-prob。共享参数并不保证它们反向移动，也不能把跨分量的泛化当成标注证据。

> [!NOTE]
> 静态数据看不到新策略的新失误。迭代 DPO 可以更新偏好对，但不等于带价值基线的 on-policy 梯度。若标注者总偏爱长回答，改长度归一化或去掉参考也修不好标签。

## 5. 动手实现与互动自测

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

- 同题比较消去了只依赖提示的偏移。
- 偏好预测改善，不保证胜者的生成概率上升。
- 缓存的是两个序列的对数概率和，必须与回答对始终对齐。

若没有人工偏好对，只有能自动判题的测试，能否让模型与自己的其他答案比较？第 09 章介绍 GRPO。

**延伸阅读**

[DPO](https://arxiv.org/abs/2305.18290) · [InstructGPT](https://arxiv.org/abs/2203.02155) · [算法索引](../../../ALGORITHMS.md)

---

[上一章: 07](ch07_ppo.md) · [教程目录](../README.md) · [下一章: 09](ch09_grpo.md)
