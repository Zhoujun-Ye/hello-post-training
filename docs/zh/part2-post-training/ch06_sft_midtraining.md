**简体中文** · [English](../../en/part2-post-training/ch06_sft_midtraining.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 06 章 · Mid-Training、SFT 与后训练评估

> [!NOTE]
> **核心问题**：两份程序都能通过测试，谁来教模型选更好的写法？
>
> **学习目标**：区分训练信号，推导 SFT 的权重，手算 Pass@k 与多数投票。
>
> **先修与练习**：第 01、03 章；练习 06–08。
>
> **预计用时**：约 35 分钟。

## 1. 为什么需要它？一个真实场景

假设两份代码都通过了单元测试，一份有清晰的边界检查，另一份靠冗长的特判过关。**只给一个通过位，模型怎么知道你更喜欢哪份？** 先弄清反馈能区分什么，再决定怎样优化。

示范会告诉模型人通常怎样写；偏好对可以在两份正确答案中选优。InstructGPT 用奖励模型把比较推广到新回答，DPO 直接拟合已有比较。教师还能给出逐步的概率分布，但要看它指导的前缀是不是学生真会遇到的。

## 2. 一图看懂与直觉推导

![图 04：从预训练到 Agentic RL，各阶段的样本与监督信号](../../../assets/figures/fig04_post_training_pipeline.svg)

沿图中最后一列往下读。SFT 指定了下一步该写什么，偏好标注能区分两份通过的代码，单元测试却只告诉我们能不能通过。

Mid-Training 仍然预测下一个 token，但会调整位置编码、拉长文档，并提高数学、代码和合成推理轨迹的占比。SFT 再演示怎样发起工具调用、读懂报错、改正参数。顺序并非铁律，例如也可以在 RL 后用 on-policy distillation 整合专项能力。

先算 32 次全部失败的概率，再用 1 减去它： $1-0.999^{32}\approx0.032$，而 $1-0.95^{32}\approx0.806$。把成功率从 0.1% 提到 5%，独立采样 32 次至少成功一次的概率就从约 3.2% 升到 80.6%。这就是冷启动对 RL 的第一重意义：让值得强化的轨迹出现。第二重意义和采样次数无关。

## 3. 核心数学与算法拆解

### 验证器决定通过率，参考策略保留哪些习惯？

固定问题 $x$，令 $C$ 为通过集合， $p=\pi(C\mid x)$， $q=\pi_{\mathrm{ref}}(C\mid x)$，两者均在零和一之间。二元奖励的期望就是 $p$。将回答概率拆成“类别概率 × 类内条件概率”，取对数再求和：

```math
D_{\mathrm{KL}}(\pi \parallel \pi_{\mathrm{ref}})
=D_{\mathrm{KL}}(\mathrm{Bern}(p) \parallel \mathrm{Bern}(q))
+pD_C+(1-p)D_{C^c},
\qquad D_S=D_{\mathrm{KL}}(\pi(\cdot\mid S) \parallel \pi_{\mathrm{ref}}(\cdot\mid S)).
```

固定 $p$，最大化 $p-\beta D_{\mathrm{KL}}$ 时，正的 $\beta$ 要求两个类内散度都为零。对剩余的 Bernoulli 项求导，令目标导数为零：

```math
1-\beta\log\frac{p^{\star}(1-q)}{q(1-p^{\star})}=0
\quad\Longrightarrow\quad
\frac{p^{\star}}{1-p^{\star}}=e^{1/\beta}\frac{q}{1-q}.
```

若参考策略在正确解中按 3:1 分配两种写法，精确的无限制序列最优解仍是 3:1。SFT 作为固定参考时，就这样为验证器没说清的行为提供了依据。参数共享和有限采样下没有这项保证。

### 从似然到前缀分布

拼接 $z=(x,y)$，仅在回答目标上令 $m_t=1$。设 $L=\sum_t m_t$，则单条回答的负对数似然与教材的等回答权重损失分别是

```math
N_\theta=-\sum_t m_t\log\pi_\theta(z_t\mid z_{\lt t}),\qquad
\mathcal{L}_{\mathrm{SFT}}=\mathbb{E}_{(x,y)\sim\mathcal{D}_{\mathrm{SFT}}}[N_\theta/L].
```

先去掉长度除数。记示范分布为 $P$，模型为 $Q$。展开 KL Divergence，示范熵不含参数；再将序列概率的乘积取对数，未来 token 的条件概率求和为一，于是固定 $x$ 有

```math
\mathbb{E}_{P}[N_\theta]-\mathcal{H}(P)
=D_{\mathrm{KL}}(P \parallel Q)
=\sum_t\mathbb{E}_{h_t\sim d_t^P}
[D_{\mathrm{KL}}(P(\cdot\mid h_t) \parallel Q(\cdot\mid h_t))].
```

这既证明序列 MLE 与 forward KL 梯度相同，也解释了 teacher forcing 的盲点： $h_t=(x,y_{\lt t})$ 来自示范。若模型自己填错工具名，下一步看到的前缀可能从未受过监督。这种 exposure bias 正是让学生自己采样、再给反馈的理由。

### 两种平均，一次更新

两条回答分别有 1 和 3 个目标，平均损失为 2 和 4。等回答平均是 3，练习的全局 token 平均是 $(2+12)/4=3.5$。把批次拆小不应改变后者。

```text
count = sum(mask[:, 1:])
if count == 0: return zero
optimizer.zero_grad()
for ids, mask in microbatches:
    predictions = actor(ids)[:, :-1].float()
    backward(sum_cross_entropy(predictions, ids[:, 1:], mask[:, 1:]) / count)
optimizer.step()
```

### 会做、能找到、能选中

单次通过率是 Pass@1。独立试 $k$ 次，用补事件算 Pass@k；已有 $n$ 次独立试验、其中 $c$ 次通过时，枚举所有大小为 $k$ 的子集等价于下面的无偏估计，不必真枚举：

```math
\mathrm{Pass@}k=1-(1-p)^k,\qquad
\widehat{\mathrm{Pass@}k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}.
```

若 $n=5,c=2,k=3$，只有全错的那一组失败，估计值为 0.9。若前五个解析答案是 `B B A A C`，标准答案 A，Maj@3 却选 B。Maj@k 按众数选答案，不需要验证器帮忙挑。

| 指标 | 五次采样中有两次正确 | 回答的问题 |
|---|---|---|
| Pass@1 | 2/5 = 0.4 | 单次采样是否可靠？ |
| Pass@3 | 1 − 1/10 = 0.9 | 随机取三条，至少一条正确的概率多大？ |
| Maj@3 | 前三条为 B、B、A，投票失败 | 不借助判题器能否选对？ |

## 4. 工程实战与常见踩坑

把一条已标注样本按列展开：`ids = [P1, P2, A1, EOS, PAD]`，`mask = [0, 0, 1, 1, 0]`。移位后只留下两次预测：P2 预测 A1，A1 预测 EOS。若第一项来自 A1 自己的位置，先修正错位再看损失曲线。

> [!WARNING]
> 损失掩码不隔离注意力。prompt 应可见但不计分；打包独立样本还需块对角因果注意力，避免后一题偷看前一题。

> [!TIP]
> 固定解码条件，逐题估计后再平均。平均 Pass@1 上升、Pass@k 下降提示覆盖退化，但不能单凭这点断言同一题的解法变少。第 09 章会解释原因。

## 5. 动手实现与互动自测

- [06_masked_sft.py](../../../exercises/06_masked_sft.py) · [测试](../../../tests/test_06_masked_sft.py) · [参考实现](../../../reference/06_masked_sft.py)
  `masked_sft_loss`
- [07_sft_step.py](../../../exercises/07_sft_step.py) · [测试](../../../tests/test_07_sft_step.py) · [参考实现](../../../reference/07_sft_step.py)
  `sft_step`
- [08_post_training_metrics.py](../../../exercises/08_post_training_metrics.py) · [测试](../../../tests/test_08_post_training_metrics.py) · [参考实现](../../../reference/08_post_training_metrics.py)
  `pass_at_k`, `majority_at_k`

### 实现清单

**06 · 掩码损失。** 输入 `logits [B,T,V]` 和整数 `labels [B,T]`。用前一列预测后一列，跳过首列标签与 `ignore_index`（默认 `-100`），按全批有效目标数平均负对数似然。未用 logits 梯度为零；全空返回可微零。FP16/BF16 输入一律用 FP32 计算并返回，包括空批。

**07 · 一次更新。** 独立实现，不生成回答。关闭 dropout，对记录的 `ids` 和布尔 `mask`（均为 `[B,L]`）做批量教师强制，按移位后的目标排除提示和右填充。`micro_batch_size=None` 表示整批，指定行数小于 1 时抛出 `ValueError`。清梯度，各微批的 FP32 交叉熵总和除以全批有效目标数，累积后更新一次，返回脱图的更新前标量损失。空行不计数，全空返回零且跳过更新，避免权重衰减。

**08 · 逐题评估。** 用 n 表示采样次数（维度 `N`）。两个函数都要求 $1\le k\le n$，否则抛出 `ValueError`。从布尔 `passed [B,N]` 用连乘计算无放回覆盖率，不枚举子集或计算阶乘，返回 float64 `[B]`。对整数 `answers [B,N]` 仅取前 k 个投票，并列取最小 ID，再与 `gold [B]` 比较，返回布尔 `[B]`。

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 6
bash run-test 7
bash run-test 8
```

### 互动自测

1. 如果 SFT 只用于第一次采样，不作为参考，3:1 的结论还成立吗？

<details>
<summary>查看答案</summary>

不一定。3:1 来自固定参考策略在通过集合内的条件分布。若 SFT 只提供初值，二元奖励对两种写法一视同仁，不能锁定比例。

</details>

2. 为什么对每个微批的平均损失直接求和会改变长回答的权重？

<details>
<summary>查看答案</summary>

每个微批的均值都除以自己的目标数。若两批只有 1 和 3 个目标，前者每个目标的权重就是后者的三倍。两批都用总数 4 才能让每个目标等权。

</details>

## 6. 本章小结与延伸阅读

- 冷启动让成功轨迹更容易被采到；固定参考还能保留同分答案之间的相对偏好。
- 回答掩码决定哪些目标计分，分母决定各目标的权重。
- Pass@k 问有没有正确候选，Maj@k 问投票能否选中正确答案。

现在模型偶尔能写出好程序了。生成和测试都很贵，第 07 章用 PPO 研究同一批回答能复用到什么程度。

**延伸阅读**

[InstructGPT](https://arxiv.org/abs/2203.02155) · [DPO](https://arxiv.org/abs/2305.18290) · [DeepSeek-V4.1-Flash](https://arxiv.org/html/2609.19969v1#S5.SS1) · [算法索引](../../../ALGORITHMS.md)

---

[上一章: 05](../part1-foundations/ch05_nstep_gae.md) · [教程目录](../README.md) · [下一章: 07](ch07_ppo.md)
