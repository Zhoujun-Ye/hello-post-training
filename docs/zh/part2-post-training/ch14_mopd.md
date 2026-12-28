**简体中文** · [English](../../en/part2-post-training/ch14_mopd.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 14 章 · 多教师在线蒸馏（MOPD）：谁在教，谁占主导？

> [!NOTE]
> **核心问题**：两个领域各抽一半题，为什么九成动作都由一位老师批改？
>
> **学习目标**：推导多教师目标，按行路由，算清两种归约下的领域权重。
>
> **先修与练习**：第 13 章；回到练习 25b。
>
> **预计用时**：约 30 分钟。

## 1. 为什么需要它？一个真实场景

你给同一个学生出了两道题：“证明这个排序过程一定终止”和“把它写成能通过测试的程序”。证明只有几行，程序带着调试记录写了几页。数学老师和代码老师各批一份。训练结束后，学生写程序进步很快，证明却没什么起色。先查老师，还是先查训练代码里的 `mean`？

数学题有符号判分，代码任务有测试，开放题靠评审。直接联合 RL 时，奖励尺度、噪声和回答长度都可能让某一类任务主导更新。Multi-Teacher On-Policy Distillation（MOPD）把问题拆开：各领域先用自己的环境和奖励训练专家，再让同一个学生作答，由对应专家批改。

延伸阅读中的 DeepSeek-V4.1-Flash 报告描述了用全词表 OPD 整合 40 多位专家的阶段。即便每位老师都用同一种单位打分，**抽到同样多的题，是否就有同样大的影响？**

## 2. 一图看懂与直觉推导

![图 09：底部 MOPD 分支按领域选择老师，将冻结的逐词优势交给同一个学生](../../../assets/figures/fig09_opd_mopd_distill.svg)

这次只看图 09 的底行。从右往左读：“一个学生”接收逐词反馈，再往左才分成两位老师。每行学生轨迹只交给指定老师。图里的两条箭头表示两条路由，不表示给同一行打两次分。

| 领域 | 抽题占比 | 有效动作数 | 先按回答平均 | 直接按动作平均 |
|---|---:|---:|---:|---:|
| 数学 | 50% | 100 | 50% | 10% |
| 代码 | 50% | 900 | 50% | 90% |

总共 $100+900=1000$ 个动作，代码占 $900/1000=0.9$。 如果老师的每条批注都算一票，长答案就多了八百票。先在每份答案内平均，两位老师才各占一半。这只是平均系数，不是梯度范数的占比。若方向相反，两个梯度甚至可能相互抵消。

## 3. 核心数学与算法拆解

### 先路由，再求期望

从 $P(x,d)=P(d)P(x\mid d)$ 抽题，冻结领域老师 $q_d$，学生 $p=\pi_\theta$ 生成完整回答。由全期望公式：

```math
\mathcal{L}_{d}=\mathbb{E}_{x\mid d}D_{\mathrm{KL}}(p(\cdot\mid x) \parallel q_d(\cdot\mid x)),\qquad
\mathcal{L}=\sum_{d=1}^M P(d)\mathcal{L}_d.
```

先在领域 $d$ 内对题目取平均，得到 $\mathcal{L}_ d$；再用抽到该领域的概率加权。这里每个 KL 比较的是**完整回答分布**，不是把老师的 logits 平均后再算一次 KL。

混合比例和域内抽题分布固定，求导可逐项进行。沿用上一章的 $S_t=\nabla_\theta\log p(y_t\mid h_t)$，令 $r_u^{(d)}=\log q_d(y_u\mid h_u)-\log p(y_u\mid h_u)$。现在最小化正 KL，故有负号：

```math
\nabla_\theta\mathcal{L}
=-\sum_d P(d)\mathbb{E}_{x\mid d,\thinspace y\sim p}
\left[\sum_t S_t\sum_{u=t}^{|y|} r_u^{(d)}\right].
```

### 在打分前按行分组

先抽领域和题目，由旧学生完成回答。观察上式的内层和：从当前位置到结尾，老师的领域下标始终是同一个 $d$。

实作中常用局部近似。若有完整 logits，可直接对每个固定前缀的词表 Reverse KL 求导；若只有已采动作的分数，按下列流程。两者都不同于上式的未来累积信用。

```python
with torch.no_grad():
    selected = torch.empty_like(old)
    for d, teacher in enumerate(teachers):
        rows = teacher_ids == d
        if rows.any():
            selected[rows] = teacher(input_ids[rows])
    A = (selected - old).masked_fill(~mask, 0)
```

把写回原行序的局部优势交给上升代理目标。若先把所有老师的结果拼起来，第一个分数未必属于第一条轨迹。

### 分母如何改变课程

令 $g_{it}$ 为逐动作损失梯度， $L_i\gt 0$ 为有效长度， $H_i=\sum_t g_{it}$。下面比较两种归约，并非声称它们都无偏估计原始序列目标。

```math
\hat{G}_{\mathrm{seq}}=\frac{1}{N}\sum_i\frac{H_i}{L_i},
\qquad
\mathbb{E}[\hat{G}_{\mathrm{seq}}]=\sum_d P(d)\mathbb{E}[H_i/L_i\mid d].
```

先把每行的 $H_i$ 除以自己的 $L_i$，一行就只剩一票。回到排序题，无论调试记录有多长，代码这行始终占一半。

逐 token 平均则是两个随机和之比。记 $\bar{L}_ d=\mathbb{E}[L_i\mid d]$， $\bar{g}_ d=\mathbb{E}[H_i\mid d]/\bar{L}_ d$。独立同分布采样且均值有限时，分子分母各除以 N，用大数定律：

```math
\hat{G}_{\mathrm{tok}}=\frac{\sum_i H_i/N}{\sum_i L_i/N}
\xrightarrow{p}\sum_d
\frac{P(d)\bar{L}_d}{\sum_j P(j)\bar{L}_j}\bar{g}_d.
```

因此相对抽题比例，领域权重乘上了域均长与总体均长之比。若长度与难度相关，域内的 $\mathbb{E}[H_i/L_i\mid d]$ 也未必等于 $\bar{g}_ d$。只调域间比例，无法消除域内长题的额外权重。

把大数定律这一步拆开看：分子趋于 $\sum_d P(d)\bar{L}_ d\bar{g}_ d$，分母趋于正数 $\sum_d P(d)\bar{L}_ d$。相除得到的是大样本极限，不能把小批次比值的期望直接写成期望之比。

| 归约方式 | 第 i 条回答中单个动作的系数 | 加长调试记录的影响 |
|---|---|---|
| 先按回答平均 | $1/(N L_i)$ | 同一条回答内的动作平分原来的份额 |
| 直接按动作平均 | $1/\sum_j L_j$ | 所有动作等权，较长的回答占比增大 |

## 4. 工程实战与常见踩坑

怎么判断证明题没进步是不是代码题造成的？取同一检查点，分别算两域的梯度。只沿领域 a 做步长为 $\eta$ 的梯度下降，领域 b 的一阶变化为：

```math
\mathcal{L}_b(\theta-\eta\nabla\mathcal{L}_a)-\mathcal{L}_b(\theta)
=-\eta\nabla\mathcal{L}_b^\top\nabla\mathcal{L}_a+o(\eta).
```

点积为负，右边的主项就为正。即便把两域的平均权重调成相等，冲突也不会自动消失。

> [!WARNING]
> 路由不是平均老师。比如同一动作的两位老师打分为 −1、−7，旧学生为 −3。选第一位得到 +2，平均 log-prob 却得到 −1，更新方向反了。

> [!TIP]
> 分域记录有效长度、差值分布和梯度范数。起点差距大的域可能方差更高。若 $\nabla\mathcal{L}_ a^\top\nabla\mathcal{L}_ b\lt 0$，沿 a 的负梯度走一小步会一阶增大 b 的损失。除了单科成绩，还要测试需要数学与代码的组合题。

> [!NOTE]
> 比较总 FLOPs 时要计入专家训练。教材引用的研究中，外部现成老师并未稳定胜过等总算力的直接 GRPO；复用学生自己的 GRPO 检查点在蒸馏阶段更高效。这是两个不同的成本口径。

## 5. 动手实现与互动自测

- 回顾 [25_distillation.py](../../../exercises/25_distillation.py) · [测试](../../../tests/test_25_distillation.py) · [参考实现](../../../reference/25_distillation.py)

25b 的 `mopd_token_advantages` 接收完整学生轨迹 `input_ids [B,T+1]` 和路由编号 `teacher_ids [B]`。例如编号为 `[2,0,2]` 时，教师 2 一次处理第 0、2 行，教师 0 只处理第 1 行，教师 1 不调用。三位教师合计处理 3 条轨迹，而不是先给全部 9 个样本与教师组合打分。

在 `torch.no_grad()` 下调用各组的 `teachers[d](ids)`。打分函数接收 `[N,T+1]`，返回 `ids[:,1:]` 中每个词元在对应前缀下的对数概率 `[N,T]`。先按原行序写回，再减去 `old [B,T]`，用布尔 `mask` 将非动作置零。动作掩码不用于裁剪教师输入，因为提示词也是前缀的一部分。

选中老师后，结果应与 `opd_token_advantages` 一致。对照 `opd_sequence_advantages` 的后缀和、`opd_reverse_kl` 的采样与全词表分支，以及 `hybrid_advantages` 的结果奖励混合，区分选老师、分信用和组合奖励。

按下表手动还原一次。`teacher_ids` 是从 0 开始的合法整数索引。打分结果的 dtype 和设备与 `old` 一致，最终返回脱图的 `[B,T]`。每位活跃老师只调用一次。

| 老师 | 输入的原行号 | 写回位置 |
|---|---|---|
| 0 | 1 | 第 1 行 |
| 1 | 空 | 跳过 |
| 2 | 0、2 | 第 0、2 行 |

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 25
```

### 自测

1. 按 token 平均，若代码平均长九倍，怎样调抽题比例让两域的长期 token 份额相等？

<details>
<summary>查看答案</summary>

令代码抽题概率为 $u$。要满足 $9u=1-u$，解得 $u=0.1$，即数学 90%、代码 10%。这是长期 token 份额相等的条件，不保证每个批次或梯度范数相等。

</details>

2. 为什么单域成绩都高仍可能做不好跨域任务？

<details>
<summary>查看答案</summary>

单域评测没有要求学生把证明里的不变量变成程序里的边界检查。两个梯度也可能冲突。可留出一组既要推导又要实现的题，分别检查推导、程序和两者的一致性。

</details>

## 6. 本章小结与延伸阅读

- 先按领域选择老师，再给学生原来的前缀打分。
- 按动作平均会把领域抽题比例再乘上平均长度，并重新归一化。
- 分别检查领域权重、梯度冲突和跨领域迁移。

现在知道了怎样分配数学题和代码题。可同是数学题，有的早已全对，有的十次也做不出一次。第 15 章把预算细分到题目，追踪难度如何随学生变化。

**延伸阅读**

[DeepSeek-V4.1-Flash](https://arxiv.org/html/2609.19969v1) · [蒸馏与 GRPO 的算力比较](https://arxiv.org/html/2611.08453) · [算法索引](../../../ALGORITHMS.md)

---

[上一章: 13](ch13_opd.md) · [教程目录](../README.md) · [下一章: 15](ch15_data_curriculum.md)
