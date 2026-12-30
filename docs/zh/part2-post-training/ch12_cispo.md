**简体中文** · [English](../../en/part2-post-training/ch12_cispo.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 12 章 · CISPO：截断权重，保留梯度

> [!NOTE]
> **核心问题**：同一个上界，为什么 PPO 的斜率为零，CISPO 却还能学？
>
> **学习目标**：沿计算图求导，用正负优势判断裁剪效果，写出多轮重放。
>
> **先修与练习**：第 7、9、11 章；主练习 24，回顾 20。
>
> **预计用时**：约 35 分钟。

## 1. 问题背景与核心直觉

你在检查一道几何题的训练日志。十份答案里，只有一份想到了“过顶点作平行线”。验证器判它正确。第一轮更新后，在“过顶点作”这个前缀上，表示“平行”的 token 概率从 0.1 涨到 0.2。第二轮仍然重放这份答案，概率还会受到这个位置的直接推动吗？

把问题交给 PPO-Clip，答案取决于它有没有走到平坦分支。MiniMax-M1 提出的 Clipped Importance Sampling Policy Optimization（CISPO）给出另一种处理：**给这个动作的权重设上限，同时保留对数概率的梯度**。

先别看整批 loss。只盯住这一个位置，把新 log-prob 往右挪一点，看看哪个目标还会变。

## 2. 图解与数值示例

![图 08：从 GRPO 到 CISPO，最后一行只冻结裁剪后的重要性权重](../../../assets/figures/fig08_rlvr_family_compare.svg)

从倒数第二行读起。GSPO 用整条回答的几何平均比率做一次裁剪决定。最后一行的 CISPO 回到单个 token，注意 `sg` 只包住权重。图中的归一化常数在练习 24 里取有效动作总数。

假设这十份答案只有这一份得了 1 分，其余都是 0 分。组均值是 0.1，总体标准差是 0.3。手算时忽略数值稳定项，这份答案的优势就是 $(1-0.1)/0.3=3$。取上界 1.2，单独看一个动作的最大化目标：

```math
\begin{aligned}
r &= 0.2/0.1=2,\qquad w=\min(2,1.2)=1.2,\\
J_{\mathrm{PPO}} &= \min(2\cdot3,1.2\cdot3)=3.6,\\
J_{\mathrm{CISPO}} &= \mathrm{sg}(1.2)\cdot3\cdot\log 0.2.
\end{aligned}
```

PPO 取较小的 3.6。再提高一点概率，较小项仍是 3.6。CISPO 则拿 3.6 **乘**上新 log-prob，所以 3.6 恰好是斜率。

| 优势 | PPO 选中的值 | PPO 对新 log-prob 的斜率 | CISPO 的反传系数 |
|---|---|---|---|
| 3 | 3.6 | 0 | 3.6 |
| −3 | −6 | −6 | −3.6 |

把优势翻成负数再看一次。PPO 选择更负的 −6，此时比率仍参与求导。CISPO 把这次过大的反向纠偏也压低了。

## 3. 数学推导与算法原理

### 从乘积法则看 Stop-Gradient

令 $h_{it}=(x_i,y_{i,\lt t})$， $\ell_{it}=\log\pi_\theta(y_{it}\mid h_{it})$。旧策略和优势固定。省略下标，取 $a=1-\epsilon_{\mathrm{low}}$、 $b=1+\epsilon_{\mathrm{high}}$：

```math
r=e^{\ell-\ell_{\mathrm{old}}},\qquad w=\min(b,\max(a,r)),\qquad
J_{\mathrm{PPO}}=\min(rA,wA).
```

PPO 在未饱和分支利用 $\nabla_\theta r=r\nabla_\theta\ell$。CISPO 改用下面的目标。 $m$ 标记有效动作， $\mathrm{sg}$ 前向原样返回，反向导数为零。

```math
J_{\mathrm{CISPO}}=\mathbb{E}\left[
\frac{\sum_{i,t}m_{it}\mathrm{sg}(w_{it})A_i\ell_{it}}
{\sum_{i,t}m_{it}}\right].
```

```math
\nabla_\theta J_{it}
=A_i\ell_{it}\underbrace{\nabla_\theta\mathrm{sg}(w_{it})}_{0}
+w_{it}A_i\nabla_\theta\ell_{it}.
```

第一项为零，第二项就是手算的来源。注意区分两件事：每次前向都按最新的 $r$ 重算 $w$；在这次反向中， $w$ 却被当作常数。因此不能靠反复重算前向值做有限差分来检验这个 stop-gradient。

### 读懂六种裁剪情形

同一组边界下，下表给出乘在 $A\nabla_\theta\ell$ 前的系数（边界取区间内约定）。

| $A$ | $r$ | PPO-Clip | CISPO |
|---|---|---|---|
| $\gt 0$ | $r\lt a$ | $r$ | $a$ |
| $\gt 0$ | $a\le r\le b$ | $r$ | $r$ |
| $\gt 0$ | $r\gt b$ | 0 | $b$ |
| $\lt 0$ | $r\lt a$ | 0 | $a$ |
| $\lt 0$ | $a\le r\le b$ | $r$ | $r$ |
| $\lt 0$ | $r\gt b$ | $r$ | $b$ |

读表时先看优势符号。正优势下，取最小值等于挑较小的比率；负优势下，乘负数颠倒大小，反而挑较大的比率。CISPO 不用做这次分支选择。

若 $a\gt 0$，非零优势不会因裁剪而失去梯度通路。MiniMax-M1 和练习只设上界，即 $a=0$，很小的比率不会被抬高。

### 一次采样，多次更新

下面的伪代码用行索引选取整组提示。旧分数和优势放在循环外；更新后的模型只能改变重放的概率。训练器做梯度下降，所以要给增益加负号。

```python
ids, mask, old = rollout_without_grad()
scores = verify(ids, mask)
A = (scores - group_mean(scores)) / (population_std(scores) + 1e-6)
for epoch in range(epochs):
    for batch in prompt_batches(ids):
        optimizer.zero_grad()
        count = mask[batch].sum()
        for rows in micro_batches(batch):
            new = replay_log_probs(ids[rows])
            w = (new - old[rows]).exp().clamp_max(max_ratio).detach()
            gain = w * A[rows, :, None] * new
            loss = -gain[mask[rows]].sum() / count
            loss.backward()
        optimizer.step()
```

## 4. 从公式到代码与工程细节

把一个 mini-batch 拆成两个 micro-batch，分别有 2 和 8 个有效动作。假设各自的平均损失是 1 和 3。正确结果是 $(2\cdot1+8\cdot3)/10=2.6$，直接平均两批却只有 2。检查梯度累积时，先固定这个分母，再检查裁剪。

> [!WARNING]
> 不做 detach 时，区间内对 $rA\ell$ 求导会多出 $rA\ell\nabla_\theta\ell$，甚至可能翻转方向。若把整个乘积 detach，连要保留的通路也断了。

> [!NOTE]
> 新旧策略一致且区间包含 1 时，第一步两者的策略梯度相同，损失数值却未必相同。之后的更新仍可把概率推得更远。上界既不约束实际比率，也不限制整个梯度范数。

> [!TIP]
> 比较变体时先问“哪两个策略”，再问“裁什么”。DAPO 放宽 PPO 上界，GSPO 裁长度归一化的序列比率，CISPO 冻结新旧策略的权重。[第 17.3 章](ch17c_rl_mismatch_sandboxes.md) 的 TIS 则校正同一快照下训练与推理引擎的偏差。

## 5. 配套练习与思考题

- 主练习 [24_cispo_step.py](../../../exercises/24_cispo_step.py) · [测试](../../../tests/test_24_cispo_step.py) · [参考实现](../../../reference/24_cispo_step.py)
- 回顾 [20_rlvr_variants.py](../../../exercises/20_rlvr_variants.py) · [测试](../../../tests/test_20_rlvr_variants.py) · [参考实现](../../../reference/20_rlvr_variants.py)

### 实现清单

1. **检查输入。** 独立实现 `cispo_step`，关闭 dropout。`prompt_ids` 和必填的布尔 `attention_mask` 都是 `[B,P]`，只允许左填充，拒绝空行或中间有缺口的提示。采样前要求 `group_size`（G）至少为 2，`max_new_tokens`（T）和 `epochs`（默认 2）至少为 1，`temperature`（默认 1）有限且为正，否则抛出 `ValueError`。
2. **缓存生成。** 每条提示及掩码连续复制 G 次。无梯度调用 `prefill`，之后用 `decode` 输入最新的 `[N,1]` 个 ID 和完整前缀掩码。存活行减少时，先按局部索引调用 `select_cache`。仅对未结束行按原顺序前向，用 `torch.multinomial(probs, 1, generator=generator)` 抽样。保留首个 EOS 0，其后补零至 T 且掩码为假，全部结束即停。冻结生成时的 `old_log_probs`。
3. **固定优势。** 对回答 `[B,G,T]` 调一次 `verify(ids, mask)`。分数 `[B,G]` 非有限则在更新前抛出 `ValueError`。逐题减均值、除以总体标准差加 `1e-6`，冻结并广播到有效词元。
4. **重放。** 每个 micro-batch 对固定提示与回答做一次可微前向，不用缓存、不重采样。拼接两段掩码，按输入宽度截取后传给 `attention_mask=`。`P-1+t` 预测从零开始的回答词元 t。两遍 logits 均除以同一温度，概率、分数、损失用 FP32。

- 练习 20 的 `cispo_loss` 接收 `[N,T]` 的逐 token 输入，仅 `new` 求导。对照 `informative_groups`, `dapo_loss`, `dr_grpo_loss`, `gspo_loss`, `overlong_penalty`，分别找出筛选、归一化和长度惩罚发生在哪里。

两个必填正整数 `mini_batch_size`、`micro_batch_size` 均按提示计，不能拆组。`shuffle=False` 为默认值；开启后每轮用指定 generator 做一次 `randperm`。每个 mini-batch 清一次梯度、更新一次。逐块计算 `w = exp(new - old).clamp_max(max_ratio).detach()`（默认上限 1.2，无下限），把有效位置的 `-w * A * new` 之和除以整个 mini-batch 的有效词元数再反传。只有显式的 `new` 求导。

返回脱图字典：`ids`、布尔 `mask`、`old_log_probs`、`advantages` 都是仅含回答的 `[B,G,T]`，无效位清零；`losses [epochs]` 按每轮更新前的分子之和除以该轮有效词元总数，计入尾批。

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 24
POSTTRAINLAB_TARGET=exercises bash run-test 20
```

### 自测

1. 为什么只测第一轮斜率可能漏掉裁剪错误？

<details>
<summary>查看答案</summary>

初次重放若分布一致， $r=1$，裁剪还没有生效。用 $r=2$ 和正优势再测，PPO 的斜率为 0，CISPO 为 $1.2A$。另取区间内的点检查是否误让权重参与求导。

</details>

2. 当 $A\lt 0,r=0.1$ 时，正下界和仅设上界的版本有何差别？

<details>
<summary>查看答案</summary>

下界为 0.8 时系数为 $0.8A$；只设 1.2 的上界时为 $0.1A$。两者都降低该动作的概率，但前者对 log-prob 的负向信号强八倍。

</details>

## 6. 本章小结与延伸阅读

- PPO 在两个增益之间取最小值，优势符号决定哪一侧会变平。
- CISPO 冻结裁剪后的权重，显式 log-prob 仍然可导。
- 重放时固定生成记录，累积时按整个 mini-batch 的有效动作数归一化。

平行线这一步现在能收到梯度了。可是验证器只判了整份证明正确，怎么知道哪一步最值得鼓励？第 13 章请老师沿着学生的解法逐步打分。

**延伸阅读**

[MiniMax-M1](https://arxiv.org/html/2506.13585) · [MiniMax-M2.5](https://huggingface.co/MiniMaxAI/MiniMax-M2.5) · [算法索引](../../../ALGORITHMS.md)

---

[上一章: 11](ch11_gspo.md) · [教程目录](../README.md) · [下一章: 13](ch13_opd.md)
