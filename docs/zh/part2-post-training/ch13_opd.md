**简体中文** · [English](../../en/part2-post-training/ch13_opd.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 13 章 · 在学生走过的路上教它：On-Policy Distillation（OPD）

> [!NOTE]
> **核心问题**：学生和老师在第一步意见一致，为什么这一步仍可能收到负信用？
>
> **学习目标**：从序列 KL 推出后缀和，区分逐词采样、全词表求和与结果奖励。
>
> **先修与练习**：第 3、6、12 章；练习 25、26。
>
> **预计用时**：约 45 分钟。

## 1. 为什么需要它？一个真实场景

还记得那条平行线吗？老师给的标准答案全程用代数。学生读过许多这样的解答，可一到考试，第一句偏偏写了“过顶点作平行线”。

现在把纸递给老师。与其让老师另写一份标准答案，不如指着学生的下一句问：“**既然线已经画了，这一步你会怎么选？**” 离线 SFT 的示范里可能根本没有这个前缀。这正是 Exposure Bias 的一个来源。

On-Policy Distillation（OPD）让学生生成前缀，再让冻结的老师沿原路打分。至于比较哪个方向的 KL、后面的错误要不要算到第一步头上，还得分别决定。

## 2. 一图看懂与直觉推导

![图 09：离线示范由老师续写，OPD 在学生的前缀上逐词反馈](../../../assets/figures/fig09_opd_mopd_distill.svg)

先读前三行。第一行由老师提供示范；第二、三行都让学生写，区别在于何时收到反馈。图中第二行的正数表示老师比学生更看好这个动作，不代表动作一定正确。

设学生在三次动作间收到一次工具观察。用老师减学生的 log-prob 作即时信号，观察不计分：

| 信号 | 动作 1 | 工具观察 | 动作 2 | 动作 3 |
|---|---:|---:|---:|---:|
| 动作掩码 | 1 | 0 | 1 | 1 |
| 局部差值 | 0 | 0 | −2 | +0.5 |
| 后缀和 | −1.5 | 0 | −1.5 | +0.5 |

从右往左算。最后一步拿到 0.5，倒数第二步拿到 $-2+0.5=-1.5$。跨过观察时，输出写零，手里的累计值却不能清零。因此第一步拿到 $0+(-1.5)=-1.5$。

第一步两者意见一致。局部更新只纠正后面的动作；序列更新却连“画辅助线”这一步也给了负信用。单条样本不能断言这条线不该画，还要看多次采样的后续代价。

## 3. 核心数学与算法拆解

### 两种期望

固定提示 $x$，记学生为 $p=\pi_\theta$，老师为 $q$， $h_t=(x,y_{\lt t})$。自回归分解 $p(y\mid x)=\prod_t p(y_t\mid h_t)$ 对老师同样成立。于是：

```math
D_{\mathrm{KL}}(q \parallel p)=C_q-\mathbb{E}_{y\sim q}\sum_t\log p(y_t\mid h_t),
```

```math
J=-D_{\mathrm{KL}}(p \parallel q)=\mathbb{E}_{y\sim p}\sum_t r_t,\qquad
r_t=\log q(y_t\mid h_t)-\log p(y_t\mid h_t).
```

常数 $C_q=\mathbb{E}_ {y\sim q}\log q(y\mid x)$。展开 KL 时看两处：谁在期望的下标里，谁就负责生成；把整条序列的概率取对数，乘积就变成逐步相加。以下假设相关概率有共同支持，且可交换求导与求和。

第一式的常数与学生无关，最小化它就是老师样本上的 SFT。Forward KL 倾向覆盖老师的模式：漏掉老师赋正概率的答案，损失可趋于无穷。第二式最大化负 Reverse KL，学生把概率放在老师几乎排除的答案上代价很大；容量有限时可以集中模仿少数模式。最后再对提示池取平均。

### 为什么精确梯度要向后看？

记 $S_t=\nabla_\theta\log p(y_t\mid h_t)$。对 $\sum_y p(y)\log(q(y)/p(y))$ 用乘积法则。固定老师，分别对采样概率和对数中的学生概率求导：

```math
\nabla_\theta J
=\sum_y \nabla_\theta p(y)\log\frac{q(y)}{p(y)}
-\sum_y p(y)\nabla_\theta\log p(y).
```

后一项在期望中消掉：

```math
-\sum_y p(y)\nabla_\theta\log p(y)
=-\nabla_\theta\sum_y p(y)=0.
```

剩下的是采样分布的导数。代入 $\nabla_\theta p(y)=p(y)\sum_t S_t$ 得到 $\sum_{t,u}\mathbb{E}[S_t r_u]$。当 $u\lt t$，给定前缀后 $r_u$ 已确定，未来续写的条件概率求和为 1，而

```math
\mathbb{E}[S_t\mid h_t]=\sum_v\nabla_\theta p(v\mid h_t)=0.
```

所以只能删去过去，不能删去未来。当前动作会改变未来前缀：

```math
\nabla_\theta J=\mathbb{E}_{y\sim p}\left[\sum_t S_t\sum_{u=t}^{|y|}r_u\right].
```

### 固定前缀后，精确到哪一层？

若改为固定旧学生前缀分布 $d_{\mathrm{old}}$，只最大化下一步的负 KL，同样的归一化证明只在词表内做一次：

```math
\nabla_\theta\mathbb{E}_{h_t\sim d_{\mathrm{old}}}
[-D_{\mathrm{KL}}(p(\cdot\mid h_t) \parallel q(\cdot\mid h_t))]
=\mathbb{E}_{h_t\sim d_{\mathrm{old}},\thinspace y_t\sim p}[S_t r_t].
```

PPO 即便固定前缀，也能用精确优势携带未来影响。这里主动换成了即时差值。全词表求和消除给定前缀的抽样噪声，刷新 rollout 改变覆盖范围，两者都补不回未来项。

| 计算方式 | 在哪里取期望 | 动作得到什么信用 |
|---|---|---|
| 局部采样 | 固定前缀，抽一个动作 | 即时差值 $r_t$ |
| 局部全词表 | 固定前缀，对所有动作加权求和 | 精确的条件期望，仍只看这一步 |
| 序列采样 | 从学生策略重新抽整条路径 | 含未来差值的后缀和 |

### 从局部信号到混合训练

```python
ids, mask, old = sample_student(tasks)
teacher_logp = score_frozen_teacher(tasks, ids)
local = (teacher_logp - old).detach().masked_fill(~mask, 0)
credit = local
if hybrid:
    credit = (centered_outcome[:, None] + weight * local).detach().masked_fill(~mask, 0)
maximize_masked_gain(credit, mask)  # PPO, DAPO or CISPO
```

结果型 GRPO 给整条回答同一优势，OPD 则指出具体分歧。也可用冻结的学生副本做 Context Self-Distillation：仅老师看到参考解或报错 $c$，用 $\log q(y_t\mid x,c,y_{\lt t})$ 打分，学生仍只看正常输入。

## 4. 工程实战与常见踩坑

拿第二个动作做一次符号检查。若老师给 −3、旧学生给 −1，局部优势为 −2。最大化时要压低这个动作；写成最小化损失就得再加一个负号。别把这一负号和 KL 的方向混在一起。

> [!WARNING]
> 老师偏好不等于正确性。若老师不擅长几何，可能压制正确的辅助线解法。用独立 Verifier 检查高分歧答案，再决定 RLVR 和 OPD 的权重。

> [!TIP]
> 练习中的采样损失可为负。令 $s,t$ 为学生和老师在抽中 token 上的 log-prob。比率 $e^{s-\mathrm{sg}(s)}$ 前向为 1，反向提供 $\nabla_\theta s$。直接替换成常数会切断梯度；直接对 $s-t$ 求导又丢掉了分歧权重。

> [!NOTE]
> 观察可以改变下一个动作的分布，但不由学生采样。若观察处有 NaN，先用掩码替换为零，再做反向累加，最后再屏蔽输出；直接乘零仍会留下 NaN。

## 5. 动手实现与互动自测

- 主练习 [25_distillation.py](../../../exercises/25_distillation.py) · [测试](../../../tests/test_25_distillation.py) · [参考实现](../../../reference/25_distillation.py)
- 主练习 [26_opd_step.py](../../../exercises/26_opd_step.py) · [测试](../../../tests/test_26_opd_step.py) · [参考实现](../../../reference/26_opd_step.py)

### 练习 25：对齐信用

练习 25 的 `mask` 为 `[B,T]`，只在动作上计入损失或信用。

- `opd_reverse_kl`：对齐 `[B,T,V]` logits，冻结老师。有 `ids` 时对有效位置平均 `exp(s - s.detach()) * (s - t).detach()`；无 ids 时逐前缀精确求 $\sum_v p_v(\log p_v-\log q_v)$ 再平均。
- `opd_token_advantages` 返回老师减旧学生；`opd_sequence_advantages` 反向累加，观察处输出零但不断链。`mopd_token_advantages` 先按教师分组打分，再按原行序取局部差值。`hybrid_advantages` 将已中心化的 `[B]` 结果广播后加上加权局部项。四者都返回脱图的 `[B,T]`，非动作清零。

`opd_reverse_kl` 至少要有一个有效动作；`ids [B,T]` 来自当前学生。先用上表的掩码检查后缀和，再检查全词表分支。

### 练习 26：完成一次更新

1. **生成。** 独立实现 `opd_step`，关闭 dropout。`prompt_ids` 与必填布尔 `attention_mask` 均为 `[B,P]`，只允许左填充，拒绝空行和中间有缺口的提示。`max_new_tokens`（T）小于 1，或 `temperature`（默认 1）非正或非有限时抛出 `ValueError`。学生无梯度调用 `prefill`，随后必须用 `decode` 输入最新的 `[N,1]` 个 ID 和完整前缀掩码；存活行减少时先按局部索引调用 `select_cache`。
2. **记录。** 每步按原顺序仅对未结束行前向，用 `torch.multinomial(probs, 1, generator=generator)` 抽样，全部结束即停。保留首个 EOS 0，其后补零至 T，填充位置掩码为假。始终以生成时实际选中词元的学生对数概率为冻结的 `old`，不能改用回放值脱图。
3. **对齐。** 固定完整提示和回答，不重采样。学生做一次可微批量重放，老师在相同前缀下用 `no_grad` 打分。两者均不用缓存，均通过 `attention_mask=` 传入已拼接回答掩码并截到输入宽度的掩码。用 `P-1+t` 预测从零开始的回答词元 t。仅学生的生成和重放 logits 除以温度，老师温度固定为 1。概率、分数和损失用 FP32。
4. **更新。** 按采样 ID 取学生与老师的对数概率 `s`、`t`。冻结 `A=t-old`，保留 `exp(s-old)` 的学生梯度，最小化有效词元的 `-exp(s-old) * A` 均值。清梯度、反传，只更新学生一次。返回脱图的 `(ids, mask, loss)`：回答 ID 和布尔掩码均为 `[B,T]`，更新前的标量损失可以为负。

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 25
POSTTRAINLAB_TARGET=exercises bash run-test 26
```

### 自测

1. 若第一步局部差为零，什么情况下它仍会收到负的序列信用？

<details>
<summary>查看答案</summary>

后续动作的差值之和为负时。例子里两个后续动作合计 −1.5，观察不打断累加。换一条续写，符号也可能改变。

</details>

2. 为什么逐前缀精确计算 KL 仍不能得到完整序列梯度？

<details>
<summary>查看答案</summary>

全词表求和只消除了给定前缀下的抽样噪声。当前动作还会改变将来访问哪些前缀；固定前缀的目标没有对这项变化求导。

</details>

## 6. 本章小结与延伸阅读

- 谁写前缀、KL 的方向和信用的时间范围是三个选择。
- 序列梯度删去过去项，保留当前与未来项。
- 采样损失靠比率传递梯度；词表求和提高的是局部精度。

如果代数老师不擅长几何，学生画的平行线也许会被误判。第 14 章把批改任务分给不同专家，看看谁最终对学生影响最大。

**延伸阅读**

[On-Policy Distillation of Language Models](https://arxiv.org/html/2306.13649) · [算法索引](../../../ALGORITHMS.md)

---

[上一章: 12](ch12_cispo.md) · [教程目录](../README.md) · [下一章: 14](ch14_mopd.md)
