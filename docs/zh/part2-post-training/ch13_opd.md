**简体中文** · [English](../../en/part2-post-training/ch13_opd.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 13 章 · 同策略蒸馏（OPD）与序列 KL

> [!NOTE]
> **核心问题**：学生和老师在第一步意见一致，为什么这一步仍可能收到负信用？
>
> **学习目标**：从序列 KL 推出后缀和，区分逐词采样、全词表求和与结果奖励。
>
> **先修与练习**：第 3、6、12 章；练习 25、26。
>
> **预计用时**：约 45 分钟。

## 1. 问题背景与核心直觉

一道几何题有两种解法。老师的示范先设未知数，随后列方程。学生读过许多这样的解答，独立作答时却写下了另一句开头：“过顶点作一条平行线。”

现在把纸递给老师。与其让老师另写一份标准答案，不如指着学生的下一句问：“**既然线已经画了，这一步你会怎么选？**” 离线 SFT 的示范里可能根本没有这个前缀。这正是 Exposure Bias 的一个来源。

On-Policy Distillation（OPD）让学生生成前缀，再让冻结的老师沿原路打分。至于比较哪个方向的 KL、后面的错误要不要算到第一步头上，还得分别决定。

这里有一个容易忽略的区别。即使学生每一步都用自己的参数计算概率，只要输入的前缀来自老师的示范，训练所见的仍是老师走过的路径。反过来，学生写完以后，老师完全可以一次前向就批改整篇答案。是否 on-policy 取决于谁生成了被评分的路径，而不取决于打分时是否逐步解码。

## 2. 图解与数值示例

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

还可以问一个更严格的问题。假如这两个模型给“画辅助线”的概率完全一样，而且从这里开始重做许多次，第一步的**平均梯度**也可能不为零吗？要回答它，需要分清两种不同的期望。

## 3. 数学推导与算法原理

### 离线示范与学生采样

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

先对老师生成的示范求导。记 $S_t=\nabla_\theta\log p(y_t\mid h_t)$。老师冻结，所以抽到某份示范的概率与学生参数无关。若把目标写成最大化，便有

```math
\begin{aligned}
\nabla_\theta[-D_{\mathrm{KL}}(q\parallel p)]
&=\nabla_\theta\sum_y q(y\mid x)\sum_t\log p(y_t\mid h_t)\\
&=\sum_y q(y\mid x)\sum_t S_t
=\mathbb{E}_{y\sim q}\left[\sum_t S_t\right].
\end{aligned}
```

这就是从学生角度看属于 off-policy 的 SFT 蒸馏。若一批示范全部用代数，学生就从未在“已经画好平行线”的前缀上练习下一步。共享参数仍可能让几何能力受益，但这批数据没有直接示范该怎样接下去。严格说来，只有示范确实来自 $q$ 时，上式才对应这个老师的 Forward KL；筛选过的示范会改变外层分布。

### 序列 Reverse KL 的策略梯度

现在让学生作答。对比刚才的推导， $p$ 出现了两次：它决定哪份回答会被抽到，又出现在这份回答的评分里。省略固定的提示，对 $\sum_y p(y)\log(q(y)/p(y))$ 用乘积法则，分别对这两处求导：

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

注意，消掉的是所有回答加权后的和。单独拿出一份回答，对数概率的导数一般不为零。这说明了为什么实现时可以冻结差值作为权重，却仍得保留一条经过学生概率的求导路径。

剩下的是采样分布的导数。代入 $\nabla_\theta p(y)=p(y)\sum_t S_t$ 得到 $\sum_{t,u}\mathbb{E}[S_t r_u]$。当 $u\lt t$，给定前缀后 $r_u$ 已确定，未来续写的条件概率求和为 1，而

```math
\mathbb{E}[S_t\mid h_t]=\sum_v\nabla_\theta p(v\mid h_t)=0.
```

于是对 $u\lt t$，有 $\mathbb{E}[S_t r_u]=\mathbb{E}[r_u\mathbb{E}[S_t\mid h_t]]=0$。只看两步，就能看清哪一项不能删：

```math
\begin{aligned}
\mathbb{E}[(S_1+S_2)(r_1+r_2)]
&=\mathbb{E}[S_1r_1+S_1r_2+S_2r_1+S_2r_2]\\
&=\mathbb{E}[S_1(r_1+r_2)+S_2r_2].
\end{aligned}
```

第二步没法改变第一步已经产生的差值，所以 $S_2r_1$ 消失。第一步却决定了第二步是在列方程还是在处理一条平行线， $S_1r_2$ 必须保留。推广到任意长度，就是从当前动作起向后求和：

```math
\nabla_\theta J=\mathbb{E}_{y\sim p}\left[\sum_t S_t\sum_{u=t}^{|y|}r_u\right].
```

### 两个起点概率相同的解法

回到几何题。让学生用一个独立的 logit $z$ 控制画线概率 $a=\sigma(z)$，其余概率分给代数。老师两种解法各选一半。为了单独研究第一步，先固定两个分支的续写分布。设学生在代数分支与老师完全一致，在几何分支上，续写的 Reverse KL 为 2。

条件于画线，后续对数差的期望就是 −2；条件于代数则为 0。先对每个分支内部取平均，再按进入分支的概率加权，得到

```math
J(z)=-D_{\mathrm{KL}}\bigl(\mathrm{Bern}(a)\parallel\mathrm{Bern}(1/2)\bigr)
+a(-2)+(1-a)0.
```

当 $a=1/2$ 时，两者的第一步分布相同，第一项已经取到最大值，导数为零。第二项的导数却是 $-2a(1-a)=-0.5$。所以即使平均掉所有采样噪声，序列目标仍倾向于降低画线的概率。只在起点匹配下一步分布，看不到这个效应。

这也指出了目标的局限。减少走进困难分支的机会，与真正学会在困难分支上继续推理，都能降低序列 KL。要区分两者，可以固定“画平行线”这个开头，单独评估后续解题的成功率。

### 固定前缀下的局部目标

若改为固定旧学生前缀分布 $d_{\mathrm{old}}$，只最大化下一步的负 KL，同样的归一化证明只在词表内做一次：

```math
\nabla_\theta\mathbb{E}_{h_t\sim d_{\mathrm{old}}}
[-D_{\mathrm{KL}}(p(\cdot\mid h_t) \parallel q(\cdot\mid h_t))]
=\mathbb{E}_{h_t\sim d_{\mathrm{old}},\thinspace y_t\sim p}[S_t r_t].
```

若词表足够小，可以把右侧对动作的期望逐项加出来。在同一个学生前缀上，枚举的每一项都用学生概率加权：

```math
\sum_v p(v\mid h_t)\nabla_\theta\log p(v\mid h_t)
\left[\log q(v\mid h_t)-\log p(v\mid h_t)\right].
```

这张词表覆盖了所有可能的下一步，却没有展开每个下一步之后的整棵续写树。在几何例子中，即使把两种开头都枚举完，起点的局部梯度仍是零。

PPO 即便固定前缀，也能用精确优势携带未来影响。这里主动换成了即时差值。全词表求和消除给定前缀的抽样噪声，刷新 rollout 改变覆盖范围，两者都补不回未来项。

| 计算方式 | 在哪里取期望 | 动作得到什么信用 |
|---|---|---|
| 局部采样 | 固定前缀，抽一个动作 | 即时差值 $r_t$ |
| 局部全词表 | 固定前缀，对所有动作加权求和 | 精确的条件期望，仍只看这一步 |
| 序列采样 | 从学生策略重新抽整条路径 | 含未来差值的后缀和 |

### 从局部信号到混合训练

```text
ids, mask, old = sample_student(tasks)
teacher_logp = score_frozen_teacher(tasks, ids)
local = (teacher_logp - old).detach().masked_fill(~mask, 0)
credit = local
if hybrid:
    credit = (centered_outcome[:, None] + weight * local).detach().masked_fill(~mask, 0)
maximize_masked_gain(credit, mask)  # PPO, DAPO or CISPO
```

结果型 GRPO 给整条回答同一优势，OPD 则指出具体分歧。也可用冻结的学生副本做 Context Self-Distillation：仅老师看到参考解或报错 $c$，用 $\log q(y_t\mid x,c,y_{\lt t})$ 打分，学生仍只看正常输入。

## 4. 从公式到代码与工程细节

用第 2 节的三次动作比较局部梯度和序列梯度。为单独观察信用的去向，直接给出老师减旧学生的差值，把回放对数概率相对采样记录的变化记作 `shift`。在采样起点，对数概率每增加一点，一阶收益就是信用乘以这点变化。

```python
import torch

act = torch.tensor([[True, False, True, True]])    # [B, T]
gap = torch.tensor([[0., float("nan"), -2., .5]])
local = gap.detach().masked_fill(~act, 0)
suffix = local.flip(1).cumsum(1).flip(1)
credit = suffix.masked_fill(~act, 0)
shift = torch.zeros(gap.shape, requires_grad=True)
local_loss = -(shift * local).sum() / act.sum()   # per action
path_loss = -(shift * credit).sum() / act.size(0) # per trajectory
g_local, = torch.autograd.grad(local_loss, shift)
g_path, = torch.autograd.grad(path_loss, shift)
torch.testing.assert_close(g_path, torch.tensor([[1.5, 0., 1.5, -.5]]))
```

第一列的损失梯度一个是 0，一个是 +1.5。梯度下降会沿后者降低第一个动作的对数概率。比较其余列时要注意，局部损失按三个动作平均，序列目标先把每条路径的贡献相加，再按一条轨迹平均。即使统一分母，第一列是否为零的区别仍然存在。

练习 26 用的是局部信用。真实采样记录里的 `old` 回答“当时按什么概率抽到”，回放值回答“现在给它多少概率”。即使初次更新时数值接近，两者的来源也不能互换。

拿第二个动作做一次符号检查。若老师给 −3、旧学生给 −1，局部优势为 −2。最大化时要压低这个动作；写成最小化损失就得再加一个负号。别把这一负号和 KL 的方向混在一起。

> [!WARNING]
> 老师偏好不等于正确性。若老师不擅长几何，可能压制正确的辅助线解法。用独立 Verifier 检查高分歧答案，再决定 RLVR 和 OPD 的权重。

> [!TIP]
> 练习中的采样损失可为负。令 $s,t$ 为学生和老师在抽中 token 上的 log-prob。比率 $e^{s-\mathrm{sg}(s)}$ 前向为 1，反向提供 $\nabla_\theta s$。直接替换成常数会切断梯度；直接对 $s-t$ 求导又丢掉了分歧权重。

> [!NOTE]
> 观察可以改变下一个动作的分布，但不由学生采样。若观察处有 NaN，先用掩码替换为零，再做反向累加，最后再屏蔽输出；直接乘零仍会留下 NaN。

## 5. 配套练习与思考题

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

画出平行线之后，学生终于能在自己遇到的前缀上得到反馈。局部蒸馏只问此刻怎样续写；序列 Reverse KL 还会改变学生下一次走进这条分支的概率。若学生后来很少再画线，仅凭总体 KL 下降，无法判断它是学会了几何，还是更常改用代数。

如果代数老师不擅长几何，学生画的平行线也许会被误判。第 14 章把批改任务分给不同专家，看看谁最终对学生影响最大。

读下文的蒸馏论文时，可以分别标注生成前缀的分布、比较下一步概率的散度，以及一次分歧能影响哪些更早的动作。这三件事在公式中出现在不同位置。

[On-Policy Distillation of Language Models](https://arxiv.org/html/2306.13649) · [算法索引](../../../ALGORITHMS.md)

---

[上一章: 12](ch12_cispo.md) · [教程目录](../README.md) · [下一章: 14](ch14_mopd.md)
