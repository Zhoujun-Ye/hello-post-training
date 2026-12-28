**简体中文** · [English](../../en/part3-agentic-rl/ch22_agentic_mt_grpo.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 22 章 · 多轮策略优化：Multi-Turn GRPO、DAPO 与 GSPO

> [!NOTE]
> **核心问题**：同一组轨迹，为什么换个分母就改变了哪一轮最受重视？
>
> **学习目标**：手算轮级权重，比较两种裁剪，追踪故障过滤后的任务份额。
>
> **先修与练习**：第 9 至 11、18、19 章；练习 34、35。
>
> **预计用时**：45 分钟。

## 1. 为什么需要它？一个真实场景

一条两个 token 的查询找到了关键线索，随后模型又推理了八个 token，最后答对了。**哪一步立了功，哪一步拿到的更新权重更大？** 这不是同一个问题。Observation Masking 决定哪些位置参与训练，优势分配决定奖惩方向与大小，求平均的方式则决定这些奖惩的相对权重。

给同一工单再开一个干净沙箱。第二次，智能体跳过查询，直接猜，两个 token 就交了错答案。把两份记录放在一起，先别看输出写得多漂亮，拿笔圈出**真正由策略写出的 12 个 token**。

## 2. 一图看懂与直觉推导

```mermaid
flowchart TD
    X["同题同快照"] --> A["查询 2 → 日志 100 → 推理 8"]
    X --> B["猜测 2"]
    A -->|"通过 1"| C["MT-GRPO：组内中心化"]
    B -->|"失败 0"| C
    C --> D["DAPO：12 个动作 token"] --> F["查询与推理权重比 1 : 4"]
    C --> E["轮级 GSPO：3 个非空轮"] --> G["查询与推理权重比 1 : 1"]
```

中心化优势为 $+1/2$ 和 $-1/2$。在旧策略处，先不折扣，把每轮动作对数概率前的系数加起来。100 个日志 token 不进入任何一个分母。

以查询为例，按 token 分是 $2\cdot(1/2)/12=1/12$；按轮分是 $(1/2)/3=1/6$，再由两个 token 均分。

| 轮次 | token 平均 | 各轮等权 |
| --- | ---: | ---: |
| 查询 | $2/24$ | $1/6$ |
| 推理 | $8/24$ | $1/6$ |
| 猜测 | $-2/24$ | $-1/6$ |

按 token 平均，推理轮的系数总量是查询轮的四倍。轮间等权消除了这种轮内长度偏差（Length Bias），却仍不知道查询才是关键。成功轨迹依然占了三个轮次中的两个。

## 3. 核心数学与算法拆解

多轮 GRPO（MT-GRPO）先在同一任务的多次尝试间比较终奖。本章用只减均值的版本，把同一份整局信用送到两个不同的更新目标。先固定信用，才能单独看清归约的作用。

| 选择 | 掩码 DAPO | 轮级 GSPO 变体 |
| --- | --- | --- |
| 概率比 | 单个动作 token | 轮内比率的几何平均 |
| 裁剪决策 | 每个动作 token 一次 | 每个非空轮一次 |
| 全批分母 | 有效动作 token 总数 | 非空轮总数 |

### 从采样到掩码 DAPO

1. 冻结 $\pi_{\theta_{\mathrm{old}}}$。每次尝试都重置沙箱，每题采样 $G$ 条。采样 token 标 1，外部注入标 0。提交、轮次用完或上下文耗尽时停止，再核验终态。
2. 统计前剔除基础设施故障。Dynamic Sampling 跳过结果无差异的组。对保留组取 $\hat{A}_ i=R_i-\bar{R}$，其中 $\bar{R}$ 为有效组均值。有些 GRPO 变体还会除以组内标准差。
3. 多个更新 epoch 内固定旧得分和优势。用含工具输出的完整前缀重算新得分。对保留的轨迹定义

```math
N_i=\sum_t m_{i,t},\qquad
r_{i,t}=\frac{\pi_\theta(z_{i,t}\mid z_{i,\lt t})}
{\pi_{\theta_{\mathrm{old}}}(z_{i,t}\mid z_{i,\lt t})}.
```

```math
f(r,A)=\min\left(rA,\mathrm{clip}(r,1-\epsilon_{\mathrm{low}},1+\epsilon_{\mathrm{high}})A\right).
```

```math
\hat{J}_{\mathrm{DAPO}}=\frac{\sum_{i,t}m_{i,t}f(r_{i,t},\hat{A}_i)}{\sum_i N_i}.
```

按顺序读： $N_i$ 数动作， $r_{i,t}$ 比较同一前缀下新旧概率， $f$ 在原收益和裁剪收益中取较小值。比如 $r=1.4$，上限为 1.2，优势为 0.5，就取 0.6 而非 0.7。

最大化这个批次代理目标，或最小化它的负值。正优势时，上界限制继续增大概率带来的收益；负优势时，下界限制继续压低概率带来的收益。Clip-Higher 取 $\epsilon_{\mathrm{high}}\gt \epsilon_{\mathrm{low}}$，给有潜力的低概率动作更多上升空间。

### 长度与信用稀释

在 $\theta=\theta_{\mathrm{old}}$ 处， $r=1$ 位于裁剪区间内部，且 $\nabla_\theta r=r\nabla_\theta\log\pi_\theta$。记第 $k$ 轮动作位置集合为 $a_{i,k}$，数量为 $n_{i,k}$，此处的得分向量之和为 $g_{i,k}$：

```math
g_{i,k}=\sum_{t\in a_{i,k}}\nabla_\theta\log\pi_\theta(z_{i,t}\mid z_{i,\lt t}),
\qquad
\nabla_\theta\hat{J}_{\mathrm{DAPO}}\big|_{\theta_{\mathrm{old}}}
=\frac{\sum_i\hat{A}_{i}\sum_k g_{i,k}}{\sum_j N_j}.
```

标量系数总量随长度增长，但向量可能相互抵消。即使每轮一样长，还有另一重困难。假设只有第 $k^{\star}$ 轮有信息，省略轨迹下标，把未归一化的贡献拆开：

```math
\hat{g}=\hat{A} g_{k^{\star}}+\sum_{k\ne k^{\star}}\hat{A} g_k.
```

假设非关键项均值为零，中心化后的各项互不相关，每个无关轮次的方差为 $\sigma_{\mathrm{noise}}^2$。只有关键项贡献给 $\mu=\mathbb{E}[\hat{g}]$，可展开平方范数时，每一项自己的方差都留了下来：

```math
\mathbb{E}[\Vert\hat{g}-\mu\Vert_2^2]=\sigma_{\mathrm{sig}}^2+(T-1)\sigma_{\mathrm{noise}}^2,
\quad
\mathrm{SNR}=\frac{\Vert\mu\Vert_2}{\sqrt{\sigma_{\mathrm{sig}}^2+(T-1)\sigma_{\mathrm{noise}}^2}}.
```

若信号固定且噪声为正常数，信噪比按 $1/\sqrt{T}$ 下降。轮次相关时还要计入协方差。具体到一次失败，即便第一轮查得极好，也要承受负优势。

### 每轮只裁剪一次

GSPO 可以汇总整条序列的所有动作 token。轮级变体则在每个非空轮内先平均对数比率，再取指数：

```math
s_{i,k}=\exp\left(\frac{1}{n_{i,k}}\sum_{t\in a_{i,k}}\log r_{i,t}\right)
=\left(\prod_{t\in a_{i,k}}r_{i,t}\right)^{1/n_{i,k}}.
```

指数求导带出 $s_{i,k}$，旧对数概率的导数为零。轨迹有 $T_i$ 个非空轮时得到

```math
\nabla_\theta s_{i,k}=\frac{s_{i,k}}{n_{i,k}}\sum_{t\in a_{i,k}}\nabla_\theta\log\pi_\theta(z_{i,t}\mid z_{i,\lt t}),
\qquad
\hat{J}_{\mathrm{GSPO}}=\frac{\sum_{i,k} f(s_{i,k},\hat{A}_i)}{\sum_i T_i}.
```

比率 2 和 0.5 得到 $s=1$：两个 token 都越界，整轮却可以不触发裁剪。几何平均做了长度归一化，并非联合似然比。因子 $1/n_{i,k}$ 正好解释了表中的轮间等权。

### 查询的价值

只有不折扣的终奖时，按下一次回复做条件分解：

```math
Q^\pi(h,a)=\sum_o P_{\mathcal{E}}(o\mid h,a)V^\pi(h,a,o).
```

策略若读不懂诊断，就无法从查询中获益。后续策略变强后，同一查询可能反超直接猜测。若分支改由更强的教师续写，估计的就是另一种续接价值。换裁剪单位或加长日志都不能消除这个区别。

## 4. 工程实战与常见踩坑

- [ ] 把工具日志长度翻倍，固定动作得分，复算两个分母。
- [ ] 逐题打印剔除故障后的组均值，检查常数组是否被跳过。
- [ ] 在新旧策略相同时，把 35a 的上升系数和损失梯度反号后对照。

> [!WARNING]
> **Turn-Level Discounting** 在从 1 编号时把终局信用乘以 $\gamma_{\mathrm{turn}}^{T_i-k}$。折扣为 0.8 时，六轮中的首轮只剩 $0.8^5\approx0.328$。它偏爱距离近的动作，不保证偏爱因果上重要的动作。中心化后全零的组也不能靠折扣救活。

> [!NOTE]
> 工作进程崩溃和智能体反复重试耗尽预算，都会让日志中断。只有前者属于基础设施故障。丢掉后者既掩盖拖延代价，也改变组基线。

> [!TIP]
> **Task Weighting** 取决于归约方式。若优势绝对值相同、题量相同，两个领域分别生成 900 和 100 个动作 token，就分到 90% 和 10% 的 token 系数总量。应记录过滤后的绝对权重，不能只数题目。

## 5. 动手实现与互动自测

### 练习 34、35：沿数据流查权重

[34_agentic_objectives.py](../../../exercises/34_agentic_objectives.py) · [测试](../../../tests/test_34_agentic_objectives.py) · [参考实现](../../../reference/34_agentic_objectives.py)

[35_agentic_diagnostics.py](../../../exercises/35_agentic_diagnostics.py) · [测试](../../../tests/test_35_agentic_diagnostics.py) · [参考实现](../../../reference/35_agentic_diagnostics.py)

**34c `group_trajectories(batch, group_size, faults)`。** 先把 31b 的 `B*G` 行按同题连续分组，要求 `G >= 2` 且各组完整。返回字典：`input_ids`、`attention_mask`、`action_mask`、`turn_ids` 为 `[B,G,L]`；`outcomes` 仅累加 `turn_mask` 标记的有效轮奖励，和布尔 `faults` 均为 `[B,G]`。保留故障行供审计，标志来自环境的 `[B*G]` 输入。**截断不是故障判据，32 的续值也不加进这里的总分。**

**34a `turn_gspo_loss`。** 新旧对数概率、布尔动作掩码和轮号均为 `[B,T]`。先掩码，再用轮号索引同行给定的 `[B,K]` 优势，不能假设各轮优势相同。跳过空轮；每轮先求 `exp(mean(new - old))`，用 `clip_eps` 对称裁剪一次，返回非空轮平均收益的负值。

**34b `mt_dapo_loss`。** 使用 `[B,G,T]` 输入和 `[B,G]` 结果与故障标志。每题先排除故障（可能含 NaN），保留普通预算失败，再中心化并跳过常数组。忽略观测（轮号 -1），按每条正常轨迹自己的末轮，用 `gamma ** (last_turn - turn)` 折扣中心化信用。逐 token 计算 `exp(new - old)`，用 `eps_low`、`eps_high` 非对称裁剪，返回活跃动作 token 的平均负收益。两种损失全空时都返回可导零，只有 `new` 接收梯度。

**35a `token_coefficients`。** 输入 `[B,T]` 掩码和轮号、`[B]` 整局信用。在比率为 1 时，依次返回脱离计算图的 DAPO、GSPO **上升**系数 `[B,T]`，不是损失导数。动作位比较 $\hat{A}_ {i}/\sum_j N_j$ 和 $\hat{A}_ {i}/(n_{i,k}\sum_j T_j)$。逐行数非空轮，允许跳号，跨行同号不合并；观测和全空批次置零。

**35b `task_shares`。** 对 `[B,T]` 系数先取绝对值，再按 `task_ids [B]` 累加并归一化为 `[num_tasks]`。缺席任务和零总量置零。这是乘网络雅可比矩阵前的标量份额，不是参数梯度范数。

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 34
POSTTRAINLAB_TARGET=exercises bash run-test 35
```

### 互动自测

**自测 1。** 开篇例子中，若工具日志翻倍而动作得分和奖励不变，哪些权重会变化？

<details>
<summary>查看解答</summary>

没有变化。动作总数仍是 12，非空轮仍是 3；变化的是上下文开销。真实重算时，更长的日志也可能改变动作概率。

</details>

**自测 2。** 为什么轮间等权仍可能惩罚失败轨迹中的正确查询？

<details>
<summary>查看解答</summary>

等权改变的是每轮的系数总量，不改变整局优势的符号。若后续编辑导致失败，广播负优势仍会压低正确查询的概率。

</details>

**自测 3。** 34c 输出同题结果 `[1,0,NaN]`。第二行是轮预算耗尽，只有第三行标记了环境故障。34b 用什么均值？

<details>
<summary>查看解答</summary>

先排除第三行，保留预算失败，均值为 0.5。若错把第二行也删掉，剩下的单例组就没有任何对照，整题都被跳过。

</details>

## 6. 本章小结与延伸阅读

- 先固定分组和信用，再比较裁剪与归约。
- 等轮权消除轮内长度偏差，但不能定位关键动作。
- 任务份额要看过滤后的绝对系数，不能只数题量。

下一章回到查询刚结束的工作区。保持这段历史不动，只换下一步，看看哪些修改值得鼓励。

[DAPO](https://arxiv.org/abs/2503.14476) · [GSPO](https://arxiv.org/abs/2507.18071) · [GiGPO](https://arxiv.org/abs/2505.10978) · [ALGORITHMS.md](../../../ALGORITHMS.md)

---

[上一章 · 21](ch21_agentic_coldstart.md) · [教程目录](../README.md) · [下一章 · 23](ch23_agentic_tree_gigpo.md)
