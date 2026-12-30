**简体中文** · [English](../../en/part3-agentic-rl/ch18_agentic_pomdp.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 18 章 · 智能体 POMDP 与观测掩码

> [!NOTE]
> **核心问题**：诊断信息为什么应当保留在上下文中，却不作为策略预测的目标？
>
> **学习目标**：用贝叶斯更新解释查询价值，从轨迹概率推出动作掩码。
>
> **先修与练习**：第 2、3、17.1 至 17.3 章；练习 31a、31b。
>
> **预计用时**：35 分钟。

## 1. 问题背景与核心直觉

测试返回 `expected 4, got 3`。智能体修正了边界条件，测试随即通过。修复过程中有两个决策：运行哪项测试，以及如何修改代码。连接这两个决策的证据由测试程序提供。

语言模型读入的是整段交互记录。若用成功回报提高每个 token 的预测概率，模型连测试程序的输出也要学着生成。策略梯度所衡量的则是：改变智能体自身的决策概率，期望回报会怎样变化。

单轮 RLVR 把整段回答当成一个动作，就得到 contextual bandit。即使写了 32K 个 token，中途也没有新证据。Agentic RL 中，一条很短的查询就能改变下一步决策。此时一道训练题除了指令，还要配初始状态、工具和验证器。

## 2. 图解与数值示例

![图 11：提示、工具输出与策略动作交替出现；动作和采样 EOS 参与损失](../../../assets/figures/fig11_agentic_pomdp_mask.svg)

图 11 中，上下文与决策交替出现。图下方的 `0, 1, 0, 1, 0, 1` 标记各段的来源，每个 token 继承所在片段的标记。策略采样的 EOS 属于动作；框架插入的分隔符即使与 EOS 共用一个 ID，标记仍为零。

假设解析器和计数器出错的先验概率各半。计数器有错时，测试有九成概率指向计数器；解析器有错时，测试有一成概率误指计数器。按先验比例取 100 个案例，预计会有 45 次正确指认和 5 次误报。因此，收到指向计数器的报告后，计数器出错的后验概率是 $0.9/(0.9+0.1)=0.9$。

另一种报告同样以九成的把握指向解析器。若且仅若选对模块才能修复，那么在**尚未看到报告**时，就能算出按报告选择模块的期望成功率为 0.9，直接修复则为 0.5。两者相差 0.4，这就是以成功概率衡量、尚未扣除测试成本的观测价值。

## 3. 数学推导与算法原理

### 历史与 Belief State

记第 $k$ 轮前的环境隐状态为 $s_k$。仓库里还有智能体没读过的文件，可见历史不足以还原状态，这就是部分可观测马尔可夫决策过程（POMDP）。

```math
\tau=(x,a_1,o_1,\ldots,a_T,o_T),\quad
h_1=(x),\quad h_{k+1}=(h_k,a_k,o_k).
```

用 $K(o,s'\mid s,a)$ 表示回复与下一状态的联合分布。初始信念为 $b_1(s)=P_{\mathcal{E}}(s\mid x)$。一般地，信念是给定历史 $h_k$ 时当前状态 $s_k$ 的条件分布。策略只根据这段历史采样动作，由贝叶斯公式可得

```math
\begin{aligned}
b_k(s)&=P(s_k=s\mid h_k),\\
P(s_k=s\mid h_k,a_k)
&=\frac{b_k(s)\,\pi_\theta(a_k\mid h_k)}
{\sum_u b_k(u)\,\pi_\theta(a_k\mid h_k)}=b_k(s).
\end{aligned}
```

对任一已经采到的动作，各候选状态对应的动作概率相同，因而可以约去。先对**当前状态**按信念加权，得到回复与下一状态的联合预测；再对**下一状态**求和，就得到单独观察到这条回复的概率：

```math
F_k(o,s')=\sum_s b_k(s)K(o,s'\mid s,a_k),\qquad
P_{\mathcal{E}}(o\mid h_k,a_k)=\sum_{s'}F_k(o,s').
```

收到回复后，将每个候选下一状态与该回复的联合概率除以回复本身的概率，即得后验：

```math
b_{k+1}(s')=\frac{F_k(o_k,s')}{\sum_u F_k(o_k,u)}.
```

这就是贝叶斯更新：只保留与实际回复相符的切片，再归一化。它描述可利用的信息，不要求程序真的枚举所有仓库。

### 把策略与环境分开

假设初始分布、环境的转移与观测机制以及停止规则都不含策略参数。给定一条隐状态路径，按时间顺序应用概率链式法则，策略决策与环境响应交替出现：

```math
P_\theta(\tau,s_{1:T+1}\mid x)=b_1(s_1)
\prod_{k=1}^T\pi_\theta(a_k\mid h_k)K(o_k,s_{k+1}\mid s_k,a_k).
```

对同一份交互记录，所有相容的隐状态路径都给出相同的历史，因而策略因子可以提到路径求和号外。为计算余下的和，把记录中的动作依次作为环境输入，记前 $k$ 轮都产生记录中回复的概率为 $q_k$，初值为 $q_0=1$。第 $k$ 轮开始时，状态 $s$ 上的概率质量为 $q_{k-1}b_k(s)$。应用环境核并保留实际收到的回复后，下一状态 $s'$ 上的质量为 $q_{k-1}F_k(o_k,s')$。对下一状态求和可得

```math
q_k=q_{k-1}\sum_{s'}F_k(o_k,s')
=q_{k-1}P_{\mathcal E}(o_k\mid h_k,a_k).
```

逐轮展开，再乘回策略因子，得到

```math
P_\theta(\tau\mid x)=\prod_{k=1}^T
\pi_\theta(a_k\mid h_k)P_{\mathcal{E}}(o_k\mid h_k,a_k).
```

### 为什么梯度只在动作上求和

先固定**一份具体的交互记录**，对其对数似然求导。初始信念 $b_1$ 不含策略参数。若本轮信念不含策略参数，那么在动作和回复取值固定时，联合预测及其归一化也不会引入策略参数。由归纳法，下面第二个和式对策略参数的导数为零：

```math
\log P_\theta(\tau\mid x)
=\sum_k\log\pi_\theta(a_k\mid h_k)
+\sum_k\log P_{\mathcal E}(o_k\mid h_k,a_k).
```

策略仍然决定每份记录出现的频率。对固定奖励函数和 $J=\mathbb{E}[R(\tau)]$，用 $\nabla P=P\nabla\log P$ 对期望中的概率权重求导。每个动作的概率又是各 token 条件概率的乘积，取对数后便得到两层求和：

```math
\begin{aligned}
&\nabla_\theta J=\mathbb{E}[R(\tau)\nabla_\theta\log P_\theta(\tau\mid x)], \\
&\nabla_\theta\log P_\theta(\tau\mid x)=
\sum_{k=1}^T\sum_{j=1}^{|a_k|}\nabla_\theta\log\pi_\theta(a_{k,j}\mid h_k,a_{k,\lt j}).
\end{aligned}
```

展平为 $z_{1:L}$。动作位置的条件平均得分为 $\sum_v\nabla_\theta\pi_\theta(v\mid z_{\lt t})=\nabla_\theta 1=0$。乘上只依赖前缀的基线 $c$ 仍为零，故有精确等式

```math
\nabla_\theta J=\mathbb{E}\left[\sum_{t=1}^L m_t
(R(\tau)-c(z_{\lt t}))\nabla_\theta\log\pi_\theta(z_t\mid z_{\lt t})\right].
```

实践中常用组内或轮级优势估计替换括号里的差值。若基线含当前动作自己的回报，就不能直接套用上面的零均值证明。

式中的 $m_t$ 回答“这是谁写的”， $R-c$ 回答“比预期好多少”。把二者分开，就不会因为一段日志格外有用而把它标成动作。

| 来源 | 角色 | 可作后续上下文 | 作为预测目标 |
| --- | --- | --- | --- |
| 提示或控制符 | 0 | 是 | 否 |
| 策略动作（含采样 EOS） | 1 | 是 | 是 |
| 工具观测 | 2 | 是 | 否 |
| 右填充 | 3 | 否 | 否 |

## 4. 从公式到代码与工程细节

设因果模型按记录中的注意力掩码完成前向计算，得到形状为 `[B,L,V]` 的 `logits`。第 `i` 列预测第 `i+1` 个 token。下例的动作掩码与前缀基线均按原记录中的**目标列**存放。

```python
# ids、action_mask、baseline: [B, L]；returns: [B]
target = ids[:, 1:]
keep = action_mask[:, 1:]
logp = logits[:, :-1].log_softmax(-1)
chosen = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
# 固定得分函数的乘数，保留模型隐状态的梯度。
adv = (returns[:, None] - baseline[:, 1:]).detach()
terms = (chosen * adv).masked_fill(~keep, 0.0)
per_path = terms.sum(dim=1)          # 轨迹内对 token 求和
loss = -per_path.mean()              # 轨迹间取平均
```

在回复与动作的交界处，**回复末尾**的 logits 预测**动作开头**的 token。若按 logits 所在列的角色做掩码，这一项就会丢失。回复仍参与注意力计算，动作损失也就能沿着回复的表示反向传播。回放时应保留原始回复；重新调用已更新的工具，会改变该动作所依据的证据。

这里的归约顺序来自轨迹梯度公式。若每行再除以动作长度，长短轨迹的相对权重就会改变。检查对齐时，可在同一行放入 ID 相同的采样 EOS 和右侧填充，确认只有前者贡献损失。

## 5. 配套练习与思考题

### 练习 31：把交互装进一个批次

[31_agentic_rollout.py](../../../exercises/31_agentic_rollout.py) · [测试](../../../tests/test_31_agentic_rollout.py) · [参考实现](../../../reference/31_agentic_rollout.py)

**31a `action_mask(roles)`。** 整数角色张量 `[B,T]` 只选角色 1，返回同形布尔掩码。`[0,1,2,1,3]` 对应 `[False,True,False,True,False]`。

**31b `collect_span_batch(envs, policy, max_turns)`。** 只用传入的内存对象。

1. 空批次或 `max_turns < 1` 在重置前就抛出 `ValueError`。每个环境只 `reset()` 一次。初始提示、动作、观测都是非空的变长 token ID 元组，遇到空片段也报错。
2. 策略收到完整、扁平、不可变的历史元组。把它返回的整个动作元组交给 `env.step(action)`，追加动作和观测，记录奖励与两个结束标志。最后一次观测也要留。
3. 任一标志为真或轮数耗尽就停。真实终止优先，即使两个标志同时为真；否则环境截断或用尽轮数都算截断。按批内最长历史 `L` 和最多实际轮数 `K` 右填充，返回字典：

| 键 | 形状 | 内容 |
| --- | --- | --- |
| `input_ids`、`roles` | `[B,L]` | ID 补 0；角色为提示或控制符 0、动作 1、观测 2、填充 3 |
| `attention_mask`、`action_mask` | `[B,L]` | 布尔，分别为 `roles != 3` 和 `roles == 1` |
| `turn_ids` | `[B,L]` | 动作轮从 0 起，其余为 -1 |
| `rewards`、`turn_mask` | `[B,K]` | 浮点奖励补 0，布尔掩码仅标实际轮 |
| `terminated`、`truncated` | `[B]` | 两个互斥的布尔标志 |

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 31
```

### 互动自测

**自测 1。** 为什么即时奖励为零的读取操作能改变下一步最优动作？

<details>
<summary>查看解答</summary>

读取改变了对隐状态的信念。报告把计数器出错的概率从 0.5 推到 0.9；即使读取本身不给分，下一次修复也更可能选对模块。

</details>

**自测 2。** 若策略能额外看到历史中没有记录的隐藏文件，推导中哪一步不再成立？

<details>
<summary>查看解答</summary>

给定历史后，动作与隐状态不再条件独立。不同隐状态路径未必共享同一个策略因子，不能直接提出求和号；要把额外输入也纳入决策历史。

</details>

**自测 3。** 提示 `(8,9)`，第一次动作 `(1,0)`，回复 `(4,)`。第二次调用策略时，它会看到什么？

<details>
<summary>查看解答</summary>

`(8,9,1,0,4)`。环境一次收到整个 `(1,0)`。两个动作 token 的轮号都是 0，动作掩码都为真。末尾的 4 是观测，轮号为 -1，仍然参与注意力计算。

</details>

## 6. 本章小结与延伸阅读

- 历史记录看到的证据，信念描述哪些隐状态仍有可能。
- 固定历史后，环境回复不贡献策略的对数梯度项。
- 按来源标注目标，保留后续动作需要的上下文。

第 19 章讨论信用分配的另一项前提：验证器评估的工作区必须确实由记录中的动作产生。

[ReAct](https://arxiv.org/abs/2210.03629) · [REINFORCE](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf) · [ALGORITHMS.md](../../../ALGORITHMS.md)

---

[上一章 · 17.3](../part2-post-training/ch17c_rl_mismatch_sandboxes.md) · [教程目录](../README.md) · [下一章 · 19](ch19_agentic_environments.md)
