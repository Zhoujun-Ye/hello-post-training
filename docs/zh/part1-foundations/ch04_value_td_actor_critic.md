**简体中文** · [English](../../en/part1-foundations/ch04_value_td_actor_critic.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 04 章 · 价值模型、TD 学习与 Actor-Critic

> [!NOTE]
> **核心问题**：最后测试全过，为什么中间某个 token 的更新权重却是负的？<br>
> **学习目标**：算出 TD 目标和误差，解释半梯度，并追踪同一误差怎样更新两个模型。<br>
> **先修与练习**：第 02–03 章；回看练习 05 的一步特例。<br>
> **预计用时**：45 分钟

## 1. 为什么需要它？一个真实场景

把第 01 章的生成日志慢放。二分查找的框架刚写完，程序看上去很有希望。多写了一个等号，你开始担心重复元素。几行之后，模型补上回溯，测试通过。现在把最后的结果遮住：你的判断在哪一步发生了变化？

全局基线在刚读完题和已经算出关键一步时，给出的预测完全一样。我们能不能换个问法：**写下这个 token 后，答案的前景改善了多少？** 在 Actor-Critic 中，Actor $\pi_\theta$ 负责选 token，Critic $V_\phi$ 预测按这个 Actor 继续写能拿多少分，而非理想解题者能拿多少分。

价值模型常从 SFT 或奖励模型检查点初始化，用线性标量头替代词表投影。第 $t$ 步的输入必须对应动作 $A_t=y_t$ **之前**的 $S_t=(x,y_{\lt t})$。与给最终答案打分的奖励模型不同，它得从没写完的文本预测未来。

## 2. 一图看懂与直觉推导

<img src="../../../assets/figures/fig03_td_gae_spectrum.svg" width="100%" alt="左侧 TD(0) 只观察一步奖励并借用后继价值，右侧蒙特卡洛一直采样到终止。">

先看图的两端。左边的方块表示「到这里就停，用预测补上后面」，右边的实心圆表示「已经看到了结局」。先别急着看中间的 GAE。对同一段回答，试着用左右两种办法各打一次分。

看一份最终通过的三 token 回答，取 $\gamma=1$。每列对应一次转移，第 05 章还会用到这组数。

| 读数 | token 1 | token 2 | token 3 |
| --- | ---: | ---: | ---: |
| 即时奖励 | 0 | 0 | 1 |
| 动作前价值 | 0.4 | 0.7 | 0.6 |
| 动作后价值 | 0.7 | 0.6 | 0 |
| TD target（目标） | 0.7 | 0.6 | 1 |
| TD error（误差） | +0.3 | −0.1 | +0.4 |
| MC 回报 | 1 | 1 | 1 |

1. 第一步没得分，但新前缀更有希望： $0+0.7-0.4=0.3$。
2. 第二步也没得分，预期却降低了： $0+0.6-0.7=-0.1$。
3. 第三步兑现奖励，终点之后不再有收益： $1+0-0.6=0.4$。

蒙特卡洛（MC）在每个位置都看到成功。一步时序差分（TD）却在第 2 个 token 处看到了一次退步。第 3 步结束后价值归零，目标却是 1，因为**结算奖励要保留**。三个误差相加得到 $0.6=1-0.4$，正好是最终结果超出起初预期的部分。

### 一份误差，两条更新路径

```mermaid
flowchart TD
    A["Actor: 采样一个 token"] --> E["环境：奖励与新前缀"]
    E --> C["Critic: V(s), V(s')"]
    E --> D["TD 误差：固定更新权重"]
    C --> D
    D --> P["更新策略"]
    D --> V["拟合当前价值"]
    P --> A
    V --> C
    class A,P action
    class E,C,V state
    class D signal
    classDef state fill:#e5f6f3,stroke:#14675e,color:#102e31,stroke-width:2px
    classDef action fill:#e8f1ff,stroke:#28568b,color:#142f50,stroke-width:2px
    classDef signal fill:#fff2da,stroke:#94520e,color:#532d09,stroke-width:2px
```

从图中间的 TD 误差往下看。对第二个 token，Critic 要把旧预测 0.7 往目标 0.6 拉；Actor 则把 −0.1 乘到这次选择的对数概率梯度上。两条回路表示下一轮会用到更新后的模型，**不是让梯度绕图走一圈**。

## 3. 核心数学与算法拆解

### 预测：等到结局，还是先借用预测

对完整的 on-policy 轨迹， $G_t$ 的条件均值是 $V^\pi(S_t)$。用平方误差就能学这个均值，因为 $\mathbb{E}[(v-G_t)^2/2\mid S_t]$ 对 $v$ 的导数是 $v-\mathbb{E}[G_t\mid S_t]$。对所有前缀拟合，得到

```math
\mathcal{L}_{\mathrm{MC}}(\phi)=\frac{1}{2}\mathbb{E}_{\tau\sim\pi}
\left[\sum_{t=1}^T(V_\phi(S_t)-G_t)^2\right].
```

TD(0) 只采样 Bellman 方程的第一步，把余下回报换成预测值。用当前估计构造学习目标，称为自举（Bootstrapping）。简记 $V_t=V_\phi(S_t)$，真正终止时令 $V_{T+1}=0$。

```math
Y_t=r_t+\gamma V_{t+1},\qquad \delta_t^V=Y_t-V_t.
```

表中第二列就是一个小型 Bellman 回推。用 0.6 代替尚未观察到的回报，就能立刻得到训练目标。为什么不直接用最终的 1？需要先看目标在很多次续写中会怎样变化。

比较两种目标时，固定 $S_t=s$，记 $\mu=\mathbb{E}[Y\mid s]$。把 $Y-V^\pi(s)$ 拆作 $Y-\mu$ 和 $\mu-V^\pi(s)$，平方展开后交叉项均值为零，得到

```math
\mathbb{E}[(Y-V^\pi(s))^2\mid s]
=\mathrm{Var}(Y\mid s)+(\mu-V^\pi(s))^2.
```

MC 没有偏差，却要承受后面所有随机决策的波动。TD 只用这一步采到的奖励和后继状态，通常能降低噪声。代价是什么？令 $e=V_\phi-V^\pi$，代入后精确的 Bellman 项抵消：

```math
\mathbb{E}[Y_t\mid s]-V^\pi(s)
=\mathbb{E}[r_t+\gamma V^\pi(S_{t+1})\mid s]-V^\pi(s)
+\gamma\mathbb{E}[e(S_{t+1})\mid s]
=\gamma\mathbb{E}[e(S_{t+1})\mid s].
```

偏差平方要先对误差**求均值再平方**，而非先平方再平均。后继状态的误差可能正负抵消，让当前状态的平均预测很准，却仍会误导动作选择。

例如两个等概率 token 的后继价值误差恰好是 $+0.2$ 与 $-0.2$。它们对状态目标的平均偏差为零；若两个动作的真实价值本来相同，估计值却会把它们拉开 $0.4\gamma$。

### 到底对哪一边求导

半梯度 TD 在本次更新中冻结目标。由于 $\nabla_\phi\mathrm{sg}[Y_t]=0$，链式法则给出

```math
L_{\mathrm{TD}}=\frac{1}{2}(\mathrm{sg}[Y_t]-V_t)^2,\quad
\nabla_\phi L_{\mathrm{TD}}=-\delta_t^V\nabla_\phi V_t,\quad
\phi\gets\phi+\alpha_v\delta_t^V\nabla_\phi V_t.
```

正的 TD Error 会拉高当前预测，不会沿着目标分支反向压低下一步预测。半梯度法在可表示的函数范围内追求 Bellman 回推的一致性（投影不动点）。另一个目标是最小化 Bellman 残差均方，它要求**先平均再平方**：

```math
L_{\mathrm{BR}}=\frac{1}{2}\mathbb{E}[(\mathbb{E}[\delta_t^V\mid S_t])^2].
```

把同一个前缀续写两次，假设残差分别为 1 和 −1。先求平均再平方得到 0，先平方再平均却得到 1。求导时，这个顺序差异也不会自动消失。

固定采样策略，记 $D_t=\nabla_\phi V_t$， $\delta=\delta_t^V$。对条件均值求导，会出现两个条件均值的乘积：

```math
\nabla_\phi L_{\mathrm{BR}}=\mathbb{E}\left[
\mathbb{E}[\delta\mid S_t]\cdot(\gamma\mathbb{E}[D_{t+1}\mid S_t]-D_t)\right].
```

若直接去掉停止梯度，单样本导数为 $\delta(\gamma D_{t+1}-D_t)$。把乘积的条件期望拆成均值乘积与协方差之和：

```math
\mathbb{E}[\nabla_\phi(\delta^2/2)]-\nabla_\phi L_{\mathrm{BR}}
=\gamma\mathbb{E}[\mathrm{Cov}(\delta,D_{t+1}\mid S_t)].
```

这就是双重采样（double sampling）问题。若从同一前缀独立采两次下一步，分别估计两个因子，就能消掉这项协方差。拼接是确定的还不够，因为抽到的 token 仍然是随机的。

### 控制：到底在学习谁的后续行为

精确策略迭代先求 $Q^\pi$，再令 $\pi'$ 贪心选动作。因为 $(\mathcal{T}^{\pi'}V^\pi)(s)=\max_a Q^\pi(s,a)\ge V^\pi(s)$，算子的单调性让反复回推保持这个不等式。在有限折扣 MDP 中取极限，得到 $V^{\pi'}\ge V^\pi$。价值迭代则每做一次最优回推就重新贪心选择。

用样本更新时，统一写成 $Q(s,a)\gets Q(s,a)+\alpha[Y-Q(s,a)]$。若后继 $s'$ 未终止，目标决定了我们在评估哪种策略：

```math
Y_{\mathrm{SARSA}}=r+\gamma Q(s',a'),\qquad a'\sim\pi(\cdot\mid s').
```

```math
Y_{\mathrm{Expected\ SARSA}}=r+\gamma\sum_b\pi(b\mid s')Q(s',b).
```

```math
Y_{\mathrm{Q\text{-}learning}}=r+\gamma\max_b Q(s',b).
```

终止时三者都只用 $r$。固定转移和价值表后，Expected SARSA 消除了抽取下一动作的噪声，均值不变。Q-learning 则把后续策略换成了贪心策略；只要相关动作有足够覆盖，就可以从探索性行为中学习。

**同一张表，三种读法。** 设 $r=0$、 $\gamma=1$，后继动作价值为 2 和 6，策略分别以 0.75、0.25 的概率选择它们。

| 方法 | 如何处理下一动作 | 这次的目标 |
| --- | --- | --- |
| SARSA | 用实际抽到的动作 | 2 或 6 |
| Expected SARSA | 按策略概率取平均 | $0.75\cdot2+0.25\cdot6=3$ |
| Q-learning | 取最大的估计 | 6 |

回到代码助手，我们关心的是「它按现在的习惯写下去会怎样」。能否用一个标量预测回答这个问题，又不用为整个词表预测动作价值？

### Actor-Critic：为什么能用 TD 误差更新策略

**优势估计定理。** 若 Critic 精确，固定状态和动作，TD 误差前两项的条件均值就是 $Q^\pi$ 的一步展开：

```math
\mathbb{E}[\delta_t^V\mid s,a]
=r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')-V^\pi(s)
=Q^\pi(s,a)-V^\pi(s)=A^\pi(s,a).
```

条件期望内 $g_t=\nabla_\theta\log\pi_\theta(A_t\mid S_t)$ 已经确定，所以 $\mathbb{E}[g_t\delta_t^V]=\mathbb{E}[g_t A^\pi(S_t,A_t)]$。这样，同一个残差可以用两次，配上不同的导数：

```text
repeat:
    x = sample(prompt_distribution)
    y, r = rollout_and_score(actor, x)
    actor_grad = critic_grad = 0
    for t = 1 ... T:
        next_v = 0 if terminal[t] else critic(S[t+1])
        delta = stop_gradient(r[t] + gamma * next_v - critic(S[t]))
        critic_grad += delta * grad_phi(critic(S[t]))
        actor_grad += gamma**(t-1) * delta * grad_theta(log_prob(y[t], S[t]))
    phi += critic_lr * critic_grad
    theta += actor_lr * actor_grad
```

## 4. 工程实战与常见踩坑

> [!WARNING]
> **Critic 不准会让 Actor 更新有偏。** 条件优势偏差是 $\gamma\mathbb{E}[e(S_{t+1})\mid s,a]-e(s)$。当前误差相当于与动作无关的基线，乘 score 后取期望会消失。后继误差却可能随 token 而变，因而保留下来。第 05 章将把自举点往后移。

> [!TIP]
> **核对列下标。** 稀疏奖励且 $\gamma=1$ 时，非终止步的误差就是 $V_{t+1}-V_t$。检查两者是否对应相邻前缀，别把写完 token 后的预测值用了两遍。

> [!WARNING]
> **核对价值标签来自平均还是取优。** 对带噪声的估计取最大，会偏爱碰巧高估的动作： $\mathbb{E}[\max_b\widehat{Q}_ b]\ge\max_b\mathbb{E}[\widehat{Q}_ b]$。固定数据集里缺少覆盖的动作可能一直得不到纠正。同理，多次续写取平均估计的是 Actor 的价值，挑最好的一次衡量的是搜索能力。即使完美拟合后者，也可能高估单次生成的表现。

## 5. 动手实现与互动自测

**[05_gae.py](../../../exercises/05_gae.py)** · [测试](../../../tests/test_05_gae.py) · [参考实现](../../../reference/05_gae.py)

**本章只回看一步特例。** 让 `gae` 取 `lam=0`，`n_step_returns` 取 `n=1`。用开头的 `values=[[0.4,0.7,0.6,0]]`，只标最后一步终止。两份目标应与 TD target 行一致，优势应与误差行一致。下面的命令会测试整道练习，包括第 05 章的多步情形。

先填 `rewards=[[0,0,1]]`、`terminated=[[False,False,True]]`、`gamma=1`。核对 `value_targets` 为 `[[0.7,0.6,1.0]]`，`advantages` 为 `[[0.3,-0.1,0.4]]`（允许浮点舍入误差）。

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 5
```

**自测 1** · 最终通过的回答，为什么中间会有负的 TD Error？

<details><summary><b>查看参考思路</b></summary>

第二步只比较「眼前奖励加新预测」和旧预测。0.6 比 0.7 低，因而误差为负。最终成功是后来才知道的事，不会倒过来修改这次一步预测。

</details>

**自测 2** · 去掉 detach 就能无偏估计 Bellman 残差梯度吗？关键看哪一项？

<details><summary><b>查看参考思路</b></summary>

一般不能。单样本会多出 $\gamma\mathbb{E}[\mathrm{Cov}(\delta,D_{t+1}\mid S_t)]$。这一项为零时才吻合。固定前缀独立抽两次，分别估计两个因子，可以去掉同一样本引起的相关性。

</details>

## 6. 本章小结与延伸阅读

- Critic 预测当前 Actor 的剩余回报，输入是动作之前的前缀。
- MC 用完整结局，TD(0) 用一步奖励和后继预测。半梯度更新固定目标。
- Critic 精确时，TD 误差给定状态和动作的条件均值就是优势；后继预测误差可能让策略更新有偏。

**下一章：** 第二步的 −0.1 后面紧跟着 +0.4。如果让它听到一半的后续消息，符号还会是负的吗？

[Sutton & Barto, Ch. 6, 9, 13](https://www.andrew.cmu.edu/course/10-703/textbook/BartoSutton.pdf) · [Schulman et al., GAE](https://arxiv.org/pdf/1506.02438) · [算法与出处](../../../ALGORITHMS.md)

[← 上一章 03 策略梯度与基线](ch03_policy_gradient_baselines.md) · [下一章 05 多步回报与 GAE →](ch05_nstep_gae.md)
