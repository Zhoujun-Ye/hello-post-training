**简体中文** · [English](../../en/appendix/appendix_a_theoretical_synthesis.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 附录 A · 后训练目标与梯度的统一速查表

> [!NOTE]
> **核心问题**：两段代码算出同一个 KL，为什么反向传播的结果不同？
>
> **学习目标**：沿着掩码、优势、归约和裁剪追踪单个动作的系数，用小词表核对 KL 梯度。
>
> **先修与练习**：第 3、7、9、22 章；回顾练习 12。
>
> **预计用时**：约 50 分钟。

## 1. 问题背景与核心直觉

两种 KL 惩罚的实现可以在任意输入上给出相同的数值，却产生不同的更新。`detach()` 保留张量的值，同时切断一条求导路径。当策略既负责采样又负责给动作评分时，这两条路径各有明确的数学含义。

本附录先分解每个动作对数概率梯度前的系数，再单独推导正则项的梯度。借助只有两个词元的词表，可以精确计算惩罚的期望值和更新的期望方向，排除采样噪声的影响。

## 2. 图解与数值示例

![图 14：前向与反向 KL 的拟合倾向，以及固定采样权重时三种估计量的梯度](../../../assets/figures/fig14_kl_divergences.svg)

图 14 中， $p$ 是待训练的策略， $q$ 是固定目标。最后一行的估计值对应反向 KL，平均导数却对应前向 KL。下图将动作更新与这项额外的梯度分开表示。

```mermaid
flowchart LR
    D["数据：当前策略、旧策略或教师"] --> M["掩码：哪些 token 是动作？"]
    M --> A["信用：回报、评论家、同组样本或教师"]
    A --> W["权重：归约、比率和裁剪门"]
    W --> G["Actor 梯度"]
    K["独立 KL 损失：检查梯度截断位置"] --> G
```

设两条回复长度为 2 和 8，优势与概率比均为 1，裁剪门均开启。若先在各回复内取平均，再对两条回复取平均，每条回复分得一半权重。再除以各自长度，短回复每个 token 占 $1/4$，长回复每个占 $1/16$。若把十个 token 合并取平均，每个都占 $1/10$。奖励不变，单个 token 之间的四倍权重差却消失了。

| 归约方式 | 短答每个 token | 长答每个 token | 短答、长答各占总权重 |
|---|---:|---:|---:|
| 先按回复平均 | 1/4 | 1/16 | 50%、50% |
| 合并有效 token | 1/10 | 1/10 | 20%、80% |

将每个系数乘以对应长度，即可还原整条回复的权重。这些是标量系数；梯度向量相加后的范数还取决于各向量的方向。

### 十二种策略更新的梯度系数

设批次含 $G$ 条轨迹， $L_i$ 为第 $i$ 条轨迹的动作 token 数， $N=\sum_i L_i$， $Z$ 为指定的归一化常数。省略 token 概率比 $r$、序列几何平均比率 $s$ 和依赖优势符号的裁剪门 $C$ 的下标。比较组内记 $D_i=R_i-\bar{R}$；奖励不全相同时记 $H_i=D_i/\hat{\sigma}_ R$。

表中每一行采用一种具体的归约约定。将信用、每个动作的权重和该动作的对数概率梯度相乘，再对动作位置求和。单独的正则项另行求导。即使算法名称不变，改变分母也会改变更新。

| 方法 | 数据与信用分配 | 每动作权重 | 裁剪与正则 |
|---|---|---|---|
| REINFORCE | 新鲜回报 $G_{i,t}-b(s_{i,t})$ | $1/G$ | 无裁剪；正则可选 |
| Actor-Critic / GAE | 当前策略下由 $V_\phi$ 构造的 TD 迹 | $1/G$ | 无裁剪；熵可选 |
| PPO | 旧策略轨迹，逐 token GAE | $rC(r)/N$ | 对称 token 门；KL 放奖励或损失 |
| GRPO | 同题结果 $H_i$ | $rC(r)/(G L_i)$ | 对称 token 门；直接加 $k_3$ 惩罚 |
| DAPO | 动态筛选混合组， $H_i$ | $rC(r)/N$ | 上界更宽；无参考 KL |
| Dr. GRPO | 同题结果 $D_i$ | $rC(r)/(G L_{\max})$ | 对称 token 门；可选 $k_3$ |
| GSPO | 组内优势 $\hat{A}_ i$ | $sC(s)/(G L_i)$ | 序列门；可选 $k_3$ |
| CISPO | 组内优势 $\hat{A}_ i$ | $\mathrm{sg}[\mathrm{clip}(r,l,h)]/Z$ | 权重限幅，不硬截断；可选 $k_3$ |
| OPD | 学生前缀， $\log\pi_{\mathrm{teacher}}-\log\pi_\theta$ | 新鲜或裁剪后的学生权重 | token 规则；隐式反向 KL |
| MT-GRPO / MT-GSPO | 整局优势跨轮共享 | 按 token 比率 $r$ 或轮次比率 $s_{i,k}$ 加权，见下式 | token 或轮次门；可选 $k_3$ |
| Tree-GRPO | 叶轨迹在树内与提示组内的标准分之和 | 叶轨迹动作取 $rC(r)/Z$ | 此处用 token 门；可选 $k_3$ |
| GiGPO | 匹配访问， $\hat{A}_ {i}^{\mathrm{ep}}+\omega\hat{A}_ {i,k}^{\mathrm{step}}$ | 该轮动作取 $rC(r)/Z$ | 此处用 token 门；可选 $k_3$ |

按第 22 章的多轮归约约定，记 $n_{i,k}$ 为某非空轮的动作 token 数， $U$ 为全批次非空轮数。两种归约下每个 token 的权重分别为

```math
w_{i,t}^{\mathrm{token}}=\frac{r_{i,t}C(r_{i,t})}{N},
\qquad
w_{i,t}^{\mathrm{turn}}=\frac{s_{i,k}C(s_{i,k})}{U n_{i,k}}.
```

第 23 章区分了 Tree-GRPO 的**叶轨迹**信用与局部诊断。后者比较分支 $v_b$ 与父节点 $u$，把差值 $\hat{V}(v_b)-\hat{V}(u)$ 分配给一条边。GiGPO 在同一任务内匹配访问记录，仅将合成优势广播给对应轮次。分组方式本身并不决定分母。

| 选择 | 得到什么 | 优先检查 |
|---|---|---|
| REINFORCE 与 GAE | 完整回报无自举误差；评论家可降方差 | 长时域噪声与小 $\lambda$ 下的估值偏差 |
| PPO 与 GRPO | 学习状态价值，或免评论家做同题比较 | 旧数据和裁剪偏差，或同分组、长度与难度权重 |
| DAPO 与 Dr. GRPO | 都去掉逐回复长度倒数；后者还去掉标准差缩放 | 筛选后的题目构成与固定分母下的梯度尺度 |
| GSPO 与 CISPO | 抑制孤立比率尖峰，或保留局部梯度 | 反向变化抵消，或没有硬信赖域截断 |
| OPD 与多轮结果信用 | 稠密 token 区分，或直接任务结果 | 教师差值噪声与无关轮次一起受奖 |
| Tree-GRPO 与 GiGPO | 可控分叉，或复用已有访问记录 | 树大小不一，或锚点稀疏、错配 |

## 3. 数学推导与算法原理

### A. 从目标函数到得分函数估计量

固定奖励和环境动力学，用 $\nabla P_\theta=P_\theta\nabla\log P_\theta$ 对轨迹概率求导。对数导数中只有策略因子有贡献。令历史 $h_{i,t}$ 包含观察，记 $g_{i,t}=\nabla_\theta\log\pi_\theta(z_{i,t}\mid h_{i,t})$。采样 Actor 的上升方向为

```math
\hat{g}(\theta)=\sum_{i=1}^G\sum_{t=1}^{|z_i|}
m_{i,t}\thinspace w_{i,t}(\theta)\thinspace\hat{A}_{i,t}\thinspace g_{i,t}.
```

上式给出**上升方向**，不含评论家损失、独立正则项和全词表蒸馏。策略动作处取 $m=1$，提示与工具输出处取零。这些输入仍然保留在历史中。

若用梯度下降在当前参数处复现这个方向，可写成 $-\sum m\thinspace\mathrm{sg}[w\hat{A}]\log\pi_\theta$，其中 $\mathrm{sg}$ 表示停止梯度。这里固定系数，是因为系数已经包含对原目标求导的结果。若在对 PPO 裁剪收益求导**之前**就固定概率比，反而会消除该项对策略的依赖。

**信用分配。** 固定状态时 $\mathbb{E}_ \pi g=\nabla\sum_a\pi(a)=0$，所以减去与当前动作无关的基线不改变期望，但差基线可能增大方差。GAE 使用

```math
\delta_t=R_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t),\qquad
\hat{A}_{t}=\sum_{j\ge0}(\gamma\lambda)^j\delta_{t+j}.
```

当 $\lambda=1$ 且真实终止时自举值为零，中间价值项相消，剩下回报减基线。较小的 $\lambda$ 会留下中间估值误差。独立同题采样时，恒有 $D_i=\frac{G-1}{G}(R_i-\bar{R}_ {-i})$。固定 $G$，包含自身的中心化相对留一法只引入常数收缩；再除以组标准差就引入了**依赖样本**的缩放。

### B. Importance Ratio 与裁剪门

```math
r_{i,t}=\frac{\pi_\theta(z_{i,t}\mid h_{i,t})}{\pi_{\mathrm{old}}(z_{i,t}\mid h_{i,t})},\qquad
s_i=\exp\left(\frac{1}{L_i}\sum_t m_{i,t}\log r_{i,t}\right).
```

固定 $A$，设边界 $l=1-\epsilon_{\mathrm{low}},h=1+\epsilon_{\mathrm{high}}$，最大化 $\min(rA,\mathrm{clip}(r,l,h)A)$。因 $\nabla r=rg$，除折点外梯度为 $rC(r)Ag$。仅在 $(A\gt 0,r\gt h)$ 或 $(A\lt 0,r\lt l)$ 时关门。

| $r=1.4$，边界 $[0.8,1.2]$ | PPO 归约前系数 | CISPO 归约前系数 |
|---|---|---|
| $A=+1$ | 0 | 1.2 |
| $A=-1$ | -1.4 | -1.2 |

GSPO 中 $\nabla s_i=(s_i/L_i)\sum_t m_{i,t}g_{i,t}$ 解释了长度因子。两个比率为 2 和 0.5 时 $s_i=1$，序列门看不到变化。单个比率只校正给定前缀下的动作，不校正前缀出现的频率。环境动力学一致且支持充分时，轨迹比率为 $\prod_t r_{i,t}^{m_{i,t}}$，**不是**几何平均。

### C. KL 散度与采样统计量

全程沿用练习 12 的记号： $p=\pi_\theta$ 是当前策略， $q$ 冻结， $u=q/p$， $d=\log p-\log q=-\log u$， $g=\nabla_\theta\log p$。假设共同正支持、前缀固定且样本新鲜。与 $r$ 相反， $u$ 把**当前策略放在分母**。表中列损失梯度，不是上升方向。

| 目标或统计量 | 期望值 | 对策略参数的梯度 |
|---|---|---|
| 前向 KL $F$ | $D_{\mathrm{KL}}(q \parallel p)$ | $-\mathbb{E}_ q g$ |
| 反向 KL $B$ | $D_{\mathrm{KL}}(p \parallel q)$ | $\mathbb{E}_ p[dg]$ |
| $k_1=d$ | $B$ | $0$ |
| $k_2=d^2/2$ | $\mathbb{E}_ p[d^2]/2$ | $\mathbb{E}_ p[dg]$ |
| $k_3=u-1+d$ | $B$ | $\mathbb{E}_ p[(1-u)g]=\nabla F$ |

前两行对精确散度求导，后三行则**固定采样权重**后对统计量求导再平均。它们不是三种新散度。 $k_1$ 可以为负； $k_2$ 非负，但数值上只是局部近似，因为 $e^{-d}-1+d=d^2/2+O(d^3)$。

**推导前两行。** $F=\sum q\log q-\sum q\log p$ 的第一项是常数。对 $B=\sum p d$ 使用乘积法则：

```math
\nabla F=-\sum_y q(y)g(y),\qquad
\nabla B=\sum_y p(y)d(y)g(y)+\sum_y p(y)g(y)=\mathbb{E}_p[dg].
```

前向 KL 惩罚漏掉目标质量（SFT、RFT）；反向 KL 惩罚在目标概率极低处放置质量（RLHF 正则、OPD）。容量不受限时两者都在 $p=q$ 取最小。覆盖模式和追逐模式描述的是受约束时的倾向，并非 Pass@k 保证。

### D. 对期望求导与对导数取期望

对该词表上任一可微统计量 $k_\theta(y)$，乘积法则将求导分为两条路径：

```math
\begin{aligned}
\nabla_\theta\sum_y p(y)k_\theta(y)
&=\sum_y k_\theta(y)\nabla_\theta p(y)+\sum_y p(y)\nabla_\theta k_\theta(y)\\
&=\mathbb E_p[k_\theta g]+\mathbb E_p[\nabla_\theta k_\theta].
\end{aligned}
```

第一项反映**抽到哪个词元**的概率怎样变化；第二项反映**给定这个词元后统计量**怎样变化。对记录下来的词元 ID 做常规反向传播，只保留第二项。枚举词表并固定外层概率，可以精确复现这一项的期望。

对 $k_1$，保留的导数为 $g$，均值为零。对 $k_2$，平方项求导得到 $dg$，其期望恰好是反向 KL 的梯度。这里梯度一致，数值却未必一致。

对第三个统计量，由 $\log u\le u-1$ 可得 $k_3\ge0$。由 $\mathbb{E}_ p u=\sum q=1$ 可知其期望值为 $B$。然而 $\nabla u=-ug$，且 $\nabla d=g$，因此

```math
\nabla\sum_y\mathrm{sg}[p(y)]k_3(y)
=\mathbb{E}_p[(1-u)g]=\mathbb{E}_p g-\mathbb{E}_q g=\nabla F.
```

去掉 detach，缺失的分数函数项 $\mathbb{E}_ p[k_3 g]$ 就会回来，恢复 $\nabla B$。另一条路是把 $\log q-\log p$ 放进冻结奖励，把上升代理目标取负用于最小化：

```math
L_{\mathrm{reward}}=-\sum_y\mathrm{sg}[p(y)]\mathrm{sg}[-d(y)]\log p(y),
\qquad \nabla L_{\mathrm{reward}}=\mathbb{E}_p[dg]=\nabla B.
```

它的标量不必等于 $B$。取 $p=(0.8,0.2)$、 $q=(0.5,0.5)$，第一个 logit 的前向梯度为 $p_1-q_1=0.3$，反向梯度为 $0.8\cdot0.2\log4\approx0.222$。固定样本直接加 $k_3$ 得前者，奖励塑形得后者。

## 4. 从公式到代码与工程细节

下例只改变外层概率是否参与求导。掩码选择有效的决策位置，**不筛选词表中的词元**。第二个位置代表填充，对数值和梯度均无贡献。

```python
logits = torch.tensor([[0.8, 0.2], [0.5, 0.5]]).log().requires_grad_()
valid = torch.tensor([True, False])
logp = logits.log_softmax(-1)
p = logp.exp()
logq = torch.full_like(p, 0.5).log()
d = logp - logq
k3 = torch.expm1(-d) + d             # q / p - 1 + d
live = (p * k3).sum(-1)[valid].mean()
fixed = (p.detach() * k3).sum(-1)[valid].mean()
g_live, = torch.autograd.grad(live, logits, retain_graph=True)
g_fixed, = torch.autograd.grad(fixed, logits)
print(live.item(), fixed.item(), g_live[0, 0], g_fixed[0, 0])
```

两个数值都约为 0.1927 nat，第一个 logit 的导数却分别约为 0.2218 与 0.3000。若把内层概率也固定，这个对照就失去了意义。沿词表维度求和得到每个前缀处的期望，随后才在有效位置之间取平均。

若使用旧样本，外层 $p$ 将换成行为分布。此时既不能照搬 $\mathbb{E}_ p g=0$，也不能直接将 $p$ 与 $q/p$ 约去。裁剪动作概率比无法恢复前缀的分布。

## 5. 配套练习与思考题

回顾练习 12 · [12_kl_gradients.py](../../../exercises/12_kl_gradients.py) · [测试](../../../tests/test_12_kl_gradients.py) · [参考实现](../../../reference/12_kl_gradients.py)

### 练习 12：把数值与梯度分开验算

用有限、适中的 `[B,V]` logits 枚举所有 token。用 log-softmax，先沿词表求和，再对批次取平均。`kl_objectives(logits, reference)` 按前向、反向、采样 $k_3$ 的顺序返回。参考策略始终冻结；第三项只 detach 采样概率，不要切断 $u$ 内的 $p$。这里不需要蒙特卡洛采样。

在 `reward_kl_surrogate(logits, reference)` 中同时冻结采样权重与奖励，仅最后的对数概率保留梯度。用新计算图和 `torch.autograd.grad` 核对三组等式： $k_3$ 值对反向、 $k_3$ 梯度对前向、奖励损失梯度对反向。记得用不同的分布；分布相等时所有梯度都为零，错误实现也可能看似正确。

两个参数都传未归一化的 logits。如果从概率出发，先取对数。`reward_kl_surrogate` 同样先对词表求和再取批均值，返回单个标量。即便输入 `reference` 开启了求导，也应检查它没有收到梯度。

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 12
POSTTRAINLAB_TARGET=reference bash run-test 12
```

### 自测

1. 当 $r=0.6$、 $A\gt 0$、边界为 $[0.8,1.2]$ 时，为什么 PPO 仍更新这个 token？CISPO 用多大权重？

<details>
<summary>查看答案</summary>

正优势希望提高动作概率。比率 0.6 位于下界外，未裁剪项更小，PPO 仍用 0.6 乘优势。CISPO 则用脱图的下界权重 0.8 乘优势。

</details>

2. 为什么每次扰动都重算采样权重的有限差分会与 detach 后的 $k_3$ 自动微分不一致？扰动时应固定哪些数值？

<details>
<summary>查看答案</summary>

每次都重算外层概率，相当于对完整的反向 KL 求导。应在扰动前保存外层采样权重和参考分布，扰动时只重算统计量内部的当前概率。检验奖励代理损失时还要固定奖励。

</details>

## 6. 本章小结与延伸阅读

- 先确认采样分布和动作掩码，再把优势、归约、比率和裁剪逐项代入。
- PPO 可能关闭局部梯度，CISPO 限制权重，GSPO 让整条回答共享裁剪决策。
- 固定前缀、新鲜采样且冻结采样权重时，第三种估计量的期望值对应反向 KL，平均梯度对应前向 KL。

第 28 章中，验证后的教师提供固定的采样权重。因此，似然目标只对学生的对数概率求导，与表中前向 KL 一行相同。

**延伸阅读**

[GAE](https://arxiv.org/abs/1506.02438) · [PPO](https://arxiv.org/abs/1707.06347) · [DeepSeekMath](https://arxiv.org/abs/2402.03300) · [DAPO](https://arxiv.org/abs/2503.14476) · [GSPO](https://arxiv.org/abs/2507.18071) · [GiGPO](https://arxiv.org/abs/2505.10978) · [Approximating KL Divergence](https://joschu.net/blog/kl-approx.html)

[算法索引](../../../ALGORITHMS.md)

---

[上一章: 29](../part4-rsi/ch29_rsi_grounding_limits.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)
