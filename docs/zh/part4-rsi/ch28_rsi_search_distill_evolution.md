**简体中文** · [English](../../en/part4-rsi/ch28_rsi_search_distill_evolution.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 28 章 · 搜索、蒸馏与自我演化

> [!NOTE]
> **核心问题**：每题最多试八次，怎样教会只能答一次的学生？
>
> **学习目标**：推导验证后的目标分布，估算投影损失，实现一次筛选式 SFT。
>
> **先修与练习**：第 6、13、27 章；主练习 38。
>
> **预计用时**：约 60 分钟。

## 1. 问题背景与核心直觉

训练时，代码助手可以测试八份候选补丁，部署时却只能提交一份。若三份补丁通过测试，其中两份完全相同，保留重复样本就能反映该解法在成功采样中的频率。若先去重再平均，则每种已观察到的解法权重相同。

Expert Iteration 将性能变化分为两部分：搜索改变决策的分布，拟合决定单次采样的策略能在多大程度上重现这个分布。搜索找到修复方案的概率衡量前一个过程。要衡量学生的成功率，还需让它独立作答一次，并在多道题上统计结果。

## 2. 图解与数值示例

![图 13：每题多次采样，筛出通过的回答做蒸馏，再独立评估单次作答](../../../assets/figures/fig13_rsi_search_distill.svg)

图 13 区分了两个概率：一道题能提供训练样本的概率，以及给定样本通过验证时各解法的条件概率。右侧曲线仅示意可能的学习结果。

设 A、B、C 三种答案的概率为 $(0.6,0.3,0.1)$，只有 B 和 C 通过。单次成功率是 0.4，独立尝试四次至少成功一次的概率是 $1-0.6^4=0.8704$。但在有成功的条件下，**第一个通过的答案**有 75% 是 B、25% 是 C，并非各半。

| 量 | 例中数值 | 分母 |
|---|---|---|
| 基础成功率 | 0.4 | 所有单次抽样 |
| 期望覆盖率 | 0.8704 | 所有四次尝试组 |
| 验证目标的奖励 | 1 | 仅限通过的样本 |
| 学生成功率 | 未知 | 拟合后的新单次抽样 |

**从首次通过到保留全部。** 练习 38 不在第一次通过时停止。假设四次抽到 A、B、B、C，实际重放 B、B、C，这一题里 B 的样本占比是 2/3。75% 是给定通过时的总体概率，不是每批必须满足的配额。固定通过次数后，每个通过样本都服从同一个条件分布。

这里用 $N$ 表示尝试上限。到了练习接口，尝试次数写成 `k`，而 `N` 表示切分前的题目总数。

## 3. 数学推导与算法原理

### 1. Search-Verify-Distill：构造教师

固定题目 $x$，将旧策略简记为 $\pi$。设 $R$ 为二元奖励， $p=\sum_y\pi(y)R(y)\gt 0$。若通过验证的答案 $y$ 在第 $j+1$ 次采样时首次带来成功，前 $j$ 次独立尝试必须全部失败，随后恰好抽到该答案。不同首次成功位置的事件互斥，将它们的概率按等比数列求和，得到

```math
\mathbb{P}(\text{first pass is }y)=\pi(y)\sum_{j=0}^{N-1}(1-p)^j
=\pi(y)\frac{1-(1-p)^N}{p}.
```

除以至少成功一次的概率。尝试上限从条件分布中消失了，却**仍然决定哪些题能进入训练**：

```math
T_{\mathrm{RS}}(y\mid x)=\frac{\pi(y\mid x)\mathbf{1}[R(x,y)=1]}{p(x)},\qquad
\mu_{\mathrm{solved}}(x)\propto\mu(x)[1-(1-p(x))^N].
```

若 $p=0$，拒绝采样无法提供目标。仅为便于分析，在这些题上约定教师沿用旧策略。其余题上有 $R^2=R$，将教师分布代入期望奖励得到 $\sum_y\pi(y)R(y)^2/p$，化简后为 $p/p=1$。因此理想搜索增益为 $\mathbb{E}_ \mu[(1-p)\mathbf{1}[p\gt 0]]$。

这个增益假定在所有 $p$ 为正的题上都能得到条件教师。若单次成功率为 0.001，尝试四次只能覆盖约 0.4% 的此类题目。覆盖率减去单次成功率衡量的是有限次搜索的提升，与理想教师增益不同。

面对连续评分，可以用 Gibbs 重加权进行软选择。这里 $\beta$ 是**逆温度**：

```math
T_\beta(y)=\frac{\pi(y)e^{\beta R(y)}}{Z(\beta)},\qquad
Z(\beta)=\sum_y\pi(y)e^{\beta R(y)}.
```

取零时得到 $\pi$。二元奖励下通过的概率质量为 $pe^\beta/(1-p+pe^\beta)$，故 $p\gt 0$ 时让 $\beta$ 趋于无穷就得到拒绝采样分布。对归一化因子求两次导数，就能看出奖励为何不降：

```math
\mathbb{E}_{T_\beta}R=\frac{Z'}{Z},\qquad
\frac{d}{d\beta}\frac{Z'}{Z}=\frac{Z''}{Z}-\left(\frac{Z'}{Z}\right)^2
=\mathrm{Var}_{T_\beta}(R)\ge 0.
```

将 $\log(T_\beta/\pi)=\beta R-\log Z$ 在倾斜分布下取期望，左侧得到正向 KL；在原策略下取期望，左侧得到反向 KL 的相反数。两式相减，归一化项消去。对 $\beta\gt 0$ 有

```math
\mathbb{E}_{T_\beta}R-\mathbb{E}_{\pi} R
=\frac{D_{\mathrm{KL}}(T_\beta \parallel \pi)+D_{\mathrm{KL}}(\pi \parallel T_\beta)}{\beta}
\ge\frac{D_{\mathrm{KL}}(T_\beta \parallel \pi)}{\beta}.
```

这里保证的是搜索所用的奖励。Best-of-N 和树搜索也会改变目标分布，却不一定服从这个 Gibbs 公式。

### 2. Distillation：算清投影损失

固定搜索教师 $T$，在策略族 $\Pi$ 中选择 $q\in\Pi$，最小化：

```math
\mathbb{E}_{\mu} D_{\mathrm{KL}}(T \parallel q)
=\mathbb{E}_{\mu}\sum_y T(y\mid x)\log T(y\mid x)
-\mathbb{E}_{\mu,T}\log q(y\mid x).
```

第一项是教师负熵，不随 $q$ 变化。因此在验证样本上做最大似然（RFT）就是近似前向 KL 投影。OPD 则在学生生成的前缀上查询教师；在线 RLVR 还可以利用新采到的失败轨迹。STaR 可以在给定正确答案后为失败题补推理，练习 38 没有这一步。

投影目标中的**整条序列**对数概率是各 token 对数概率之和。练习 38 将每个和除以各自的回答长度，并且只在已解题之间取平均。这两项约定都会改变训练权重的分布。下述保证针对学生实际产生的序列分布，不要求学生一定由某种特定方法拟合。

拟合出的学生最多损失多少奖励？当 $0\le R\le1$ 时，由 $\sum_y(T-q)=0$ 可以减去常数 $1/2$，再用 Pinsker 不等式：

```math
\left|\sum_y(R-1/2)(T-q)\right|
\le\frac{1}{2}\sum_y|T-q|
=D_{\mathrm{TV}}(T,q)\le\sqrt{D_{\mathrm{KL}}(T \parallel q)/2}.
```

全程使用自然对数和**同一个**题目分布 $\mu$。记 $\varepsilon=\mathbb{E}_ {\mu} D_{\mathrm{KL}}(T \parallel q)$、 $J(q)=\mathbb{E}_ {\mu,q}R$。平均差的绝对值不超过各题绝对差的平均。先代入逐题上界，再对凹函数平方根使用 Jensen 不等式：

```math
\begin{aligned}
|J(T)-J(q)|
&\le \mathbb E_{x\sim\mu}\left|\mathbb E_{T(\cdot\mid x)} R-\mathbb E_{q(\cdot\mid x)} R\right|\\
&\le \mathbb E_{x\sim\mu}\sqrt{D_{\mathrm{KL}}(T(\cdot\mid x)\parallel q(\cdot\mid x))/2}
\le \sqrt{\varepsilon/2}.
\end{aligned}
```

加减教师分数，首先得到精确分解。只有最后一步才将带符号的投影损失换成上界：

```math
J(q)-J(\pi)=\underbrace{J(T)-J(\pi)}_{\Delta_{\mathrm{search}}}
-[J(T)-J(q)]\ge\Delta_{\mathrm{search}}-\sqrt{\varepsilon/2}.
```

在这些前提下，搜索提升 0.12、残余 KL 为 0.02 nat，至少能保证提升 0.02。下界为负只表示无法判定。训练交叉熵不等于残余 KL，换评分器或换任务分布也不能直接沿用保证。

二元验证还有一个更紧的特例。假设在评估分布下，教师对每道题都必然通过。记学生的通过概率为 $a(x)$，给定通过时的序列分布为 $q_+$。在教师的支持集上有 $q=a(x)q_+$。若 KL 有限，代入定义即得

```math
D_{\mathrm{KL}}(T\parallel q)
=-\log a(x)+D_{\mathrm{KL}}(T\parallel q_+)
\ge -\log a(x).
```

于是 $a(x)$ 至少为逐题 KL 取负后的指数。对题目取平均，再用指数函数的凸性，得到 $J(q)\ge e^{-\varepsilon}$。第二项 KL 衡量**通过答案之间**的分布差异。即使学生总能通过，这一项也可能很大。若教师在某些评估题上可能失败，就不能直接使用这个特例。

### 3. 课程、档案库与策略的改进

自博弈中，对 $0\lt \hat{p}_ k(x)\lt 1$ 附近的新题验题、去重，再搜索和拟合，最后与固定题库组对比。小样本试跑零成功并不证明没有支持。验证集别丢掉旧题型。

在 AlphaEvolve 式档案库里，保存三元组 $(c,s(c),d(c))$：程序、实测适应度、区分生态位的描述符。从 $\mathcal{P}_ t$ 选多样的父代 $B_t$，用 $\pi(\cdot\mid B_t)$ 提议修改，只接纳正确的候选 $\mathcal{V}_ t$。若评分稳定且各生态位保留精英：

```math
\mathcal{P}_{t+1}=\mathrm{Select}(\mathcal{P}_{t}\cup\mathcal{V}_{t}),\qquad
F_{t+1}^{\star}=\max\left(F_t^{\star},\max_{c\in\mathcal{V}_t}s(c)\right)\ge F_t^{\star}.
```

没有有效候选就保留旧最优。即使权重冻结也有此保证。用成功的父代与修改配对来训练，是另一项干预。

| 主张 | 等预算对照 |
|---|---|
| 档案库更好 | 固定提案者，换初始与演化后的父代 |
| 提案者更强 | 两代模型从同一档案库起步，用相同隐藏输入评测 |
| 研究循环更有效 | 跨代比较每单位总成本带来的有效训练栈改进，并设冻结训练方案对照 |

## 4. 从公式到代码与工程细节

回答 `[5, 0, 0]` 的掩码可以是 `[True, True, False]`。第一个零表示结束，第二个零才是填充。用 `ids != 0` 重建掩码会把 EOS 的学习信号一起丢掉。

记 $S$ 为已解训练题集合， $P_i$ 为题目 $i$ 的通过样本下标集合， $L_{ij}$ 为通过回答的有效长度。已解集合非空时，经验损失为

```math
\mathcal L=
-\frac{1}{|S|}\sum_{i\in S}
\frac{1}{|P_i|}\sum_{j\in P_i}
\frac{1}{L_{ij}}\sum_{t=1}^{L_{ij}}
\log q_\theta(y_{ijt}\mid x_i,y_{ij,\lt t}).
```

若两道已解题分别有三条和一条通过样本，前三条序列各占 1/6，第四条占 1/2。若混合所有通过样本再平均，每条就都占 1/4。下面用 `owner` 标识每条通过样本所属的题目，`nll` 只包含对通过样本做可微重放得到的逐词元损失。

```python
# accepted: [B, k]；valid、nll: [通过样本数, T]
counts = accepted.detach().sum(1)
solved = counts.gt(0)
if solved.any():
    length = valid.sum(1)
    row_weight = 1.0 / (solved.sum() * counts[owner])
    token_weight = row_weight[:, None] / length[:, None]
    weight = (token_weight * valid).detach()
    assert torch.allclose(weight.sum(), weight.new_tensor(1.0))
    loss = (nll[valid] * weight[valid]).sum()
```

已解题等权消除了当前批次内通过次数的影响，却无法弥补未覆盖的题目。若没有题目通过，应跳过重放与优化器更新。留出集只用于测量训练前后独立作答的表现；若据此选择检查点，就改变了评估协议。

## 5. 配套练习与思考题

主练习 38 · [38_search_distill.py](../../../exercises/38_search_distill.py) · [测试](../../../tests/test_38_search_distill.py) · [参考实现](../../../reference/38_search_distill.py)

### 练习 38：从左填充到一次更新

```python
def sequence_distill_round(actor, optimizer, prompts, verify, generator, *, k, max_new_tokens,
                           attention_mask, train, heldout, evaluate):
    ...
```

1. **切分。** `prompts` 为整数 `[N,P]`，`attention_mask` 为同形布尔左填充掩码。每行至少一个有效 token，中间不能有空洞。`train` 和 `heldout` 是各自至少选中一行且互斥的布尔 `[N]` 掩码。训练题数为 `B`。切分非法或 `k`、`T=max_new_tokens` 非正时抛出 `ValueError`。
2. **先评估。** 清空梯度。在 `torch.no_grad()` 下调用 `evaluate(actor, heldout_prompts, heldout_mask)`，保存无搜索 Pass@1 标量 `before`。两个留出输入分别取自 `prompts[heldout]` 和 `attention_mask[heldout]`。不要把评测值用于训练或筛选。
3. **只搜索训练题。** 按[练习 04](../../../exercises/04_reinforce_step.py) 在 `no_grad` 下自回归生成，关闭 dropout。每题连续复制 `k` 次，温度 1，概率用 FP32，以 `torch.multinomial(probs, 1, generator=generator)` 按原顺序仅抽取活跃行。先 `prefill(ids, mask)`，以后用 `decode(last_ids, mask, cache)`，只传最新一列 token 和完整前缀掩码。行数减少时，先用 `select_cache(cache, local_indices)` 按当前缓存的局部行号收缩。首个 EOS 0 有效，其后补零、掩码为假；全结束即停，最多生成 `T` 步。
4. **先筛再重放。** 对整批回答在 `no_grad` 下只调用一次 `verify(ids, mask)`，要求返回布尔 `[B,k]`，否则抛出 `ValueError`。只取通过的回答和对应提示，保留重复样本。用一次带梯度的 teacher forcing 前向，不用缓存，也不重新采样。拼接提示与回答的掩码，按输入宽度截取后传给 `attention_mask=`。位置 `P-1+t` 预测第 `t` 个回答 token（从 0 开始）。
5. **更新。** 用 FP32 计算选中 token 的负对数概率。先对每条回答的有效位置平均，再对每题的通过样本平均，最后对已解题平均。反传并更新一次。若全拒绝，跳过带梯度前向、反传和 `optimizer.step()`，损失为标量零。
6. **再评估。** 即使没更新，也对相同留出输入在 `no_grad` 下再次调用 `evaluate` 得到 `after`。返回以下字典，所有张量都脱离计算图。

| 键 | 形状 | 含义 |
|---|---|---|
| `ids`、`mask` | `[B,k,T]` | 所有尝试的回答 ID 和布尔有效位，不含提示 |
| `accepted` | `[B,k]` | 每次尝试的布尔判定 |
| `loss`、`coverage` | 各为标量 | 更新前的三层平均 NLL；至少一次通过的题数除以全部 `B` 道训练题 |
| `before`、`after` | 各为标量 | 留出集更新前、后的无搜索 Pass@1 |

**手算一次归约。** 三道训练题分别通过 3、1、0 条。第一题的三条即使完全重复也都保留。四条回答权重依次为 1/6、1/6、1/6、1/2。若各自的平均 NLL 为 1、1、1、3，则 `loss` 为 2，`coverage` 为 2/3。第三题只进入覆盖率的分母。

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 38
POSTTRAINLAB_TARGET=reference bash run-test 38
```

### 自测

1. 为什么提高尝试上限会改变入选题目的构成，却不改变 B 在首次通过答案中 75% 的占比？

<details>
<summary>查看答案</summary>

每次独立尝试中，B 和 C 的概率比都是 3:1。前面连续失败的概率对两者相同，条件化后约掉了。不同题的基础通过率却不同，提高上限会让更多难题进入训练。

</details>

2. 若档案库最优分上涨，但同父代起步时新旧提案者打平，哪项提升仍未得到证明？

<details>
<summary>查看答案</summary>

只能确认档案库中出现了更好的产物。重置父代后没有测出提案者变强，更不能据此推断训练方案的单位成本收益提高了。

</details>

## 6. 本章小结与延伸阅读

- 增加尝试次数会改变入选题目的构成；独立采样下，同题通过答案的条件分布不变。
- 搜索提升能否保留，取决于拟合误差；理论保证要求评分器和任务分布不变。
- 练习 38 保留重复样本，先平均有效词元，再平均题内通过样本，最后平均已解题。

第 29 章讨论验证器的误判怎样改变学生所拟合的分布。

**延伸阅读**

[Expert Iteration](https://arxiv.org/abs/1705.08439) · [RFT](https://arxiv.org/abs/2308.01825) · [STaR](https://arxiv.org/abs/2203.14465) · [AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/)

[算法索引](../../../ALGORITHMS.md)

---

[上一章: 27](ch27_rsi_rl_foundations.md) · [教程目录](../README.md) · [下一章: 29](ch29_rsi_grounding_limits.md)
