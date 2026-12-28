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

## 1. 为什么需要它？一个真实场景

夜间跑批时，代码助手可以试八次补丁。第二天在编辑器里，它只能提交一次。假设有三条补丁通过测试，其中两条一模一样。重复的那条该删吗？

**学生究竟该模仿哪个分布？搜索优势在蒸馏时会损失多少？** Expert Iteration 把构造更好的决策规则与用模型拟合这条规则分开。产物换成程序、课程或训练代码的修改时，这个区分依然重要。

## 2. 一图看懂与直觉推导

![图 13：每题多次采样，筛出通过的回答做蒸馏，再独立评估单次作答](../../../assets/figures/fig13_rsi_search_distill.svg)

把左侧的验证器想成一道筛子。筛子改变两个比例：一道题有没有样本留下来，以及留下来的样本里每种解法占多少。右图的曲线是示意，学生的成绩需要另测。

设 A、B、C 三种答案的概率为 $(0.6,0.3,0.1)$，只有 B 和 C 通过。单次成功率是 0.4，独立尝试四次至少成功一次的概率是 $1-0.6^4=0.8704$。但在有成功的条件下，**第一个通过的答案**有 75% 是 B、25% 是 C，并非各半。

| 量 | 例中数值 | 分母 |
|---|---|---|
| 基础成功率 | 0.4 | 所有单次抽样 |
| 期望覆盖率 | 0.8704 | 所有四次尝试组 |
| 验证目标的奖励 | 1 | 仅限通过的样本 |
| 学生成功率 | 未知 | 拟合后的新单次抽样 |

**从首次通过到保留全部。** 练习 38 不在第一次通过时停止。假设四次抽到 A、B、B、C，实际重放 B、B、C，这一题里 B 的样本占比是 2/3。75% 是给定通过时的总体概率，不是每批必须满足的配额。固定通过次数后，每个通过样本都服从同一个条件分布。

这里用 $N$ 表示尝试上限。到了练习接口，尝试次数写成 `k`，而 `N` 表示切分前的题目总数。

## 3. 核心数学与算法拆解

### 1. Search-Verify-Distill：构造教师

固定题目 $x$，把旧策略简记为 $\pi$。设 $R$ 为二元奖励， $p=\sum_y\pi(y)R(y)\gt 0$。对一个通过的 $y$，按首次成功的位置求和：

```math
\mathbb{P}(\text{first pass is }y)=\pi(y)\sum_{j=0}^{N-1}(1-p)^j
=\pi(y)\frac{1-(1-p)^N}{p}.
```

除以至少成功一次的概率。尝试上限从条件分布中消失了，却**仍然决定哪些题能进入训练**：

```math
T_{\mathrm{RS}}(y\mid x)=\frac{\pi(y\mid x)\mathbf{1}[R(x,y)=1]}{p(x)},\qquad
\mu_{\mathrm{solved}}(x)\propto\mu(x)[1-(1-p(x))^N].
```

若没有支持，即 $p=0$，就没有目标。仅为分析，约定这些题保持原策略。其余题因 $R^2=R$，理想条件奖励为 $p/p=1$。所以理想搜索增益为 $\mathbb{E}_ \mu[(1-p)\mathbf{1}[p\gt 0]]$。当 $p$ 极小但为正时，理想空间很大，有限预算下却几乎拿不到样本。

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

再把 $\log(T_\beta/\pi)=\beta R-\log Z$ 分别在两个分布下取期望并相减，得到更实用的恒等式。对 $\beta\gt 0$：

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

**先核对长度权重。** 序列对数似然把各 token 的对数概率相加，练习 38 还会除以有效回答长度。回答不等长时，这会改变每条序列的权重，不能把练习损失直接当作下文的序列 KL。

拟合出的学生最多损失多少奖励？当 $0\le R\le1$ 时，由 $\sum_y(T-q)=0$ 可以减去常数 $1/2$，再用 Pinsker 不等式：

```math
\left|\sum_y(R-1/2)(T-q)\right|
\le\frac{1}{2}\sum_y|T-q|
=D_{\mathrm{TV}}(T,q)\le\sqrt{D_{\mathrm{KL}}(T \parallel q)/2}.
```

在**同一个** $\mu$ 下取平均，对凹函数平方根用 Jensen 不等式。记 $\varepsilon=\mathbb{E}_ {\mu} D_{\mathrm{KL}}(T \parallel q)$、 $J(q)=\mathbb{E}_ {\mu,q}R$。加减教师分数：

```math
J(q)-J(\pi)=\underbrace{J(T)-J(\pi)}_{\Delta_{\mathrm{search}}}
-[J(T)-J(q)]\ge\Delta_{\mathrm{search}}-\sqrt{\varepsilon/2}.
```

在这些前提下，搜索提升 0.12、残余 KL 为 0.02 nat，至少能保证提升 0.02。下界为负只表示无法判定。训练交叉熵不等于残余 KL，换评分器或换任务分布也不能直接沿用保证。

### 3. 下一轮继承的是课程、档案库，还是研究能力？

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

## 4. 工程实战与常见踩坑

回答 `[5, 0, 0]` 的掩码可以是 `[True, True, False]`。第一个零表示结束，第二个零才是填充。用 `ids != 0` 重建掩码会把 EOS 的学习信号一起丢掉。

> [!WARNING]
> 把所有通过样本混在一起平均，会偏向简单题。已解题等权只能消除题间通过次数的影响，不能消除一道题完全没被采中的偏差。

> [!TIP]
> 若某算子只占运行时间的 10%，速度翻倍也只能节省总时间的 5%。研究型修改要在完整规模复测，计入 rollout、I/O 和所有被淘汰的实验。

> [!NOTE]
> 完整系统可用独立验证集决定晋级。练习中的 `heldout` 只用于报告，不能充当晋级依据。

## 5. 动手实现与互动自测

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

如果验证器偏偏会放过某种错解，这套流程会教给学生什么？第 29 章只改一条判定规则来检验。

**延伸阅读**

[Expert Iteration](https://arxiv.org/abs/1705.08439) · [RFT](https://arxiv.org/abs/2308.01825) · [STaR](https://arxiv.org/abs/2203.14465) · [AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/)

[算法索引](../../../ALGORITHMS.md)

---

[上一章: 27](ch27_rsi_rl_foundations.md) · [教程目录](../README.md) · [下一章: 29](ch29_rsi_grounding_limits.md)
