**简体中文** · [English](../../en/part2-post-training/ch09_grpo.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 09 章 · GRPO：组内比较与回答长度

> [!NOTE]
> **核心问题**：没有 critic 时，如何用同题的其他回答衡量一次尝试？
>
> **学习目标**：手算组内优势，比较三种更新，估计预算内的混合组数。
>
> **先修与练习**：第 03、06、07 章；练习 15–19。
>
> **预计用时**：约 60 分钟。

## 1. 问题背景与核心直觉

一道难题得 0.6 分可能很出色，简单题得 0.6 分却可能很糟。PPO 训练 critic 估计前缀价值。Group Relative Policy Optimization（GRPO）换了个比较对象：**同一策略在同一道题上的其他尝试表现如何？** 省去价值模型的显存和训练开销，代价是多次生成，并且只知道整条回答赢没赢。

回想第 01 章的分支实验。那时我们把程序复制到同一个光标位置，再指定下一步。这里的四份程序却只保证题目相同。第一份也许用二分查找，第二份从头遍历，到了第十个 token，它们已经在回答不同的局部问题。

因此，同题平均分可以告诉我们“这次尝试比平常好多少”，却不能告诉我们“写到第十步时，换一个词能好多少”。理解这层区别，才能判断一个组内优势究竟给了模型什么信息。

## 2. 图解与数值示例

![图 07：一次成功、三次失败的组内优势，以及回答长度对词元权重的影响](../../../assets/figures/fig07_grpo_group_advantage.svg)

先看上半图：均值是 0.25，总体标准差约为 0.433，所以成功回答的优势约为 $0.75/0.433=1.73$。下半图再问：这个优势分给几个词元？

同一题采样四次，只有第一份通过。比较三种处理方式，暂时忽略数值稳定项：

```text
reward               1        0        0        0
minus group mean    .75     -.25     -.25     -.25
GRPO               1.732   -0.577   -0.577   -0.577
RLOO               1.000   -0.333   -0.333   -0.333
```

第一条对照其余三条时，基线为零。第二条对照其余三条时，基线是三分之一。GRPO 则让所有人共用同一个均值和标准差。三行优势符号相同，并不意味着跨题权重相同。

再做一道题，这次恰好两对两错。成功样本减均值后是 0.5，除以标准差 0.5，得到 1。两道题各拿出一条正确回答，验证器都给了满分，GRPO 却给前一条约 1.73 倍的权重。要理解这个差别，需要先把标准差写成通过率的函数。

## 3. 数学推导与算法原理

### 二元奖励的组内方差

给定 $x$，从 $b=\pi_{\theta_{\mathrm{old}}}$ 独立采样 $G$ 条，验证得到 $R_i$。用总体标准差，优势广播到有效 token：

```math
\bar{R}=\frac{1}{G}\sum_i R_i,\quad
\hat{\sigma}^2=\frac{1}{G}\sum_i(R_i-\bar{R})^2,\quad
\hat{A}_{i,t}=\hat{A}_i=\frac{R_i-\bar{R}}{\hat{\sigma}+\delta}.
```

对二元奖励， $\hat{p}=\bar{R}$ 就是这一组通过的比例。它是一次抽样得到的数，别把它当成模型在这道题上的真实成功概率。先展开平方，保留中间的交叉项：

```math
\begin{aligned}
\hat{\sigma}^2
&=\frac{1}{G}\sum_i(R_i^2-2\hat{p}R_i+\hat{p}^2)\\
&=\frac{1}{G}\sum_i R_i^2-2\hat{p}\left(\frac{1}{G}\sum_i R_i\right)+\hat{p}^2\\
&=\hat{p}-2\hat{p}^2+\hat{p}^2\\
&=\hat{p}(1-\hat{p}).
\end{aligned}
```

第三行只用到 0 和 1 的平方等于自身，即 $R_i^2=R_i$。所以 $\hat{\sigma}^2=\hat{p}-\hat{p}^2$。例子里方差为 3/16，开方才是约 0.433 的标准差。这里除以组大小而非组大小减一，因为要描述手上这四份回答的离散程度。

在有对有错的组里，暂时忽略很小的 $\delta$。成功时分子是 $1-\hat{p}$，失败时分子是 $-\hat{p}$。分别除以 $\sqrt{\hat{p}(1-\hat{p})}$，约去一个平方根因子：

```math
\hat{A}_{\mathrm{pass}}=\sqrt{\frac{1-\hat{p}}{\hat{p}}},\qquad
\hat{A}_{\mathrm{fail}}=-\sqrt{\frac{\hat{p}}{1-\hat{p}}}.
```

唯一一次成功得到 $\sqrt{G-1}$。这是对**已出现的**稀有成功加权。全对或全错时分子全为零，加稳定项也造不出对比，只有额外的 KL 项等仍可能起作用。

还有一个对称的结论：三对一错时，唯一的失败得到约 −1.73。标准化放大的是组内少数一方。若这次失败恰好是测试环境超时，这个错误信号也会一起被放大。

### 从回答优势到 token 梯度

在各自前缀上记 $r_{i,t}=\pi_\theta/b$， $u_{i,t}=\pi_{\mathrm{ref}}/\pi_\theta$。用第 07 章的单侧裁剪，最大化

```math
F(r,A)=\min(rA,\mathrm{clip}(r,1-\epsilon,1+\epsilon)A),\quad
k_3(u)=u-1-\log u.
```

```math
J=\mathbb{E}\left[\frac{1}{G}\sum_i\frac{1}{L_i}\sum_{t=1}^{L_i}
\left(F(r_{i,t},\hat{A}_{i})-\beta k_3(u_{i,t})\right)\right].
```

仔细看两个平均的次序。先把第 $i$ 条回答里的收益加起来，除以这条回答实际用掉的 $L_i$ 个 token，才对 $G$ 条回答平均。在采样起点，比值为 1，落在裁剪区间内部。把采样记录、长度和优势都固定，暂时关掉 KL，单条记录对组目标的梯度贡献为

```math
\begin{aligned}
\nabla_\theta J_i
&=\frac{1}{G L_i}\sum_t\hat{A}_i\nabla_\theta r_{i,t}\\
&=\sum_t\frac{\hat{A}_i}{G L_i}\nabla_\theta\log\pi_\theta(y_{i,t}\mid s_{i,t})
\qquad (r_{i,t}=1).
\end{aligned}
```

在采样起点，不计 KL，利用 $\nabla_\theta r=r\nabla_\theta\log\pi_\theta$，每个 token 的 score 系数为 $\hat{A}_ i/(G L_i)$。同优势下，20 个 token 的正确答案比 100 个 token 的正确答案每步强化强五倍。反过来，长错答每步受罚更轻。这是 Length Bias，不是模型已经学会判断哪一步错了。

这种加权甚至会改变对同一个前缀的学习。设一对回答开头完全一样，优势分别为 +1 和 −1，长度分别为 2 和 8。对共同的第一个 token，两条 score 向量完全相同。若按序列求和，它们的贡献抵消；按回答取均值后，留下的系数却是

```math
\frac{1}{2}\left(\frac{1}{2}-\frac{1}{8}\right)=\frac{3}{16}.
```

交换两条回答的长度，系数就变成负数。我们没有得到任何关于这个共同开头的新证据，变的只是后缀长度。第 10 章会用同一对回答比较几种不同的分母。

```text
responses, mask, log_old = cached_sample_groups(actor, prompts, attention_mask, G)
A = freeze(standardize_per_prompt(verify(responses, mask)))
if beta > 0: log_ref = frozen_reference_scores(prompts, responses, mask, attention_mask)
repeat epochs:
    for batch in prompt_batches:
        zero_grad()
        for chunk in split(batch):
            log_new = replay(chunk)
            gain = F(exp(log_new - chunk.log_old), chunk.A[..., None])
            if beta > 0: gain -= beta * k3(exp(chunk.log_ref - log_new))
            backward(-sum(masked_mean_per_response(gain, chunk.mask)) / batch.responses_count)
        step()
```

### RLOO 与 REINFORCE++：基线和尺度分开看

RLOO 不让自己参与基线。对 $G\gt 1$，从总分扣除自己可得

```math
b_{-i}=\frac{G\bar{R}-R_i}{G-1},\qquad
R_i-b_{-i}=\frac{G}{G-1}(R_i-\bar{R}).
```

同题独立、on-policy 且用序列 log-prob **之和**时， $g_i=\nabla_\theta\log\pi_\theta(y_i\mid x)$ 与基线独立， $\mathbb{E}[b_{-i}g_i\mid x]=\mathbb{E}[b_{-i}\mid x]\nabla_\theta 1=0$。所以 RLOO 无偏，含自己的均值仅让期望梯度乘上 $(G-1)/G$。若再除以随机长度或组内标准差，就不能照搬这个证明。

- REINFORCE++-Baseline 先逐题中心化，再对全批回答统一标准化，保留跨题尺度关系。练习 15 的损失另加 $\beta(\log\pi_\theta-\log\pi_{\mathrm{ref}})^2/2$。
- 普通 REINFORCE++ 在 token 奖励中扣 k1，末位加分，逆序累加无折扣回报，再跨所有有效 token 白化。不按组中心化， $G=1$ 也可用。

| 更新 | 优势的尺度 | 回答内归约 | 参考信号 |
|---|---|---|---|
| GRPO (16) | 逐题标准化 | 词元均值 | 可选的直接 k3 |
| RLOO (17) | 留一差值 | 词元和 | 无额外惩罚 |
| REINFORCE++ (18) | 全批词元回报白化 | 词元均值 | 奖励中的 k1 |
| Baseline (15) | 逐题中心化，全批回答标准化 | 词元均值 | 损失中的 k2 |

### 固定采样预算下的混合组与覆盖率

单次成功率为 $p$，扣除全对和全错即可得到混合概率。预算为 $B$ 次生成时，期望混合组数还要乘上能采的题数：

```math
q_G(p)=1-p^G-(1-p)^G,\qquad
\mathbb{E}[N_{\mathrm{mixed}}]=\lfloor B/G\rfloor\mathbb{E}_x[q_G(p_x)].
```

例如 $B=32,p=0.5$， $G=2$ 得 8 组， $G=4$ 只得 7 组。每题更容易获得对比，不等于总对比更多。再看 $f_k(p)=1-(1-p)^k$，它单调且在 $k\gt 1$ 时为凹函数。

这里的覆盖率是同一题独立尝试 $k$ 次至少成功一次的概率。两次都错才会使 Pass@2 失败；而两次都对虽然对覆盖率有利，却给不出组内对比。这就是两个指标衡量不同事情的原因。对 $f_k$ 用 Jensen 不等式，再对每道题的概率变化做一阶展开：

```math
\mathbb{E}_x[f_k(p_x)]\le f_k(\mathbb{E}_x[p_x]),\qquad
\Delta\mathrm{Pass@}k\approx\mathbb{E}_x[k(1-p_x)^{k-1}\Delta p_x].
```

两题从 $(0.4,0.4)$ 变到 $(0.9,0)$，平均 Pass@1 从 0.4 升到 0.45，Pass@2 却从 0.64 降到 0.495。固定独立解码下，反转意味着有题退步，不证明题内多样性减少。恰在 $p$ 近零、覆盖率边际收益接近 $k$ 时，混合概率也接近零。

## 4. 从公式到代码与工程细节

下面不重写完整的 GRPO 损失，而是测量它在采样起点给各位置的系数。设 `shift` 是选中 token 的对数概率增量。比值在零点的导数为 1，所以用增量的一阶项就能读出这些系数。两组各四条回答，第二组全对。

```python
import torch

reward = torch.tensor([[1., 0., 0., 0.], [1., 1., 1., 1.]])
length = torch.tensor([[2, 4, 2, 1], [2, 2, 2, 2]])
valid = torch.arange(4) < length[..., None]          # [B, G, T]
d = reward - reward.mean(1, keepdim=True)
scale = d.square().mean(1, keepdim=True).sqrt()
a = (d / (scale + 1e-6)).detach()                    # [B, G]
shift = torch.zeros(valid.shape, requires_grad=True)
per_row = shift.masked_fill(~valid, 0).sum(-1) / valid.sum(-1)
gain = (a * per_row).sum() / a.numel()               # B times G
coeff, = torch.autograd.grad(gain, shift)
torch.testing.assert_close(coeff.sum(-1), a / a.numel())
```

比较第一组的第二、三条回答。两条都错，前者长度是后者的两倍，`coeff` 中每个有效位置的绝对值只有一半。沿最后一维求和，二者又相等。第二组虽然系数全零，却仍占外层分母的一半；删掉它再求均值，第一组的系数就会翻倍。

若三条回答含 EOS 的长度分别为 1、3、2，生成时的活跃行数应为 3、2、1。第二次缩批时保留的是当前两行中的第一行，而不是原批次的第一个样本。缓存行一旦错位，同题优势仍可能看起来正常。

> [!WARNING]
> 先审计罕见成功。灵敏度 $s$、假阳性率 $\alpha$、真实通过率 $p$ 下，记录成功中误判占 $\alpha(1-p)/(sp+\alpha(1-p))$。固定正假阳性率时，越难的题，唯一的“成功”越可能是误判。

> [!TIP]
> 末步算错也会让前面正确的推导一起受罚。排查时分开记录混合率、答案长度和验证器错误，别只盯平均奖励。

## 5. 配套练习与思考题

- [15_grpo.py](../../../exercises/15_grpo.py) · [测试](../../../tests/test_15_grpo.py) · [参考实现](../../../reference/15_grpo.py)
  `group_advantages`, `grpo_loss`, `rloo_advantages`, `rloo_loss`, `reinforce_plus_plus_advantages`, `reinforce_plus_plus_loss`, `reinforce_plus_plus_baseline_advantages`, `reinforce_plus_plus_baseline_loss`
- [16_grpo_step.py](../../../exercises/16_grpo_step.py) · [测试](../../../tests/test_16_grpo_step.py) · [参考实现](../../../reference/16_grpo_step.py)
  `grpo_step`
- [17_rloo_step.py](../../../exercises/17_rloo_step.py) · [测试](../../../tests/test_17_rloo_step.py) · [参考实现](../../../reference/17_rloo_step.py)
  `rloo_step`
- [18_reinforce_pp_step.py](../../../exercises/18_reinforce_pp_step.py) · [测试](../../../tests/test_18_reinforce_pp_step.py) · [参考实现](../../../reference/18_reinforce_pp_step.py)
  `reinforce_pp_step`
- [19_group_sampling.py](../../../exercises/19_group_sampling.py) · [测试](../../../tests/test_19_group_sampling.py) · [参考实现](../../../reference/19_group_sampling.py)
  `sampling_stats`, `filter_gradients`

### 实现清单

**15 · 固定轨迹。** 对照第 3 节的表格和以下训练步。优势均脱图：GRPO、RLOO 与 Baseline 为 `[B,G]`，普通 REINFORCE++ 为 `[B,G,T]`。GRPO 同分或单例组返回零；RLOO 要求 G 至少为 2；普通版的恒定回报和掩码外优势归零。每条回答至少一个有效词元。损失仅对当前有效对数概率求导，忽略掩码外的 NaN 和 Inf。15 的 GRPO 只算裁剪项，Baseline 才另加 k2。

### 16–18 · 同一份采样记录，三种更新

**输入。** 独立实现每个训练步，关闭 dropout。`prompt_ids` 和必填的布尔 `attention_mask` 均为 `[B,P]`，只允许左填充，拒绝空行和中间有缺口的提示。采样前检查 `max_new_tokens`（T）至少为 1，`temperature`（默认 1）有限且为正，否则抛出 `ValueError`。16、17 要求 G 至少为 2，18 要求 G 至少为 1，否则在采样前抛出 `ValueError`。每条提示及掩码连续复制 `group_size`（G）次，保持同题回答相邻。

**必须缓存生成。** 在 `no_grad` 下先 `prefill(ids, mask)`，随后 `decode(last_ids, mask, cache)` 只输入最新的 `[N,1]` 个 ID，掩码覆盖完整前缀。两者均返回下一步 logits `[N,V]` 和缓存。每步只对未结束行按原顺序前向并用 `torch.multinomial(probs, 1, generator=generator)` 抽样。行数减少时，先用 `select_cache(cache, local_indices)` 按当前批的局部索引缩减缓存，再解码。计入首个 EOS 0，此后补零到 T 且掩码为假，全部结束即停。冻结生成时选中词元的旧对数概率。

每批只对回答 `[B,G,T]` 调用一次 `verify(ids, mask)`，冻结 `[B,G]` 分数。使用的分数非有限时，更新前抛出 `ValueError`。

**重放不用缓存。** 固定提示和回答，不重采样，不通过生成反传。每次完整前向都用 `attention_mask=` 传入拼接提示和回答掩码后按输入宽度截取的结果。位置 `P-1+t` 预测从零开始的回答词元 t。采样和重放的策略 logits 均除以相同温度；概率、对数概率、分数和损失均用 FP32。

- **16 · GRPO。** 逐题减分数均值、除以总体标准差加 `1e-6`，广播到有效词元。`beta=0` 为默认值，跳过参考；采样前若 `beta` 为负或为正却未提供 `reference`，抛出 `ValueError`。正系数时，在逐词元裁剪损失上加 `beta * (exp(d) - 1 - d)`，`d` 为冻结参考减**当前**策略的对数概率，保留当前分支梯度。

- **17 · RLOO。** 减去同题其余 G−1 条回答的均分，广播优势。整批一次可微教师强制，优势乘回答内有效对数概率之和，对 `B*G` 条回答取负均值。清梯度、反传、更新一次，不裁剪、不加参考惩罚，不传轮数或分批参数。

- **18 · REINFORCE++。** `reference` 是位置参数，`beta` 默认 0.1，为零则跳过参考，可传 `None`。逐词元按对数概率扣除 `beta * (old - ref)`，末个有效位加分。无折扣逆序累加，再对全批有效词元减均值、除以总体标准差加 `1e-6`。冻结逐词元优势，不再另加 KL。

**仅 16、18：** 参考与策略同温。先在完整采样批上计算优势，再逐词元用 `exp(new - old)` 和 `clip_eps=0.2` 取 PPO 负裁剪收益。先在回答内平均有效词元，再将各回答均值之和除以整个 mini-batch 的回答数。三题都只更新 actor。

**16、18 的分批更新。** 采样前检查 `epochs`（默认 2）至少为 1，必填的 `mini_batch_size`、`micro_batch_size` 都是按提示计的正整数，否则抛出 `ValueError`。默认 `shuffle=False`；开启后每轮用指定 generator 做一次 `randperm`，不拆组、不刷新旧概率或优势。每个 mini-batch 清一次梯度，每个 micro-batch 对每个可训练模型做一次可微的批量教师强制前向。各块损失和除以同一个 mini-batch 分母再反传，累积后更新一次。每轮用各次更新前的分子之和除以分母之和，计入尾批。

**返回脱图字典。** 仅含回答的 `ids`、布尔 `mask`、`old_log_probs`、`advantages` 均为 `[B,G,T]`，无效位清零。三题都返回标量 `loss`，不是 `losses` 向量：16、18 为最后一轮的加权损失，17 为更新前损失。

### 19 · 混合组与重试

`sampling_stats` 依次返回脱图的混合概率 `[N]`、期望组数标量和全局筛选后的提示权重 `[N]`。只数完整组，无法接受时权重全零。G 小于 1 或预算为负则抛出 `ValueError`。`filter_gradients` 用混合条件下的 `[N,D]` 更新，依次返回不筛选、拒绝后换题、固定原题重试的三个脱图 `[D]` 期望。按组等权，不加 KL；正权重提示若永远无法通过筛选，抛出 `ValueError`。

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 15
bash run-test 16
bash run-test 17
bash run-test 18
bash run-test 19
```

### 互动自测

1. $G=2$ 时，RLOO 与仅减均值的优势差多少倍？

<details>
<summary>查看答案</summary>

两倍。若分数为 1 和 0，减组均值得到 0.5 和 −0.5；留一法直接减去对方分数，得到 1 和 −1。

</details>

2. 给唯一成功更大权重，为什么无法解决全错组的问题？

<details>
<summary>查看答案</summary>

全错时每个分数都等于组均值，优势为零。调大系数无法产生对比；独立的参考惩罚即使有梯度，也不说明哪份回答更正确。

</details>

## 6. 本章小结与延伸阅读

四次尝试里唯一的成功得到了约 1.73 的优势。这个数来自同题的另外三次失败，无法定位某一步的功劳。把它分配给各个 token 时，回答长度又进入了分母，甚至能让两条回答完全相同的开头留下净梯度。解释一次更新，要把组内对比和回答内归约分开看。

如果全错组占满批次，长错答又只受到很小的逐步惩罚，该改采样还是改分母？第 10 章对比 DAPO 与 Dr. GRPO。

读 DeepSeekMath 的目标时，先圈出回答长度所在的位置。再看关于覆盖率与验证误差的延伸材料，区分“能采到正确回答”和“能可靠识别这份回答”。

[DeepSeekMath](https://arxiv.org/html/2402.03300#S4.SS1) · [ScaleRL](https://arxiv.org/html/2510.13786#S5) · [Yue et al.](https://arxiv.org/abs/2504.13837) · [Verifier errors](https://arxiv.org/html/2605.25252v1) · [OpenRLHF](https://openrlhf.readthedocs.io/en/latest/agent_training.html) · [算法索引](../../../ALGORITHMS.md)

---

[上一章: 08](ch08_dpo.md) · [教程目录](../README.md) · [下一章: 10](ch10_dapo_drgrpo.md)
