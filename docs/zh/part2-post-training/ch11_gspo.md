**简体中文** · [English](../../en/part2-post-training/ch11_gspo.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 11 章 · GSPO 与 TIS：两个比值，两种问题

> [!NOTE]
> **核心问题**：何时应该整条回答一起裁剪，何时需要纠正采样引擎偏差？
>
> **学习目标**：推导几何平均比，判断梯度是否保留，区分 GSPO 与 TIS。
>
> **先修与练习**：第 07、09、10 章；练习 23，回顾 20、29。
>
> **预计用时**：约 35 分钟。

## 1. 为什么需要它？一个真实场景

你在核对一条通过验证的证明。日志里，第一步选中词元的概率涨了 44%，下一步却变为原来的 1/1.44。

一条回答只拿到一个分数，为什么有些 token 被裁掉，有些仍在更新？另一个怪现象是，模型还没更新，训练端重算的概率就和生成端不同。**前者关乎在哪个粒度做决策，后者关乎样本到底来自哪个分布。**

Group Sequence Policy Optimization（GSPO）把裁剪移到回答级。Truncated Importance Sampling（TIS）则给引擎间的校正权重设上限。先把这两件事拆开。

## 2. 一图看懂与直觉推导

![图 08：对照 GRPO 与 GSPO 两行，查看裁剪决定的粒度](../../../assets/figures/fig08_rlvr_family_compare.svg)

对照 GRPO 与 GSPO 两行。两者都给回答等权，但只有 GSPO 在裁剪前合并了所有有效位置。沿下面两条路径跟踪同一组对数比。

```mermaid
flowchart TD
    A["有效词元的对数比"] --> B["GRPO: 逐词元取指数"]
    B --> C["逐词元裁剪，再平均收益"]
    A --> D["GSPO: 回答内先取均值"]
    D --> E["取指数得到几何平均比"]
    E --> F["每条回答裁剪一次"]
```

假设两个有效 token 的新旧概率比分别是 1.44 和 $1/1.44$，优势为正。为方便演算，先用 0.2 的对称容差：

```text
                         token 1        token 2
ratio                     1.44           0.6944...
GRPO gate                 flat           active
GSPO mean log-ratio       (log(1.44) + log(1/1.44)) / 2 = 0
GSPO ratio                exp(0) = 1
GSPO gate                 active         active
```

第二个 token 虽然跌破下界，却是正优势，需要允许恢复。GSPO 中，两次变化恰好抵消，整条回答继续参与更新。算术平均约为 1.067，并不是这里用的量。

## 3. 核心数学与算法拆解

### Sequence-Level Importance Ratio：先平均对数，再指数化

设 $h_{i,t}=(x,y_{i,\lt t})$， $b=\pi_{\theta_{\mathrm{old}}}$， $L_i$ 是有效回答长度。自回归分解给出精确序列比：

```math
r_{i,t}=\frac{\pi_\theta(y_{i,t}\mid h_{i,t})}{b(y_{i,t}\mid h_{i,t})},\qquad
\frac{\pi_\theta(y_i\mid x)}{b(y_i\mid x)}
=\prod_{t=1}^{L_i}r_{i,t}.
```

若每步都是 1.01，1000 步的乘积已超过两万。只把运算搬到对数域能避免中间连乘溢出，却改变不了权重的尺度。GSPO 取 $L_i$ 次方根：

```math
u_i=\frac{1}{L_i}\sum_{t=1}^{L_i}
[\log\pi_\theta(y_{i,t}\mid h_{i,t})-\log b(y_{i,t}\mid h_{i,t})],
\qquad s_i=e^{u_i}=\left(\prod_t r_{i,t}\right)^{1/L_i}.
```

现在答案是 1.01。这个几何平均是代理目标的一部分，不再是把旧序列分布精确换成新分布的重要性权重。沿用组内标准化优势 $\hat{A}_ i=(R_i-\bar{R})/(\hat{\sigma}+\delta)$，每条回答只比较一次：

```math
J_{\mathrm{GSPO}}=\mathbb{E}\left[\frac{1}{G}\sum_i
\min(s_i\hat{A}_i,\mathrm{clip}(s_i,1-\epsilon_l,1+\epsilon_h)\hat{A}_i)\right].
```

### 共享裁剪开关，不共享梯度方向

记 $g_{i,t}=\nabla_\theta\log\pi_\theta(y_{i,t}\mid h_{i,t})$。旧策略冻结，故 $\nabla_\theta u_i=\sum_t g_{i,t}/L_i$。再用指数链式法则得 $\nabla_\theta s_i=s_i\nabla_\theta u_i$。用 $I$ 表示活动分支，忽略折点和 KL，单条回答在组平均前贡献

```math
\nabla_\theta J_i^{\mathrm{GRPO}}=\frac{\hat{A}_{i}}{L_i}\sum_t I_{i,t}r_{i,t}g_{i,t},
\qquad
\nabla_\theta J_i^{\mathrm{GSPO}}=I_i\frac{s_i\hat{A}_{i}}{L_i}\sum_t g_{i,t}.
```

正优势且 $s_i\gt 1+\epsilon_h$，或负优势且 $s_i\lt 1-\epsilon_l$ 时， $I_i=0$。采样与回放分布一致时，起点比值全为一，两式相同。复用数据后才看得出不同：GSPO 让所有有效位置共用一个系数，但每个位置的 score 向量依然不同。

```text
ids, mask, old = cached_sample_groups(actor, prompts, attention_mask, G)
A = freeze(standardize_per_prompt(verify(ids, mask)))
repeat epochs:
    for batch in prompt_batches:
        zero_grad()
        for chunk in split(batch):
            new = replay_log_probs(chunk)
            u = sum_valid(new - chunk.old, chunk.mask) / count_valid_per_response(chunk.mask)
            s = exp(u)
            gain = minimum(s * chunk.A, clamp(s, 1-low, 1+high) * chunk.A)
            backward(-sum(gain) / batch.responses_count)
        step()
```

### TIS：优化之前，谁生成了数据？

同一个检查点，量化、并行、批处理和数值内核都可能使推理端分布 $a=\pi_{\mathrm{infer}}$ 与训练端旧分布 $b=\pi_{\mathrm{train}}$ 不同。把单个 token 的比值拆开：

```math
\frac{\pi_\theta}{a}=\underbrace{\frac{\pi_\theta}{b}}_{\mathrm{update}}
\underbrace{\frac{b}{a}}_{\mathrm{engine}}.
```

左边的整体变化可能在第一次更新前就不为一。固定前缀，若 $a$ 覆盖 $b$ 的支持集， $\rho(v)=b(v)/a(v)$ 使 $\mathbb{E}_ a[\rho f]=\sum_v b(v)f(v)=\mathbb{E}_ b[f]$。这只校正给定前缀的动作，不能补回没采到的前缀。

尾部 token 可能有 $a(v)=0.001,b(v)=0.02$，权重高达 20。设上限 $C=5$，对该 token 的指示函数，期望贡献从 0.02 降到 0.005。少掉的 0.015 就是截断偏差的大小。一般地，令 $(z)_ {+}=\max(z,0)$，由 $\min(\rho,C)=\rho-(\rho-C)_ {+}$ 得

```math
\mathbb{E}_{a}[\min(\rho,C)f]=\mathbb{E}_{b}[f]-\mathbb{E}_{a}[(\rho-C)_+f].
```

上限越小，尾部影响越受限，但丢掉的权重越多。若 $f$ 可正可负，偏差方向不固定。令 $C$ 趋于无穷可恢复精确校正，也可能让方差重新变大。

| 量 | 聚合或截断位置 | 用途 |
|---|---|---|
| 精确序列比 | 有效词元比值连乘 | 对整条回答换测度 |
| GSPO | 对数比取均值，指数化后裁剪 | 一条回答共享一个裁剪决定 |
| TIS | 训练快照与引擎的词元概率比只截上界 | 限制引擎校正的尾部权重 |

## 4. 工程实战与常见踩坑

先固定一次采样，在更新前比较引擎与训练端对同一词元的打分，再看更新后训练端分数的变化。第一个差异用来排查引擎，第二个才反映参数更新。练习 23 只记录生成时的旧值，不提供独立训练快照。

> [!WARNING]
> MoE 路由切换会造成局部比值尖峰。单个 log-ratio 改变 $d$ 只让 $\log s_i$ 改变 $d/L_i$，但反向变化也可能互相掩盖。分别监控 token 尾部和序列裁剪率，别照搬 PPO 容差。

> [!NOTE]
> 引擎差异可在同一权重下出现。Policy lag 则是异步采样用旧参数，即便引擎完全一致也会发生。限制最大滞后步数是在吞吐与偏差间取舍，不等同于 TIS。

## 5. 动手实现与互动自测

- [23_gspo_step.py](../../../exercises/23_gspo_step.py) · [测试](../../../tests/test_23_gspo_step.py) · [参考实现](../../../reference/23_gspo_step.py)
  `gspo_step`
- 回顾：[20_rlvr_variants.py](../../../exercises/20_rlvr_variants.py) · [测试](../../../tests/test_20_rlvr_variants.py) · [参考实现](../../../reference/20_rlvr_variants.py)
  `informative_groups`, `dapo_loss`, `dr_grpo_loss`, `gspo_loss`, `cispo_loss`, `overlong_penalty`
- 回顾：[29_rollout_correction.py](../../../exercises/29_rollout_correction.py) · [测试](../../../tests/test_29_rollout_correction.py) · [参考实现](../../../reference/29_rollout_correction.py)
  `token_tis_weights`

### 实现清单

**输入。** 独立实现每个训练步，关闭 dropout。`prompt_ids` 和必填的布尔 `attention_mask` 均为 `[B,P]`，只允许左填充，拒绝空行和中间有缺口的提示。采样前检查 `max_new_tokens`（T）至少为 1，`temperature`（默认 1）有限且为正，否则抛出 `ValueError`。若 G 小于 2，也要在采样前抛出 `ValueError`。每条提示及掩码连续复制 `group_size`（G）次，保持同题回答相邻。

**必须缓存生成。** 在 `no_grad` 下先 `prefill(ids, mask)`，随后 `decode(last_ids, mask, cache)` 只输入最新的 `[N,1]` 个 ID，掩码覆盖完整前缀。两者均返回下一步 logits `[N,V]` 和缓存。每步只对未结束行按原顺序前向并用 `torch.multinomial(probs, 1, generator=generator)` 抽样。行数减少时，先用 `select_cache(cache, local_indices)` 按当前批的局部索引缩减缓存，再解码。计入首个 EOS 0，此后补零到 T 且掩码为假，全部结束即停。冻结生成时选中词元的旧对数概率。

每批只对回答 `[B,G,T]` 调用一次 `verify(ids, mask)`，冻结 `[B,G]` 分数。使用的分数非有限时，更新前抛出 `ValueError`。

**重放不用缓存。** 固定提示和回答，不重采样，不通过生成反传。每次完整前向都用 `attention_mask=` 传入拼接提示和回答掩码后按输入宽度截取的结果。位置 `P-1+t` 预测从零开始的回答词元 t。采样和重放的策略 logits 均除以相同温度；概率、对数概率、分数和损失均用 FP32。

**23 · 每条回答裁剪一次。** 逐题减分数均值、除以总体标准差加 `1e-6`。将冻结优势广播到有效词元以便返回；算损失时每条回答只用一个优势。对有效位置算 `r = exp(mean_valid(new - old))`，然后取 `c = clip(r, 1-low, 1+high)`。默认 `clip_eps=(3e-4, 4e-4)`，传标量则对称裁剪。将 `min(r*A, c*A)` 逐回答求和取负，除以整个 mini-batch 的回答数，不能按词元数加权。

**分批更新。** 采样前检查 `epochs`（默认 2）至少为 1，必填的 `mini_batch_size`、`micro_batch_size` 都是按提示计的正整数，否则抛出 `ValueError`。默认 `shuffle=False`；开启后每轮用指定 generator 做一次 `randperm`，不拆组、不刷新旧概率或优势。每个 mini-batch 清一次梯度，每个 micro-batch 对每个可训练模型做一次可微的批量教师强制前向。各块损失和除以同一个 mini-batch 分母再反传，累积后更新一次。每轮用各次更新前的分子之和除以分母之和，计入尾批。

**返回脱图字典。** 仅含回答的 `ids`、布尔 `mask`、`old_log_probs`、`advantages` 均为 `[B,G,T]`，无效位清零。`losses` 为每轮加权损失，形状 `[epochs]`。

**20 与 29 · 分开验证。** `gspo_loss` 接收 `[N,T]` 的新旧对数概率、布尔掩码和 `[N]` 优势，每条至少一个有效词元，只对 `new` 求导。`token_tis_weights` 则对 `[B,T]` 的 `exp(old - rollout)` 只截正上界 `cap`，返回脱图的同形权重，掩码外归零。不要给 23 增加 TIS 参数。

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 23
bash run-test 20
bash run-test 29
```

### 互动自测

1. 当两个 token 的比值互为倒数，序列比为一是否意味着梯度为零？

<details>
<summary>查看答案</summary>

不意味着。比值为一时处在活动段，导数中仍有优势乘以各位置 score 梯度的均值。对数比相消，不代表梯度向量也相消。

</details>

2. 若推理端从不采某个训练端概率为正的 token，提高 TIS 上限能修好吗？

<details>
<summary>查看答案</summary>

不能。该动作在采样分布中的概率为零，样本里不会出现这一项。只有改变采样支持集才有机会估计它的贡献。

</details>

## 6. 本章小结与延伸阅读

- 几何平均稳定比值尺度，但并非精确的序列换测度权重。
- GSPO 共享裁剪决定，各词元的梯度方向仍可不同。
- TIS 截断引擎校正权重，以偏差换取较小的尾部影响。

整条回答一旦落入平台，直接的策略梯度就没了。第 12 章的 CISPO 改为截断权重，让显式对数概率继续求导。

**延伸阅读**

[GSPO](https://arxiv.org/abs/2507.18071) · [TIS](https://www.opt-ml.org/papers/2025/paper116.pdf) · [AReaL](https://proceedings.neurips.cc/paper_files/paper/2025/hash/33c00862bfa29ac72ecf630a41e19352-Abstract-Conference.html) · [算法索引](../../../ALGORITHMS.md)

---

[上一章: 10](ch10_dapo_drgrpo.md) · [教程目录](../README.md) · [下一章: 12](ch12_cispo.md)
