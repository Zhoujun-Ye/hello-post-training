**简体中文** · [English](../../en/part2-post-training/ch07_ppo.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 07 章 · PPO：旧回答还能用几次？

> [!NOTE]
> **核心问题**：复用旧回答时，概率比能修正什么，又会遗漏什么？
>
> **学习目标**：判断裁剪方向，分清 KL 的值与梯度，用 GAE 构造两类训练目标。
>
> **先修与练习**：第 03–06 章；练习 09–12。
>
> **预计用时**：约 55 分钟。

## 1. 为什么需要它？一个真实场景

你给代码助手采了一批长回答，跑完单元测试后还想再用这批结果训练一次。可是更新过的模型可能已经换了一种解法，旧回答中根本没有那段前缀。

生成一批长回答很贵。PPO（Proximal Policy Optimization）让我们在同一批回答上更新多轮。问题是，第一步之后，它们就不再来自当前策略。**哪些偏差可以用概率比修正，哪些必须重新采样才能看见？**

## 2. 一图看懂与直觉推导

![图 05：正负优势对应的 PPO 裁剪平台与独立的参考 KL](../../../assets/figures/fig05_ppo_clipping_kl.svg)

先选优势符号对应的面板，再沿横轴移动。下表的斜率对概率比 $r$ 求导，不是对模型参数求导。图下方的 KL 比较的是另一个策略。

某 token 在采样时概率为 0.10，现在为 0.13，比值 $r=1.3$。设容差为 0.2，PPO 比较原始收益和裁剪收益，取较小者。试着先遮住最后一列：

| $r$ | $A$ | $rA$ | $\mathrm{clip}(r,0.8,1.2)A$ | 局部斜率 |
|---|---|---|---|---|
| 1.3 | 2 | 2.6 | 2.4 | 0 |
| 1.3 | -2 | -2.6 | -2.4 | -2 |
| 0.7 | 2 | 1.4 | 1.6 | 2 |
| 0.7 | -2 | -1.4 | -1.6 | 0 |

四项都越界，只有两项被压平。坏动作概率升得太高时，仍然得把它拉回来。单纯对比值做 Clipping 会丢掉这种纠错能力。

## 3. 核心数学与算法拆解

### 局部换分布为什么只在起点可靠？

记冻结的采样策略为 $b=\pi_{\theta_{\mathrm{old}}}$，当前策略为 $p=\pi_\theta$。固定前缀 $s_t=(x,y_{\lt t})$，若 $b$ 覆盖 $p$ 的支持集，在求和中乘除 $b$ 得

```math
r_t=\frac{p(y_t\mid s_t)}{b(y_t\mid s_t)},\qquad
\mathbb{E}_{p}[f]=\mathbb{E}_{b}[r_tf],\qquad
\nabla_\theta r_t=r_t\nabla_\theta\log p(y_t\mid s_t).
```

将 $f$ 换成冻结优势，未裁剪目标的梯度就是比值加权的策略梯度估计。起点 $r_t=1$，但仍需要正确的时间权重和无梯度偏差的优势估计。

看一条**新**轨迹。初始分布固定、终值为零时，把旧策略的 TD 残差按折扣求和，中间价值相消，剩下新回报减旧初值。令 $\bar{A}(s)=\sum_a p(a\mid s)A^b(s,a)$，则

```math
J(p)-J(b)=\mathbb{E}_{p}\left[\sum_{t=0}^{T-1}\gamma^t A^b(s_t,a_t)\right],
\quad
L_b=\sum_t\gamma^t\mathbb{E}_{s\sim d_t^b}[\bar{A}(s)].
```

```math
J(p)-J(b)-L_b=\sum_t\gamma^t\sum_s(d_t^p(s)-d_t^b(s))\bar{A}(s).
```

起点的分布差与平均优势都为零，所以在光滑有限时域、精确优势下，误差局部为二阶。若新策略更常进入自己不擅长的前缀，旧批次就可能过于乐观。未见过的前缀没有比值可裁。

### 单侧裁剪与联合目标

```math
F(r,A)=\min(rA,\mathrm{clip}(r,1-\epsilon,1+\epsilon)A).
```

正优势取 $A\min(r,1+\epsilon)$，负优势因不等号翻转取 $A\max(r,1-\epsilon)$。平台梯度为零，活动段为 $rA\nabla_\theta\log p$，折点广义梯度是两者的凸包。这只是未裁剪样本收益的下界，不是真实回报的下界。

教材的奖励级 KL 版本最大化以下有效 token 均值， $V^{\star}$ 在这里表示冻结回归目标：

```math
\mathbb{E}_{t}[F(r_t,\hat{A}_{t})-c_1(V_\phi(s_t)-V_t^{\star})^2+c_2\mathcal{H}(p_t)],
\qquad V_t^{\star}=V_t^{\mathrm{old}}+A_t^{\mathrm{raw}}.
```

练习另做价值裁剪：令 $v_c=v_0+\mathrm{clip}(v-v_0,-\epsilon,\epsilon)$，最小化 $\frac{1}{2}\max((v-V^{\star})^2,(v_c-V^{\star})^2)$。收益取小、误差取大，都是保守地看待改进。

全词表熵 $\mathcal{H}(p)=-\sum_v p(v)\log p(v)$ 鼓励探索。记 $g=\nabla_\theta\log p$，由 $\mathbb{E}_ {p}[g]=\nabla_\theta 1=0$，乘积求导得 $\nabla_\theta\mathcal{H}=-\mathrm{Cov}_ p(\log p,g)$。熵不懂任务，系数过大也会稀释成功轨迹。

### k1/k2/k3 Estimator：值对了，梯度呢？

固定参考 $q=\pi_{\mathrm{ref}}$ 不随批次刷新。固定前缀、共同正支持集下，令 $u=q/p$， $\ell=-\log u$：

```math
k_1=\ell,\qquad k_2=\frac{1}{2}\ell^2,\qquad k_3=u-1-\log u.
```

$k_1$ 单次可负， $k_2$ 是局部二阶近似。由 $\log u\le u-1$ 和 $\mathbb{E}_ {p}[u]=1$， $k_3$ 逐点非负，且与 $k_1$ 同为 $D_{\mathrm{KL}}(p \parallel q)$ 的无偏值估计。但把样本固定后， $\nabla_\theta u=-ug$，于是

```math
\mathbb{E}_{p}[\nabla_\theta k_3]=\mathbb{E}_{p}[(1-u)g]=-\mathbb{E}_{q}[g]
=\nabla_\theta D_{\mathrm{KL}}(q \parallel p).
```

```math
\nabla_\theta D_{\mathrm{KL}}(p \parallel q)=\mathbb{E}_p[(\ell+1)g]=\mathbb{E}_p[\ell g].
```

区别在于有没有对采样概率求导。损失级直接加 $\beta k_3$ 得到前一种期望梯度；奖励级在采样时减去 $\beta\log(b/q)$ 再冻结，起点把对数比当作 score 权重。复用旧样本时，若要估计当前动作期望，还需比值校正。

```text
ids, mask, log_b = cached_sample(actor, prompts, attention_mask)
v0 = freeze(prefix_values(critic, prompts, ids, mask, attention_mask))
reward = zeros_like(log_b)
if beta != 0:
    log_ref = frozen_reference_scores(prompts, ids, mask, attention_mask)
    reward = -beta * (log_b - log_ref)
add_scores_on_terminal_rows(reward, mask)
raw = masked_GAE(reward, v0, gamma, lambda, bootstrap)
target = freeze(v0 + raw)
A = freeze(whiten_valid(raw, eps=1e-8))
repeat epochs:
    for batch in prompt_batches:
        zero_grad()
        for chunk in split(batch):
            log_p, v, entropy = replay(chunk, compute_entropy=(c2 != 0))
            gain = F(exp(log_p - chunk.log_b), chunk.A)
            loss = -gain + c1 * clipped_value_loss(v, chunk.v0, chunk.target) - c2 * entropy
            backward(sum_valid(loss, chunk.mask) / count_valid(batch.mask))
        step()
```

| 比较对象 | 何时固定 | 在练习 11 中的用途 |
|---|---|---|
| 当前策略与采样策略 | 整批冻结旧对数概率 | 比值进入策略裁剪 |
| 采样策略与参考策略 | 构造奖励时两边都冻结 | k1 进入 GAE，不额外对它求导 |
| 当前价值与旧价值 | 旧价值与回归目标整批冻结 | 旧价值是裁剪中心，目标用来算误差 |

## 4. 工程实战与常见踩坑

用第 2 节的四行核对日志：越界率为 4/4，真正压平率为 2/4。若两个指标都是 1，检查是否在乘优势之前就丢掉了原始比值。

> [!WARNING]
> 裁剪只取消该项的直接激励。其他 token、共享参数和正则项仍会移动概率。分别记录越界率和真正压平率，不能把它们当作硬信赖域。

> [!TIP]
> 先构造 critic 目标，再用有效 token 的总体标准差白化 actor 优势。采样、回放和参考打分使用相同温度；旧 log-prob 整批冻结，别每轮刷新。

## 5. 动手实现与互动自测

- [09_ppo.py](../../../exercises/09_ppo.py) · [测试](../../../tests/test_09_ppo.py) · [参考实现](../../../reference/09_ppo.py)
  `ppo_policy_loss`, `ppo_value_loss`, `masked_entropy`, `clip_fractions`
- [10_kl_estimators.py](../../../exercises/10_kl_estimators.py) · [测试](../../../tests/test_10_kl_estimators.py) · [参考实现](../../../reference/10_kl_estimators.py)
  `sampled_kl`, `shape_token_rewards`
- [11_ppo_step.py](../../../exercises/11_ppo_step.py) · [测试](../../../tests/test_11_ppo_step.py) · [参考实现](../../../reference/11_ppo_step.py)
  `ppo_step`
- [12_kl_gradients.py](../../../exercises/12_kl_gradients.py) · [测试](../../../tests/test_12_kl_gradients.py) · [参考实现](../../../reference/12_kl_gradients.py)
  `kl_objectives`, `reward_kl_surrogate`

### 实现清单

**09、10、12 · 分开检查值与梯度。**

- 09：策略损失对 N 个有效项取较小收益的负均值；价值损失对有效位置取较大平方误差均值的一半。只让当前预测求导。先排除填充再算全词表熵，禁用词元贡献和梯度均为零。`clip_fractions` 依次返回脱图的严格越界率、压平率，分母都是 N，零优势不算压平。
- 10：返回脱图的 `[B,T]` k1、k3，用 `expm1` 保留微小差异的 FP64 精度。逐词元扣除 KL 代价，每行只在最后有效位加分。奖励也脱图，允许掩码有缺口，忽略空行评分，非有限填充也要归零。
- 12：枚举 `[B,V]` 的词表，求和后取批均值，依次返回正向 KL、反向 KL 和外层采样概率冻结的 k3。参考始终冻结。奖励代理损失冻结采样概率与 `log q - log p` 奖励，只对乘奖励的 `log p` 求导。

### 11 · 从一次采样到多轮 PPO

**输入。** 独立实现每个训练步，关闭 dropout。`prompt_ids` 和必填的布尔 `attention_mask` 均为 `[B,P]`，只允许左填充，拒绝空行和中间有缺口的提示。采样前检查 `max_new_tokens`（T）至少为 1，`temperature`（默认 1）有限且为正，否则抛出 `ValueError`。

**必须缓存生成。** 在 `no_grad` 下先 `prefill(ids, mask)`，随后 `decode(last_ids, mask, cache)` 只输入最新的 `[N,1]` 个 ID，掩码覆盖完整前缀。两者均返回下一步 logits `[N,V]` 和缓存。每步只对未结束行按原顺序前向并用 `torch.multinomial(probs, 1, generator=generator)` 抽样。行数减少时，先用 `select_cache(cache, local_indices)` 按当前批的局部索引缩减缓存，再解码。计入首个 EOS 0，此后补零到 T 且掩码为假，全部结束即停。冻结生成时选中词元的旧对数概率。

**奖励与目标。** 每题一条回答。只调一次 `verify(ids, mask)` 得 `[B]` 分数，更新前遇到实际使用的非有限分数抛出 `ValueError`。冻结前缀价值。逐词元扣 `beta`（默认 0.1）乘 k1（旧策略减参考的对数概率），参考与策略同温；`beta=0` 时跳过参考，可传 `None`。默认上限也视作终止：末个有效位加分，自举为零。仅当 `bootstrap_truncated=True` 且没有 EOS 时忽略分数，用最后词元**之后**的冻结价值自举。最后一位恰为 EOS 仍算终止。

逆序计算 GAE（`gamma=1`, `lam=0.95`）。冻结旧价值加原始 GAE 得到的目标；只对白化后的优势做策略更新，白化在全批有效词元上减均值、除以总体标准差加 `1e-8`。单个有效词元的白化优势为零。

**重放不用缓存。** 固定提示和回答，不重采样，不通过生成反传。每次完整前向都用 `attention_mask=` 传入拼接提示和回答掩码后按输入宽度截取的结果。位置 `P-1+t` 预测从零开始的回答词元 t。采样和重放的策略 logits 均除以相同温度；概率、对数概率、分数和损失均用 FP32。

**分批更新。** 采样前检查 `epochs`（默认 2）至少为 1，必填的 `mini_batch_size`、`micro_batch_size` 都是按提示计的正整数，否则抛出 `ValueError`。默认 `shuffle=False`；开启后每轮用指定 generator 做一次 `randperm`，不刷新旧概率、优势或价值目标。每个 mini-batch 清一次梯度，每个 micro-batch 对每个可训练模型做一次可微的批量教师强制前向。各块损失和除以同一个 mini-batch 分母再反传，累积后更新一次。每轮用各次更新前的分子之和除以分母之和，计入尾批。

用同一个优化器更新 actor 与 critic。两项裁剪共用 `clip_eps=0.2`，最小化策略损失加 `value_coef=0.5` 倍价值损失，再减 `entropy_coef=0.01` 倍全词表熵；熵系数为零则跳过熵计算。分母为整个 mini-batch 的有效词元数：两块各有 2 和 6 个词元时都除以 8。

**返回脱图字典。** `ids`、布尔 `mask`、`old_log_probs`、`rewards`、白化 `advantages`、`targets` 均为仅含回答的 `[B,T]`，屏蔽位清零。`losses` 为每轮加权损失，形状 `[epochs]`。

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 9
bash run-test 10
bash run-test 11
bash run-test 12
```

### 互动自测

1. 为什么 $r=1.3,A=-2$ 仍有梯度，却不能保证下一步回到区间？

<details>
<summary>查看答案</summary>

负优势时取较小收益 $-2.6$，该分支对 $r$ 的斜率是 $-2$。它鼓励降低概率，但步长、共享参数和其他损失共同决定新比值，并没有投影操作。

</details>

2. 枚举 $k_3$ 时只冻结外层概率，与连分母里的 $p$ 也冻结有什么区别？

<details>
<summary>查看答案</summary>

只冻结外层权重时， $q/p$ 仍对策略求导，期望梯度对应 $D_{\mathrm{KL}}(q\parallel p)$。再冻结分母就切断最后一条梯度路径，数值却不变。

</details>

## 6. 本章小结与延伸阅读

- 动作比率只修正给定前缀上的分布，不能创造未见前缀。
- 裁剪平台由优势符号和越界方向共同决定。
- 价值目标保留原始 GAE，策略用白化优势；采样记录跨轮冻结。

如果手里只有标注好的回答对，能不能省去在线生成和 critic？第 08 章从同一个 KL 正则目标推导 DPO。

**延伸阅读**

[PPO](https://arxiv.org/abs/1707.06347) · [Truly Proximal Policy Optimization](https://arxiv.org/abs/1903.07940) · [算法索引](../../../ALGORITHMS.md)

---

[上一章: 06](ch06_sft_midtraining.md) · [教程目录](../README.md) · [下一章: 08](ch08_dpo.md)
