**简体中文** · [English](../../en/part2-post-training/ch10_dapo_drgrpo.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 10 章 · DAPO 与 Dr. GRPO：谁在给 token 分配权重？

> [!NOTE]
> **核心问题**：同一批回答，为什么换个分母就改变了长错答的训练信号？
>
> **学习目标**：分离筛选与塑形，算出每个词元的权重，按正确分母累积梯度。
>
> **先修与练习**：第 07、09 章；练习 20–22。
>
> **预计用时**：约 50 分钟。

## 1. 为什么需要它？一个真实场景

长推理的 RLVR 训练中，错误回答越来越长。是模型偏爱啰嗦，还是损失函数让长错答的每一步都少受了一点惩罚？DAPO 同时改变裁剪、采样、归约和奖励。Dr. GRPO 则追问：**如果去掉依赖这批样本的两个除数，会发生什么？**

## 2. 一图看懂与直觉推导

![图 08：比较 GRPO、DAPO 与 Dr. GRPO 的裁剪范围和归一化方式](../../../assets/figures/fig08_rlvr_family_compare.svg)

先读前三行。把优势写在分子，把图中的归一化因子乘进去，看看同一个错误词元在三种目标中各占多少。

先冻结同一组回答：2 个 token 的正确回答和 8 个 token 的错误回答，奖励为 1 和 0，长度上限 10。关闭长度惩罚，忽略稳定项。中心化后是 $\pm0.5$，标准化后是 $\pm1$。在新旧策略相同且无 KL 时：

| 方法 | 正确每步 | 错误每步 | 两条回答各自的系数和 |
|---|---:|---:|---|
| GRPO | +0.25 | -0.0625 | +0.5, -0.5 |
| DAPO | +0.10 | -0.10 | +0.2, -0.8 |
| Dr. GRPO | +0.025 | -0.025 | +0.05, -0.2 |

GRPO 给每份回答相同的归约权重，后两者给每个有效 token 相同的分母。最后一列只是系数相加；不同位置的 score 梯度方向不同，不能把它当作梯度范数。

## 3. 核心数学与算法拆解

### DAPO 的四个改动

**1. Clip-Higher。** 在相同前缀下，旧概率 $p_0$ 增加 $\Delta p$，则 $r=\pi_\theta/\pi_{\theta_{\mathrm{old}}}=1+\Delta p/p_0$。从 0.01 到 0.0125 与从 0.50 到 0.5025，绝对增量相同，比值却是 1.25 和 1.005。

```math
F_{a,b}(r,A)=\min(rA,\mathrm{clip}(r,1-a,1+b)A).
```

令 $a=0.2,b=0.28$，正优势的稀有 token 在 1.25 仍有梯度，而对称 0.2 已压平。负优势的下界仍是 0.8。扩大的是探索动作继续获得强化的空间，不是硬性概率约束。

**2. Dynamic Sampling。** 用正确性 $c_i\in\lbrace0,1\rbrace$ 判断是否保留组，事件为 $E=\lbrace0\lt \sum_i c_i\lt G\rbrace$。给定题目独立采样，单次通过概率为 $p_x$。扣除全对、全错，用 Bayes 公式得

```math
q_G(x)=1-p_x^G-(1-p_x)^G,\qquad
p_{\mathrm{eff}}(x)=\frac{p_{\mathcal{D}}(x)q_G(x)}{\mathbb{E}_{x'\sim p_{\mathcal{D}}}[q_G(x')]}.
```

每次换新题，平均要采 $1/\mathbb{E}[q_G]$ 组才能留一组。两类题原本等概率， $G=2$，通过率分别为 0.5 和 0.9，接受率为 0.5 和 0.18。保留组中前者占 $0.5/0.68\approx74\%$。这个分布会随策略变化。

**3. Token 级归约。** 对保留组中的回答集合 $I$，设 $L_i$ 为有效长度， $A_i$ 为逐题标准化后的优势。不加参考 KL，最大化

```math
J_{\mathrm{DAPO}}=\mathbb{E}\left[
\frac{\sum_{i\in I}\sum_{t=1}^{L_i} F_{a,b}(r_{i,t},A_i)}
{\sum_{i\in I}L_i}\right].
```

整个保留批次只除一次。若两个微批有 10 和 90 个有效 token，合并均值要按 1:9 加权，不能各占一半。

**4. 超长奖励塑形。** 硬截断容易把“还没写完”和“推理错误”混在一起。设上限 $T$、窗口 $0\lt W\le T$，用连续斜坡提前给出长度代价：

```math
P(L)=\mathrm{clip}\left(\frac{T-W-L}{W},-1,0\right),\qquad R_i=\mathrm{score}_i+P(L_i).
```

$T=100,W=20$ 时，长度 80、90、100、110 的惩罚分别是 0、-0.5、-1、-1。用 $R_i$ 算优势，不对离散长度求导。窗口越宽，越短的答案也可能受罚。

```text
for batch in initial_then_reserve:
    samples = cached_sample_and_freeze(batch.prompts, batch.attention_mask, G)
    acc, score = verify_and_split_fields(batch.verifier, samples)
    keep = nonconstant_per_group(acc)
    fill_slots_in_order(batch, samples, score, keep)
    if full: break
if any_survivors:
    retained = compact_filled_slots()
    A = freeze(standardize_per_group(retained.score + optional_length_penalty))
    repeat epochs: minimize_by_prompt_batch(-retained_token_mean(F_low_high(r, A)))
```

### Dr. GRPO：固定分母改变了什么？

保留组均值基线，不除标准差，恢复对称裁剪。单组目标为

```math
D_i=R_i-\bar{R},\qquad
J_{\mathrm{Dr.GRPO}}=\mathbb{E}\left[
\frac{1}{GT}\sum_i\sum_{t=1}^{L_i} F_{\epsilon,\epsilon}(r_{i,t},D_i)\right].
```

在活动分支起点， $\nabla_\theta r=\nabla_\theta\log\pi_\theta$。把三种目标都写成 score 的加权和，令 $A_i=D_i/(\hat{\sigma}+\delta)$，单组系数依次为

```math
w_{i,t}^{\mathrm{GRPO}}=\frac{A_i}{G L_i},\qquad
w_{i,t}^{\mathrm{DAPO}}=\frac{A_i}{\sum_j L_j},\qquad
w_{i,t}^{\mathrm{Dr.GRPO}}=\frac{D_i}{GT}.
```

关闭长度惩罚，把所有回答长度翻倍但仍在上限内，DAPO 的每步系数减半，Dr. GRPO 不变。再看二元奖励， $\sum_i D_i^2/G=\hat{p}(1-\hat{p})$，中等难度组的中心化信号均方最大。标准化会把非退化组的均方拉到接近一。这与是否做长度归约是两个独立选择。

固定新旧策略、组别和裁剪分支，关闭长度惩罚。只看已有词元的系数，忽略标准化中的微小稳定项：

| 单独改变一项 | GRPO | DAPO | Dr. GRPO |
|---|---|---|---|
| 一条回答变长，仍在上限内 | 只稀释这条回答 | 稀释整个保留批次 | 原有词元系数不变 |
| 只提高预算上限 | 不变 | 不变 | 所有系数缩小 |
| 同组分数乘以二 | 基本不变 | 基本不变 | 系数翻倍 |

## 4. 工程实战与常见踩坑

取 `acc=[1,0]`、`score=[1,0]`。若长回答被扣 1 分，短回答不扣，两条塑形分数都为零。它们仍属于保留组，贡献零分子和非零分母。把原始分数换成论文的 +1、−1，同一惩罚就不会抹平分差。

> [!WARNING]
> 不要用塑形后的分数筛组。全对但长度不同仍拒绝；通过筛选后分数恰好打平也仍计入分母。惩罚太强会牺牲需要长推理的题，按长度分桶检查准确率。

> [!NOTE]
> 筛选改变保留题目的分布，但若原先被拒组更新严格为零且各组等权，全局重采样的期望更新只是原来的常数倍。改用 token 权重或加入塑形后要重新分析。

## 5. 动手实现与互动自测

- [20_rlvr_variants.py](../../../exercises/20_rlvr_variants.py) · [测试](../../../tests/test_20_rlvr_variants.py) · [参考实现](../../../reference/20_rlvr_variants.py)
  `informative_groups`, `dapo_loss`, `dr_grpo_loss`, `gspo_loss`, `cispo_loss`, `overlong_penalty`
- [21_dapo_step.py](../../../exercises/21_dapo_step.py) · [测试](../../../tests/test_21_dapo_step.py) · [参考实现](../../../reference/21_dapo_step.py)
  `dapo_step`
- [22_dr_grpo_step.py](../../../exercises/22_dr_grpo_step.py) · [测试](../../../tests/test_22_dr_grpo_step.py) · [参考实现](../../../reference/22_dr_grpo_step.py)
  `dr_grpo_step`

### 实现清单

**20 · 固定轨迹。** `informative_groups` 将布尔 `[B,G]` 对错变成混合组标记 `[B]`。`dapo_loss` 和 `dr_grpo_loss` 只对 `[B,G,T]` 的 `new` 求导。前者接收 `[B,G]` 优势及保留标记，无有效词元返回可微零；后者接收 `[B,G]` 原始奖励，分母为 `B*G*max_completion_length`，配置长度不得小于 T。`overlong_penalty` 返回同形浮点惩罚，只允许正窗口且不超过上限，否则抛出 `ValueError`。`gspo_loss` 与 `cispo_loss` 分别见第 11、12 章。

### 21、22 · 先采样，再确定分母

**输入。** 独立实现每个训练步，关闭 dropout。`prompt_ids` 和必填的布尔 `attention_mask` 均为 `[B,P]`，只允许左填充，拒绝空行和中间有缺口的提示。采样前检查 `max_new_tokens`（T）至少为 1，`temperature`（默认 1）有限且为正，否则抛出 `ValueError`。若 G 小于 2，也要在采样前抛出 `ValueError`。每条提示及掩码连续复制 `group_size`（G）次，保持同题回答相邻。

**必须缓存生成。** 在 `no_grad` 下先 `prefill(ids, mask)`，随后 `decode(last_ids, mask, cache)` 只输入最新的 `[N,1]` 个 ID，掩码覆盖完整前缀。两者均返回下一步 logits `[N,V]` 和缓存。每步只对未结束行按原顺序前向并用 `torch.multinomial(probs, 1, generator=generator)` 抽样。行数减少时，先用 `select_cache(cache, local_indices)` 按当前批的局部索引缩减缓存，再解码。计入首个 EOS 0，此后补零到 T 且掩码为假，全部结束即停。冻结生成时选中词元的旧对数概率。

**21 · DAPO。** 采样前检查 `length_window`：默认 0 表示不调用惩罚函数，否则必须在 `[1,T]` 内。每批对 `[B,G,T]` 回答只调用一次 `verify(ids, mask)`。字典的 `acc` 和 `score` 均为 `[B,G]`，仅用二元 `acc` 筛选有对有错的组，原始 `score` 用于训练（论文为答对 +1、答错 −1）。若只返回一个张量，用原始分数同时计分和筛选，保留组内分数不全相同的组。窗口非法、验证字段非有限或 `acc` 非二元均抛出 `ValueError`，后两项在更新前检查。

1. `reserve=()` 可换成有限的惰性迭代器，每批提供 `(prompts, verifier, attention_mask)`，宽度同为 P，行数可变。各批用自己的验证器，按顺序用合格组补空位，连同提示掩码、回答和旧概率一起移动。不修改输入，补满即停止取批。
2. 筛选补位后才将第 3 节的长度惩罚加到原始分数上。逐题减均值，除以总体标准差加 `1e-6`，广播到有效词元。塑形后同分的合格组仍计入。只对保留组做可微前向；对 `exp(new - old)` 用 `eps_low=0.2`、`eps_high=0.28` 取 PPO 负裁剪收益，分母为整个 mini-batch 保留组的有效词元数。

**22 · Dr. GRPO。** 每批调用一次 `verify(ids, mask)`，得到冻结的 `[B,G]` 分数，若非有限则在更新前抛出 `ValueError`。逐题只减均值，广播到有效词元。对 `exp(new - old)` 做对称 PPO 裁剪（`clip_eps=0.2`），有效收益之和取负，除以当前 mini-batch 的提示数乘 `G*T`，提前结束也不变。

**重放不用缓存。** 固定提示和回答，不重采样，不通过生成反传。每次完整前向都用 `attention_mask=` 传入拼接提示和回答掩码后按输入宽度截取的结果。位置 `P-1+t` 预测从零开始的回答词元 t。采样和重放的策略 logits 均除以相同温度；概率、对数概率、分数和损失均用 FP32。

**分批更新。** 采样前检查 `epochs`（默认 2）至少为 1，必填的 `mini_batch_size`、`micro_batch_size` 都是按提示计的正整数，否则抛出 `ValueError`。默认 `shuffle=False`；开启后每轮用指定 generator 做一次 `randperm`，不拆组、不刷新旧概率或优势。每个 mini-batch 清一次梯度，每个 micro-batch 对每个可训练模型做一次可微的批量教师强制前向。各块损失和除以同一个 mini-batch 分母再反传，累积后更新一次。每轮用各次更新前的分子之和除以分母之和，计入尾批。

**返回脱图字典。** 仅含回答的 `ids`、布尔 `mask`、`old_log_probs`、`advantages` 均为 `[B,G,T]`，无效位清零。`losses` 为每轮加权损失，形状 `[epochs]`。21 另返回补位后的 `prompt_ids` 与 `attention_mask`，均为 `[B,P]`。候补耗尽时未补齐的槽位保留原行，优势为零；若全拒，跳过所有更新，`losses` 形状改为 `[0]`。

```bash
export POSTTRAINLAB_TARGET=exercises
bash run-test 20
bash run-test 21
bash run-test 22
```

### 互动自测

1. 若全组都正确但一条接近上限，为什么不能先扣长度分再筛选？

<details>
<summary>查看答案</summary>

若按扣分后的差异筛选，长度差就会被误当成对错差。用原始正确性判断，这一组全对，应当拒绝。

</details>

2. 只提高配置上限而不改已有回答，哪一种归约的系数会变？假设长度惩罚关闭。

<details>
<summary>查看答案</summary>

只有 Dr. GRPO。固定回答后，实际长度和有效词元数都不变；预算上限翻倍会让它的每个系数减半。

</details>

## 6. 本章小结与延伸阅读

- 先根据正确性筛组和补位，再用塑形分数算优势。
- DAPO 放宽上界，按保留组的有效词元数归一化。
- Dr. GRPO 只中心化，用配置的生成预算作分母。

三种方法仍然逐词元裁剪。第 11 章把同一条回答的所有比值合成一个，再决定是否裁剪。

**延伸阅读**

[DAPO](https://arxiv.org/abs/2503.14476) · [Dr. GRPO](https://arxiv.org/abs/2503.20783) · [Qwen2.5-32B recipe](https://github.com/verl-project/verl-recipe/blob/main/dapo/run_dapo_qwen2.5_32b.sh) · [算法索引](../../../ALGORITHMS.md)

---

[上一章: 09](ch09_grpo.md) · [教程目录](../README.md) · [下一章: 11](ch11_gspo.md)
