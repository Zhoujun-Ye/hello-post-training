**简体中文** · [English](../../en/part2-post-training/ch17_rl_systems_infra.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 17 章 · 后训练系统：Rollout Engine、Async RL 与沙箱

> [!NOTE]
> **核心问题**：同一个 token 怎么会有三个概率？哪一个才是采样时的概率？
>
> **学习目标**：估算 KV 和训练显存，追踪队列延迟，分别处理策略滞后与引擎偏差。
>
> **先修与练习**：第 7、11、12、16 章；练习 29、30。
>
> **预计用时**：约 50 分钟。

## 1. 为什么需要它？一个真实场景

上一章的程序终于跑完测试。它由第 40 版策略生成，等到被训练器取走，模型已经到了第 43 版。你怀疑队列太长，于是把生成和训练都切回第 40 版，只重放同一个前缀。

同一份权重，采样时记录的 token 概率是 0.10，训练时重算却是 0.15。此时还没有更新，差异从哪来？要回答这个问题，需要跟着一条轨迹走完系统，分清**哪一版参数、哪一个引擎、哪一种采样分布**。

先别删掉这条记录。它恰好能帮我们做一次对照实验：固定引擎换参数，再固定参数换引擎。

## 2. 一图看懂与直觉推导

![图 10：生成端把动作、行为 log-prob 和版本写入队列，学习端异步发布新权重](../../../assets/figures/fig10_async_rollout_arch.svg)

图上方有两条方向相反的路径。顺着队列走，传的是数据；沿回程箭头走，传的是权重。图里的版本差 $\Delta$ 下文记作 $\tau$。下方是截断重要性权重的一般示意，练习 29、30 要先把总比率拆成两段，不能照图直接截断总比率。

| 记录 | 引擎与版本 | 概率 | 在练习中保存为 |
|---|---|---:|---|
| 实际抽到动作时 | 推理端，旧版本 | 0.10 | `rollout` |
| 按生成快照重算 | 训练端，旧版本 | 0.15 | `old` |
| 学习时再重算 | 训练端，当前版本 | 0.18 | `new` |

表里列的是概率，代码里存的是它们的对数。只换版本，比率为 $0.18/0.15=1.2$；只换引擎，比率为 $0.15/0.10=1.5$。把两段相乘得到 $1.2\cdot1.5=1.8$，正好等于首尾之比。

再跟着这个动作走一遍，找出三个数分别在哪一步产生。

1. 推理引擎（如 vLLM 或 SGLang）与沙箱交互，按版本 $k-\tau$ 自回归采样，记录动作、实际行为 log-prob 和版本。工具观察进入下一步上下文，但不是策略动作。
2. 验证器或 RM 给轨迹评分。测试执行可能卡在 CPU、磁盘或远程调用上。
3. 训练端整段前向，按需计算参考 log-prob、生成快照的训练端 log-prob 和评论家 $V_\phi(h_t)$，再估计优势。
4. 在动作位置计算策略和适用的价值损失，反传、跨卡同步梯度、用 AdamW 更新至 $k+1$，再把新权重送回推理端。

假设四条轨迹长度为 100、100、100、1700。平均为 500，但等速同步解码要等 1700 步，最后 1600 步只剩一条。优化平均长度未必解决尾部等待。

## 3. 核心数学与算法拆解

### 先算显存，再选并发

Decode 每步每条只生成一个 token，小批量下近似矩阵向量乘，反复从 HBM 读取权重与 KV，常受带宽限制。增加活跃批量能摊薄权重读取成本。Prefill 和训练能并行处理整段，用大矩阵乘提高计算利用率，代价是激活和训练状态占用显存。

对 L 层、H 个 KV 头、头维度 d、长度 S、并发 B、每元素 b 字节，键和值各一份：

```math
M_{\mathrm{KV}}=2LHdSBb.
```

从一个位置开始算：一个位置、一个头需要 $2d$ 个元素，一层就要 $2Hd$ 个，再乘层数、每条的长度、并发条数和字节数。这里暂按各条等长且不共享前缀来算。

用 GQA 的 KV 头数而非查询头数。取 $L=32,H=8,d=128,S=8192,b=2$，一条就要 1 GiB，32 条要 32 GiB，尚未计权重或共享前缀。长度翻倍，固定缓存预算下并发约减半。

混合精度 AdamW 每个参数的 BF16 权重与梯度各 2 字节，FP32 主权重和一、二阶矩各 4 字节。设参数量 $\Phi$，数据并行数 N：

```math
M_{\mathrm{train}}=(2+2+4+4+4)\Phi+M_{\mathrm{act}}.
```

不分片时每个参数要 16 字节静态空间。以 ZeRO-1 为例，权重加梯度的 4 字节每卡保留，另外 12 字节由 N 张卡平摊。

| 分片方式 | 每卡静态字节 |
|---|---|
| ZeRO-1 | $4\Phi+12\Phi/N$ |
| ZeRO-2 | $2\Phi+14\Phi/N$ |
| ZeRO-3 / FSDP | $16\Phi/N$ |

依次分片优化器状态、再加梯度、再加参数。表中不含激活与临时通信缓冲区，不能直接当峰值。

### 如何填满推理与训练流水线

教材给出的典型 rollout 耗时占比为 60% 到 85%。先按阶段实测，再选优化手段：

- **Continuous batching** 在每个解码步补入新请求。**Chunked prefill** 将长提示切块穿插解码，避免单次预填充阻塞整批。
- **PagedAttention** 用块表把连续逻辑位置映射到不连续显存页，减少预分配碎片，分叉时写时复制。**RadixAttention** 用前缀树复用 KV，同一 GRPO 组的提示只需预填充一次，多轮历史也能复用。

回到那四条轨迹，固定四个槽位一直等到最后，有用的解码槽位占比仅为 $2000/(4\cdot1700)\approx29.4\%$。若有排队请求，连续批处理能从第 101 步起复用三个空槽。它改善的是槽位利用率，并不会把那条 1700 步的回答变短。

训练端的五个并行维度解决不同问题：

| 维度 | 切分与代价 |
|---|---|
| DP / FSDP | 不同数据；逐层 AllGather 参数，ReduceScatter 梯度 |
| TP | 按行列拆线性层，层内 AllReduce，适合高速互联 |
| PP | 按层分 P 段，M 个微批次，简单均衡调度的气泡比例 $(P-1)/(P-1+M)$ |
| CP | 每卡保留 $S/N_{\mathrm{CP}}$ 个位置，环传 KV 与注意力计算重叠 |
| EP | 分布 MoE 专家，All-to-All 派发 token |

将变长轨迹打包可少算 padding，但要用分块对角因果掩码隔离轨迹。激活检查点用反向时重算前向来换显存。

### 从同步切换到 Async RL

**共置**让同一批 GPU 轮流生成和训练。生成前把优化器状态与梯度卸载到 CPU，训练前释放 KV 池。训练分片和推理 TP 布局可能不同，需收集、重排并融合 QKV 或 MLP 权重，及时释放中间缓冲，避免额外整模副本。

**分离部署**用队列重叠生成与学习，每步或每 K 步通过 NCCL/RDMA 广播权重。让 $R_{\mathrm{gen}}\approx R_{\mathrm{train}}$，两边用相同的 token 吞吐口径。生产太慢，学习端等数据；生产太快，队列里的样本越来越旧。

下面是三个进程各自的伪代码片段。队列积压时也可以提前给生产端施加反压，省得生成一批注定要丢弃的样本。

```python
# Producer
queue.put(trace.with_action_metadata(versions, behavior_log_probs))

# Learner
trace = queue.get()
if max_lag(trace, current_version) <= lag_limit:
    replay_and_update(trace)
    if sync_due():
        publish_weights()
else:
    reject_stale(trace)
    signal_backpressure()

# Worker at a synchronization point
pause_generation()
load_published_weights()
resume_with_new_version()
```

### 一个比率，两种偏差

同一前缀和动作，记 $n=\pi^{\mathrm{train}}_ {\theta_k}$， $o=\pi^{\mathrm{train}}_ {\theta_{k-\tau}}$， $b=\pi^{\mathrm{infer}}_ {\theta_{k-\tau}}$ 为对应的已选动作概率。乘除同一个正数 o：

```math
\rho=\frac{n}{b}=\underbrace{\frac{n}{o}}_{\text{policy lag}}\underbrace{\frac{o}{b}}_{\text{engine mismatch}},
\qquad
\log\rho=(\log n-\log o)+(\log o-\log b).
```

开头的例子若当前概率变为 0.18，Off-Policy Lag 对应 1.2，引擎偏差为 1.5，合计 1.8。同步时第一项比率回到 1，但第二项不一定。

### 分两步裁剪

Truncated Importance Sampling（TIS）只对引擎修正设上限 c。令 $r=n/o$， $\bar{r}=\min(1+\epsilon,\max(1-\epsilon,r))$，动作掩码为 m：

```math
w=\mathrm{sg}(\min(c,o/b)),\qquad
\mathcal{L}=-\frac{\sum_{i,t}m_{it}w_{it}\min(r_{it}A_{it},\bar{r}_{it}A_{it})}{\sum_{i,t}m_{it}}.
```

从内往外读。先用 PPO 的最小值处理滞后比率，优势的符号决定取哪条分支。再乘不参与求导的引擎修正权重。最后只对有效动作取平均。这一步的分母与第 12 章相同，但冻结的比率不同。

例如 $c=1.3,\epsilon=0.1,A=1$，增益为 $1.3\times1.1=1.43$，直接裁总比率只得 1.1。截断用偏差换方差控制，不能把整条旧轨迹变成新策略样本。

## 4. 工程实战与常见踩坑

把延迟和概率偏差放到同一份日志里。若队列长度增加、版本差扩大，而同快照的引擎比率稳定，优先查吞吐与同步频率。若清空队列后 1.5 仍在，继续加快同步没有用。

> [!WARNING]
> 即使 $\tau=0$，Training-Inference Mismatch 仍可能来自浮点归约顺序、FP8/INT8 权重或 KV 量化、批次变化触发的 MoE 路由切换，以及 top-k 或 top-p 截断后重新归一化。记录实际采样分布的 log-prob。被截掉的动作没有采样支持，重加权无法凭空恢复。

> [!NOTE]
> 用 $\tau_{\max}$ 限制陈旧度。若长轨迹中途换权重，整条只记最后一个版本会掩盖早期动作的滞后。按动作或分段保留来源，并分别监控两部分 log 比率。

> [!TIP]
> 不可信代码应在隔离容器或微虚拟机内运行，限制 CPU、内存、文件系统、网络和时长。用写时复制快照分叉环境。工具等待期间保留或卸载 KV，释放解码槽给其他轨迹。CPU 测试与 GPU 评审分池排队，按各自延迟扩容。

## 5. 动手实现与互动自测

- 主练习 [29_rollout_correction.py](../../../exercises/29_rollout_correction.py) · [测试](../../../tests/test_29_rollout_correction.py) · [参考实现](../../../reference/29_rollout_correction.py)
- 主练习 [30_off_policy.py](../../../exercises/30_off_policy.py) · [测试](../../../tests/test_30_off_policy.py) · [参考实现](../../../reference/30_off_policy.py)

### 练习 29 与 30a、30b：拆分与校正

三组输入 `new, old, rollout` 是 `[B,T]` 的已选 log-prob，不是概率。布尔 `mask` 同形。

- `token_tis_weights`：只用 `old - rollout` 取指数，只设正上界，不设下界、不拒绝，屏蔽位置为零，结果脱图。
- `log_ratio_parts`：返回 `new - old.detach()` 和脱图的 `old - rollout`，无效处均清零，检查两项之和。
- `corrected_ppo_loss`：只裁滞后比率，乘冻结的 TIS 权重，除以有效动作数而非权重和。只让 `new` 求导，全空返回可导零。

忽略掩码外的 NaN。大对数差可在取指数前先截到 $\log c$，避免上溢。有效位上，两段的和应等于 `new - rollout`。优势也为 `[B,T]`，`cap` 和 `clip_eps` 都是正标量。

### 练习 30c：让记录贯穿一次更新

30c `off_policy_step` 先由 engine 采样并记录 `rollout`，训练模型更新前无梯度重算 `old`，之后每轮只重算 `new`。用 29 的上截断比率校正引擎偏差，PPO 只裁剪 `new/old` 对应的概率比。首轮 PPO 比率可以是 1，而校正权重仍不为 1。

1. 必传左填充的 `prompt_ids`、布尔 `attention_mask`（均为 `[B,P]`）与 `max_new_tokens`（T）。拒绝空行或中间有缺口的提示。T、`epochs`（默认 2）、`cap`（默认 2）或 `clip_eps`（默认 0.2）非正时，在采样前抛出 `ValueError`。
2. 独立的 engine 必须用缓存生成。在 `no_grad` 下先 `prefill`，之后用 `decode` 传入最新词元和完整前缀掩码；行数减少时先按局部索引 `select_cache`。温度为 1，用指定 generator 按原顺序仅采样活跃行，全部结束即停。保留首个 EOS 0，之后补零至 T 且掩码为假。只调一次 `verify(ids, mask)`，把有限的 `[B]` 分数广播到有效动作。actor 不用缓存，以拼接的提示和回答掩码重放。冻结 `rollout` 和 `old`，不重采样；每轮清梯度、重算 `new` 并用 `corrected_ppo_loss` 更新一次。
3. 返回脱图字典：`ids`、`mask`、`rollout`、`old`、`advantages` 为 `[B,T]`，`losses` 为 `[epochs]`。

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 29
POSTTRAINLAB_TARGET=exercises bash run-test 30
```

### 自测

1. 队列清空后两个 log 比率哪个仍可能不为零？怎样隔离原因？

<details>
<summary>查看答案</summary>

同步后 $n=o$，但 $\log o-\log b$ 仍可能非零。固定前缀、动作和快照，先对齐温度与截断后的归一化，再逐项对齐精度、缓存和批次。每次只改变一个因素，比较实际采样 log-prob。

</details>

2. 为什么继续增加生成卡数可能让训练拿到更旧的数据？

<details>
<summary>查看答案</summary>

如果生产速度已经超过消费速度，增加生成卡只会加快积压。轨迹等待时学习器仍在更新，出队时版本差更大。可用有界队列、反压和版本差上限控制。

</details>

## 6. 本章小结与延伸阅读

- 解码先算 KV 容量和长尾，训练还要算优化器状态、激活与通信。
- 异步队列要同时保存动作、真实行为 log-prob 和版本。
- PPO 裁策略滞后比率，TIS 限制同快照的引擎修正权重。

到这里，程序、测试输出和下一次修改都能装进同一条轨迹了。可测试报错是谁“说”的？进入第三部分，第 18 章用 POMDP 和观察掩码区分智能体的动作与环境的回答。

**延伸阅读**

[算法索引](../../../ALGORITHMS.md)

---

[上一章: 16](ch16_rewards_verifiers.md) · [教程目录](../README.md) · [下一章: 18](../part3-agentic-rl/ch18_agentic_pomdp.md)
