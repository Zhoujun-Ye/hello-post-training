# Hello Post-Training · 中文教程

[课程首页](../../README.md) · [English Tutorial](../en/README.md) · [5 分钟上手](../../README.md#run-tests)

**跟着一条回答走完训练过程。** 先找出哪个动作拿到了奖励，再写出损失、让模型调用工具，最后关掉搜索，看它能否独立解出新题。

[强化学习基础](#foundations) · [大模型后训练](#post-training) · [Agentic RL](#agents) · [递归自我改进](#rsi) · [附录 A](#appendix) · [符号速查](#notation)

<a name="roadmap"></a>

<img src="../../assets/figures/fig00_curriculum_map.svg" width="100%" alt="Hello Post-Training Curriculum Roadmap">

## 选一个起点

| 路线 | 阅读章节 | 动手练习 | 学完试着回答 |
| :--- | :--- | :--- | :--- |
| **路线 A · 系统学习** | [01–29](#foundations) + [附录 A](#appendix) | 1–38 | 从奖励到梯度，一次更新经过哪些步骤？ |
| **路线 B · 面试与 RLVR** | [03](#guide-3)、05、[07–12](#guide-7) | 12、15、20 | 同一批 token，KL、组内基线和裁剪各改变什么？ |
| **路线 C · Agentic RL** | [09](#guide-9)、[18–26](#agents) | 31–37 | 一次工具交互的功劳如何分给各步动作？ |

章号与题号独立，例如第 03 章对应第 1 至 4 题。**复用**表示换个问题看同一份实现，不必重写。

> [!TIP]
> **每章这样学。** 先猜表中问题的答案，用两行数据手算，再动手写练习。在仓库根目录运行 `POSTTRAINLAB_TARGET=exercises bash run-test 1`，把 1 换成题号。结果不符，先读[测试用例](../../tests/)，再看[参考解答](../../reference/)。

<a name="foundations"></a>

## I · 强化学习基础

[演示 01 · 基线](../../examples/01_baseline_variance.py) · 固定梯度期望，比较不同基线下的方差。

| 章节 | 带着问题读 | 配套练习 |
| :--- | :--- | :--- |
| [01 强化学习基本概念](part1-foundations/ch01_fundamentals.md) | 奖励相同，回报为何会不同？ | 阅读 |
| [02 贝尔曼方程](part1-foundations/ch02_bellman.md) | 终止状态还需要自举吗？ | 阅读 |
| <a name="guide-3"></a>[03 策略梯度与基线](part1-foundations/ch03_policy_gradient_baselines.md) | 减去基线为什么不改变期望？ | [1](../../exercises/01_returns.py) · [2](../../exercises/02_response_log_probs.py) · [3](../../exercises/03_reinforce.py) · [4](../../exercises/04_reinforce_step.py) |
| [04 价值函数、TD 与 Actor-Critic](part1-foundations/ch04_value_td_actor_critic.md) | TD 误差的哪一项来自估计？ | [复用 5](../../exercises/05_gae.py) |
| [05 多步回报与 GAE](part1-foundations/ch05_nstep_gae.md) | 何时 GAE 退化为回报减基线？ | [5](../../exercises/05_gae.py) |

<a name="post-training"></a>

## II · 大模型后训练

[演示 02 · 裁剪](../../examples/02_rlvr_compare.py) · 跟踪两个异常 token 在不同目标下的梯度。

| 章节 | 带着问题读 | 配套练习 |
| :--- | :--- | :--- |
| [06 中期训练、SFT 与评估](part2-post-training/ch06_sft_midtraining.md) | 提示要参与注意力还是损失？ | [6](../../exercises/06_masked_sft.py) · [7](../../exercises/07_sft_step.py) · [8](../../exercises/08_post_training_metrics.py) |
| <a name="guide-7"></a>[07 PPO 与 KL 正则化](part2-post-training/ch07_ppo.md) | 裁剪和 KL 分别参照哪份策略？ | [9](../../exercises/09_ppo.py) · [10](../../exercises/10_kl_estimators.py) · [11](../../exercises/11_ppo_step.py) · [12](../../exercises/12_kl_gradients.py) |
| [08 直接偏好优化（DPO）](part2-post-training/ch08_dpo.md) | 偏好对的顺序颠倒会怎样？ | [13](../../exercises/13_dpo.py) · [14](../../exercises/14_dpo_step.py) |
| <a name="guide-9"></a>[09 GRPO 与组内基线](part2-post-training/ch09_grpo.md) | 同组全对时还剩什么梯度？ | [15](../../exercises/15_grpo.py) · [16](../../exercises/16_grpo_step.py) · [17](../../exercises/17_rloo_step.py) · [18](../../exercises/18_reinforce_pp_step.py) · [19](../../exercises/19_group_sampling.py) |
| [10 DAPO 与 Dr. GRPO](part2-post-training/ch10_dapo_drgrpo.md) | 把回答长度翻倍，分母怎么变？ | [20](../../exercises/20_rlvr_variants.py) · [21](../../exercises/21_dapo_step.py) · [22](../../exercises/22_dr_grpo_step.py) |
| [11 GSPO 与截断重要性采样](part2-post-training/ch11_gspo.md) | 单词元比率尖峰会被平均掉吗？ | [复用 20](../../exercises/20_rlvr_variants.py) · [23](../../exercises/23_gspo_step.py) · [复用 29](../../exercises/29_rollout_correction.py) |
| [12 CISPO](part2-post-training/ch12_cispo.md) | 裁剪了权重，为什么还有梯度？ | [复用 20](../../exercises/20_rlvr_variants.py) · [24](../../exercises/24_cispo_step.py) |
| [13 On-Policy 蒸馏（OPD）](part2-post-training/ch13_opd.md) | 学生走错一步后，教师在哪个前缀打分？ | [25](../../exercises/25_distillation.py) · [26](../../exercises/26_opd_step.py) |
| [14 多教师蒸馏（MOPD）](part2-post-training/ch14_mopd.md) | 平均概率和平均对数概率等价吗？ | [复用 25](../../exercises/25_distillation.py) |
| [15 数据筛选与课程学习](part2-post-training/ch15_data_curriculum.md) | 全败的题该丢弃还是保留？ | [复用 19](../../exercises/19_group_sampling.py) |
| [16 奖励设计与验证器](part2-post-training/ch16_rewards_verifiers.md) | 通过率更高就意味着误报更少吗？ | [27](../../exercises/27_reward_model.py) · [28](../../exercises/28_reward_model_step.py) |
| [17 Rollout 引擎与异步 RL](part2-post-training/ch17_rl_systems_infra.md) | 相同权重为何会给出不同的 log-prob？ | [29](../../exercises/29_rollout_correction.py) · [30](../../exercises/30_off_policy.py) |

<a name="agents"></a>

## III · Agentic RL

[演示 03 · 观测掩码](../../examples/03_agentic_mask_effect.py) · 让工具输出留在上下文里，但不参与损失。

| 章节 | 带着问题读 | 配套练习 |
| :--- | :--- | :--- |
| [18 POMDP 与观测掩码](part3-agentic-rl/ch18_agentic_pomdp.md) | 工具报错属于谁的动作？ | [31](../../exercises/31_agentic_rollout.py) |
| [19 环境与可验证任务](part3-agentic-rl/ch19_agentic_environments.md) | 检查器能发现哪些失败？ | [32](../../exercises/32_agentic_step.py) |
| [20 自博弈与世界模型](part3-agentic-rl/ch20_agentic_selfplay_worldmodels.md) | 模拟器和真实环境在哪一步分歧？ | 阅读 |
| [21 冷启动与错误恢复](part3-agentic-rl/ch21_agentic_coldstart.md) | 没有成功轨迹时，能回放什么？ | [33](../../exercises/33_agentic_replay.py) |
| [22 多轮策略优化](part3-agentic-rl/ch22_agentic_mt_grpo.md) | 等权的轮次会给每个词相同权重吗？ | [34](../../exercises/34_agentic_objectives.py) · [35](../../exercises/35_agentic_diagnostics.py) |
| [23 步骤级信用分配](part3-agentic-rl/ch23_agentic_tree_gigpo.md) | 同一状态的两条分支该和谁比？ | [36](../../exercises/36_agentic_credit.py) |
| [24 轮次级价值估计](part3-agentic-rl/ch24_agentic_vapo_vineppo.md) | 截断一轮时用哪个价值自举？ | [37](../../exercises/37_agentic_values.py) |
| [25 稀有成功轨迹回放](part3-agentic-rl/ch25_agentic_replay_hybrid.md) | 旧的成功样本还代表当前策略吗？ | [复用 33](../../exercises/33_agentic_replay.py) |
| [26 上下文管理与推理时扩展](part3-agentic-rl/ch26_agentic_context_scaling.md) | 多试一次还是保留更多历史？ | 阅读 |

<a name="rsi"></a>

## IV · 递归自我改进

[演示 04 · 搜索与蒸馏](../../examples/04_search_distill_loop.py) · 对照训练覆盖率与留出集无搜索 Pass@1。

| 章节 | 带着问题读 | 配套练习 |
| :--- | :--- | :--- |
| [27 外循环策略迭代](part4-rsi/ch27_rsi_rl_foundations.md) | 怎样设计等成本的冻结对照？ | [复用 38](../../exercises/38_search_distill.py) |
| [28 搜索、蒸馏与自我演化](part4-rsi/ch28_rsi_search_distill_evolution.md) | 通过三次的题该占多少权重？ | [38](../../exercises/38_search_distill.py) |
| [29 模型坍塌与独立评估](part4-rsi/ch29_rsi_grounding_limits.md) | 训练覆盖率上升，学生就学会了吗？ | [复用 38](../../exercises/38_search_distill.py) |

<a name="appendix"></a>

## 附录 A · 目标与梯度

拿同一对 logits 检验三种目标。先比数值，再比梯度。

| 章节 | 带着问题读 | 配套练习 |
| :--- | :--- | :--- |
| [附录 A 目标函数、梯度与 KL](appendix/appendix_a_theoretical_synthesis.md) | 哪一次 detach 改变了 KL 梯度？ | [复用 12](../../exercises/12_kl_gradients.py) |

<a name="notation"></a>

## 符号速查

| 符号 | 含义 |
| :--- | :--- |
| $\mathcal{S}, \mathcal{A}, \mathcal{O}$ | 状态、动作和观测空间 |
| $\tau, H$ | 轨迹与时间范围 |
| $\pi_{\theta}, \pi_{\theta_{\mathrm{old}}}$ | 当前策略与更新前的策略快照 |
| $\pi_{\beta}, \pi_{\mathrm{ref}}$ | 生成样本的行为策略与 KL 正则化的参考策略 |
| $G_t, \delta_t$ | 从时刻 t 开始的回报与单步 TD 误差 |
| $V^\pi(s), Q^\pi(s,a)$ | 状态价值与动作价值 |
| $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$ | 相对于状态基线的优势 |
| $r_t(\theta)$ | PPO 中当前策略与旧策略对同一动作的概率比 |
| $D_{\mathrm{KL}}(p \parallel q)$ | 从 p 到 q 的 KL 散度，期望按 p 计算 |
| $\mathrm{sg}[x]$ | 保留数值，阻断梯度，对应 PyTorch 的 `x.detach()` |
| $m_{i,t}$ | 动作掩码，零表示不计入策略损失，仍可保留上下文 |
| $G, L_i$ | 组内每题采样数与第 i 条回答的有效动作词元数 |

**遇到新损失函数时**，先标出采样策略，圈出有效位置，写下归约分母，再标出所有冻结项。即使损失值一致，也要比过梯度再判断更新是否相同。

**致谢与延伸阅读** · 感谢 [Datawhale `hello-agents`](https://github.com/datawhalechina/hello-agents)《从零开始构建智能体》对本教程的启发。读到第 18 章时，不妨亲手搭一个工具调用循环，再回来标出哪些 token 应该参与训练。

[运行四个演示](../../examples/README.md) · [论文与代码](../../ALGORITHMS.md) · [回到全景图](#roadmap)
