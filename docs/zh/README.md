# Hello Post-Training · 中文教材

[课程首页](../../README.md) · [English](../en/README.md) · [快速开始](../../README.md#run-tests) · [论文与实现](../../ALGORITHMS.md)

全书从折扣回报与策略梯度估计出发，讨论语言模型如何从示范、偏好与可验证奖励中学习，再将策略优化扩展到多轮交互和递归自我改进。

[强化学习基础](#foundations) · [大模型后训练](#post-training) · [Agentic RL](#agents) · [递归自我改进](#rsi) · [附录 A](#appendix) · [符号表](#notation)

<a name="roadmap"></a>

## 阅读路线

<img src="../../assets/figures/fig00_curriculum_map.svg" width="100%" alt="Hello Post-Training Curriculum Roadmap">

| 路线 | 章节 | 重点练习 |
| :--- | :--- | :--- |
| 系统学习 | [01–29](#foundations) 和 [附录 A](#appendix) | 1–38 |
| RLVR 专题 | [03](#guide-3)、[05](#guide-5)、[07–12](#guide-7) | 12、15、20 |
| Agentic RL 专题 | [09](#guide-9)、[18–26](#agents) | 31–37 |

章号与练习编号相互独立。例如，第 03 章对应练习 1–4。在仓库根目录运行 `POSTTRAINLAB_TARGET=exercises bash run-test 1` 可检查第 1 题的实现。[测试用例](../../tests/)和[参考解答](../../reference/)按相同题号排列。

<a name="foundations"></a>

## I · 强化学习基础

[示例 01](../../examples/01_baseline_variance.py) 在同一策略下比较不同基线对梯度估计方差的影响。

| 章节 | 阅读重点 | 配套练习 |
| :--- | :--- | :--- |
| [01 强化学习基本概念](part1-foundations/ch01_fundamentals.md) | 即时奖励、折扣回报与轨迹分布 | 阅读 |
| [02 贝尔曼方程](part1-foundations/ch02_bellman.md) | 价值递推与终止条件 | 阅读 |
| <a name="guide-3"></a>[03 策略梯度与基线](part1-foundations/ch03_policy_gradient_baselines.md) | 策略梯度估计的期望与方差 | <a name="exercise-1"></a>[1](../../exercises/01_returns.py) · <a name="exercise-2"></a>[2](../../exercises/02_response_log_probs.py) · <a name="exercise-3"></a>[3](../../exercises/03_reinforce.py) · <a name="exercise-4"></a>[4](../../exercises/04_reinforce_step.py) |
| [04 价值函数、TD 与 Actor-Critic](part1-foundations/ch04_value_td_actor_critic.md) | TD 目标中的自举项与策略更新 | [参见 5](#exercise-5) |
| <a name="guide-5"></a>[05 多步回报与 GAE](part1-foundations/ch05_nstep_gae.md) | 多步估计的偏差与方差 | <a name="exercise-5"></a>[5](../../exercises/05_gae.py) |

<a name="post-training"></a>

## II · 大模型后训练

[示例 02](../../examples/02_rlvr_compare.py) 比较不同长度归一化与比率裁剪规则下的逐 token 梯度。

| 章节 | 阅读重点 | 配套练习 |
| :--- | :--- | :--- |
| [06 中期训练、SFT 与评估](part2-post-training/ch06_sft_midtraining.md) | 提示与回答的损失掩码、Pass@k 与 Maj@k | <a name="exercise-6"></a>[6](../../exercises/06_masked_sft.py) · <a name="exercise-7"></a>[7](../../exercises/07_sft_step.py) · <a name="exercise-8"></a>[8](../../exercises/08_post_training_metrics.py) |
| <a name="guide-7"></a>[07 PPO 与 KL 正则化](part2-post-training/ch07_ppo.md) | 旧策略的概率比与参考策略的 KL 惩罚 | <a name="exercise-9"></a>[9](../../exercises/09_ppo.py) · <a name="exercise-10"></a>[10](../../exercises/10_kl_estimators.py) · <a name="exercise-11"></a>[11](../../exercises/11_ppo_step.py) · <a name="exercise-12"></a>[12](../../exercises/12_kl_gradients.py) |
| [08 直接偏好优化（DPO）](part2-post-training/ch08_dpo.md) | 偏好对的对数概率差与参考策略校正 | <a name="exercise-13"></a>[13](../../exercises/13_dpo.py) · <a name="exercise-14"></a>[14](../../exercises/14_dpo_step.py) |
| <a name="guide-9"></a>[09 GRPO 与组内基线](part2-post-training/ch09_grpo.md) | 组内标准化、留一基线与零方差组 | <a name="exercise-15"></a>[15](../../exercises/15_grpo.py) · <a name="exercise-16"></a>[16](../../exercises/16_grpo_step.py) · <a name="exercise-17"></a>[17](../../exercises/17_rloo_step.py) · <a name="exercise-18"></a>[18](../../exercises/18_reinforce_pp_step.py) · <a name="exercise-19"></a>[19](../../exercises/19_group_sampling.py) |
| [10 DAPO 与 Dr. GRPO](part2-post-training/ch10_dapo_drgrpo.md) | 动态采样、非对称裁剪与固定长度分母 | <a name="exercise-20"></a>[20](../../exercises/20_rlvr_variants.py) · <a name="exercise-21"></a>[21](../../exercises/21_dapo_step.py) · <a name="exercise-22"></a>[22](../../exercises/22_dr_grpo_step.py) |
| [11 GSPO 与截断重要性采样](part2-post-training/ch11_gspo.md) | 序列级概率比与采样分布校正 | [参见 20](#exercise-20) · <a name="exercise-23"></a>[23](../../exercises/23_gspo_step.py) · [参见 29](#exercise-29) |
| [12 CISPO](part2-post-training/ch12_cispo.md) | 截断重要性权重与对数概率的梯度 | [参见 20](#exercise-20) · <a name="exercise-24"></a>[24](../../exercises/24_cispo_step.py) |
| [13 On-Policy 蒸馏（OPD）](part2-post-training/ch13_opd.md) | 学生采样前缀上的教师反馈 | <a name="exercise-25"></a>[25](../../exercises/25_distillation.py) · <a name="exercise-26"></a>[26](../../exercises/26_opd_step.py) |
| [14 多教师蒸馏（MOPD）](part2-post-training/ch14_mopd.md) | 教师路由与分布聚合 | [参见 25](#exercise-25) |
| [15 数据筛选与课程学习](part2-post-training/ch15_data_curriculum.md) | 采样难度与组内奖励差异 | [参见 19](#exercise-19) |
| [16 奖励设计与验证器](part2-post-training/ch16_rewards_verifiers.md) | 奖励模型偏差与验证器误报 | <a name="exercise-27"></a>[27](../../exercises/27_reward_model.py) · <a name="exercise-28"></a>[28](../../exercises/28_reward_model_step.py) |
| [17.1 RL Infra（上）：显存与 Rollout 引擎](part2-post-training/ch17_rl_systems_infra.md) | 显存预算、前缀复用、长尾推理与序列打包 | |
| [17.2 RL Infra（中）：分布式并行与异步 RL](part2-post-training/ch17b_rl_parallel_async.md) | 五种并行方式、权重重排、队列反压与版本滞后 | |
| [17.3 RL Infra（下）：训推不一致与沙箱](part2-post-training/ch17c_rl_mismatch_sandboxes.md) | 离策略校正、TIS 加权 PPO 与沙箱故障归因 | <a name="exercise-29"></a>[29](../../exercises/29_rollout_correction.py) · <a name="exercise-30"></a>[30](../../exercises/30_off_policy.py) |

<a name="agents"></a>

## III · Agentic RL

[示例 03](../../examples/03_agentic_mask_effect.py) 将工具输出保留在上下文中，并从策略损失中排除。

| 章节 | 阅读重点 | 配套练习 |
| :--- | :--- | :--- |
| [18 POMDP 与观测掩码](part3-agentic-rl/ch18_agentic_pomdp.md) | 动作与观测的区分、上下文与损失掩码 | <a name="exercise-31"></a>[31](../../exercises/31_agentic_rollout.py) |
| [19 环境与可验证任务](part3-agentic-rl/ch19_agentic_environments.md) | 环境反馈、成功判定与异常处理 | <a name="exercise-32"></a>[32](../../exercises/32_agentic_step.py) |
| [20 自博弈与世界模型](part3-agentic-rl/ch20_agentic_selfplay_worldmodels.md) | 模拟环境与真实环境的转移差异 | 阅读 |
| [21 冷启动与错误恢复](part3-agentic-rl/ch21_agentic_coldstart.md) | 首次成功轨迹的收集与筛选 | <a name="exercise-33"></a>[33](../../exercises/33_agentic_replay.py) |
| [22 多轮策略优化](part3-agentic-rl/ch22_agentic_mt_grpo.md) | 按 token、轮次和任务分配损失权重 | <a name="exercise-34"></a>[34](../../exercises/34_agentic_objectives.py) · <a name="exercise-35"></a>[35](../../exercises/35_agentic_diagnostics.py) |
| [23 步骤级信用分配](part3-agentic-rl/ch23_agentic_tree_gigpo.md) | Tree-GRPO 的树内比较与 GiGPO 的同状态比较 | <a name="exercise-36"></a>[36](../../exercises/36_agentic_credit.py) |
| [24 轮次级价值估计](part3-agentic-rl/ch24_agentic_vapo_vineppo.md) | 截断时的价值自举与分支采样估计 | <a name="exercise-37"></a>[37](../../exercises/37_agentic_values.py) |
| [25 稀有成功轨迹回放](part3-agentic-rl/ch25_agentic_replay_hybrid.md) | 回放数据与当前策略的分布差异 | [参见 33](#exercise-33) |
| [26 上下文管理与推理时扩展](part3-agentic-rl/ch26_agentic_context_scaling.md) | 历史压缩与推理预算分配 | 阅读 |

<a name="rsi"></a>

## IV · 递归自我改进

[示例 04](../../examples/04_search_distill_loop.py) 对照训练时的搜索覆盖率和蒸馏后不使用搜索的留出集 Pass@1。

| 章节 | 阅读重点 | 配套练习 |
| :--- | :--- | :--- |
| [27 外循环策略迭代](part4-rsi/ch27_rsi_rl_foundations.md) | 候选生成、策略更新与等成本对照 | [参见 38](#exercise-38) |
| [28 搜索、蒸馏与自我演化](part4-rsi/ch28_rsi_search_distill_evolution.md) | 验证通过的样本筛选与提示权重 | <a name="exercise-38"></a>[38](../../exercises/38_search_distill.py) |
| [29 模型坍塌与独立评估](part4-rsi/ch29_rsi_grounding_limits.md) | 训练覆盖率与留出集无搜索评估 | [参见 38](#exercise-38) |

<a name="appendix"></a>

## 附录 A · 理论回顾

| 章节 | 阅读重点 | 配套练习 |
| :--- | :--- | :--- |
| [目标函数、梯度与 KL](appendix/appendix_a_theoretical_synthesis.md) | KL 估计量的数值、梯度与停止梯度操作 | [参见 12](#exercise-12) |

<a name="notation"></a>

## 符号表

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

## 致谢

感谢 [Datawhale `hello-agents`](https://github.com/datawhalechina/hello-agents)（《从零开始构建智能体》）的作者与贡献者。Hello Post-Training 的命名，以及将原理讲解与编程实践结合的开源教材形式，都受到这部作品的启发。
