<div align="center">

**简体中文** · [English](README_EN.md)

<img src="assets/hello-post-training.svg" width="100%" alt="Hello Post-Training">

**动手学大模型后训练：从策略梯度到 Agentic RL**

[![GitHub Stars](https://img.shields.io/github/stars/Zhoujun-Ye/hello-post-training?style=flat&label=Stars&color=16796A)](https://github.com/Zhoujun-Ye/hello-post-training/stargazers)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-365A87)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CPU-Only](https://img.shields.io/badge/CPU--Only-16796A)
![31 Chapters + Appendix](https://img.shields.io/badge/31_Chapters_%2B_Appendix-365A87)
![38 Exercises](https://img.shields.io/badge/38_Exercises-365A87)
![Bilingual ZH/EN](https://img.shields.io/badge/Bilingual-ZH%2FEN-365A87)

[在线阅读](docs/zh/README.md) · [算法总览](#algorithms) · [快速开始](#run-tests) · [课程目录](#curriculum) · [论文与实现](ALGORITHMS.md)

</div>

Hello Post-Training 是一部中英双语教材，配套的 PyTorch 实验全部在 CPU 上运行。课程从强化学习基础讲起，依次介绍大模型后训练（SFT、PPO、DPO、GRPO、DAPO、GSPO、CISPO、OPD）、Agentic RL（POMDP、观测掩码、Tree-GRPO、GiGPO、VAPO）和递归自我改进。全书共 31 章及附录 A，含 15 幅原创矢量图，配有 38 道可运行的编程练习和 212 项单元测试。

<a name="tracks"></a>

## 课程全景

<img src="assets/figures/fig00_curriculum_map.svg" width="100%" alt="Hello Post-Training Curriculum Roadmap">

| 学习路线 | 章节 | 重点练习 | 主题 |
| :--- | :--- | :--- | :--- |
| 系统学习 | [01–29](#ch-1) 和 [附录 A](#ch-a) | 1–38 | 从策略梯度推导到训练与评估 |
| RLVR 专题 | [03](#ch-3)、[05](#ch-5)、[07–12](#ch-7) | 12、15、20 | 组内基线、比率裁剪与长度偏差 |
| Agentic RL 专题 | [09](#ch-9)、[18–26](#ch-18) | 31–37 | 观测掩码、多轮信用分配与价值估计 |

## 图解预览

<table>
  <tr>
    <td width="50%" align="center">
      <a href="assets/figures/fig05_ppo_clipping_kl.svg"><img src="assets/figures/fig05_ppo_clipping_kl.svg" width="100%" alt="优势正负决定裁剪方向"></a><br>
      <a href="#ch-7">第 07 章 · PPO 单侧裁剪与参考 KL</a>
    </td>
    <td width="50%" align="center">
      <a href="assets/figures/fig07_grpo_group_advantage.svg"><img src="assets/figures/fig07_grpo_group_advantage.svg" width="100%" alt="同组优势与长短回答的逐词权重"></a><br>
      <a href="#ch-9">第 09 章 · GRPO 组内优势与长度偏差</a>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="assets/figures/fig11_agentic_pomdp_mask.svg"><img src="assets/figures/fig11_agentic_pomdp_mask.svg" width="100%" alt="动作参与损失，观测只作上下文"></a><br>
      <a href="#ch-18">第 18 章 · Agentic POMDP 与观测掩码</a>
    </td>
    <td width="50%" align="center">
      <a href="assets/figures/fig13_rsi_search_distill.svg"><img src="assets/figures/fig13_rsi_search_distill.svg" width="100%" alt="搜索、验证和蒸馏后的独立评测"></a><br>
      <a href="#ch-28">第 28 章 · 搜索、验证与蒸馏闭环</a>
    </td>
  </tr>
</table>

<a name="algorithms"></a>

## 算法总览

下表比较练习中的实现。旧策略指更新前用于采样的策略，同一提示下采样的多条回答构成一组。

| 算法 | Critic | 样本来源 | 监督信号或优势 | 裁剪与归一化 | 章节 |
| :--- | :---: | :--- | :--- | :--- | :---: |
| SFT | 否 | 离线示范 | 目标 token | 不裁剪；有效 token 平均 | [06](#ch-6) |
| PPO | 是 | 旧策略 | 价值估计与 GAE | 逐 token 裁剪；有效 token 平均 | [07](#ch-7) |
| DPO | 否 | 离线偏好对 | 相对参考策略的偏好差 | 不裁剪；句内求和，按对平均 | [08](#ch-8) |
| GRPO | 否 | 旧策略分组采样 | 组内标准化奖励 | 逐 token 裁剪；句内平均，回答等权 | [09](#ch-9) |
| RLOO | 否 | 同策略分组采样 | 奖励减去其余回答的均值 | 不裁剪；句内求和，按回答平均 | [09](#ch-9) |
| REINFORCE++ | 否 | 旧策略 | 加入 KL 惩罚后全局标准化的回报 | 逐 token 裁剪；句内平均，回答等权 | [09](#ch-9) |
| DAPO | 否 | 旧策略采样、筛组与补采 | 修正奖励后做组内标准化 | 非对称裁剪；按保留的有效 token 平均 | [10](#ch-10) |
| Dr. GRPO | 否 | 旧策略分组采样 | 奖励减去组均值 | 逐 token 裁剪；除以回答数 × 长度上限 | [10](#ch-10) |
| GSPO | 否 | 旧策略分组采样 | 组内标准化奖励 | 裁剪句内概率比的几何均值；回答等权 | [11](#ch-11) |
| CISPO | 否 | 旧策略分组采样 | 各 token 共享回答优势 | 截顶并冻结权重；有效 token 平均 | [12](#ch-12) |
| OPD | 否 | 学生策略 | 教师对数概率减去学生采样时的对数概率 | 不裁剪；有效 token 平均 | [13](#ch-13) |
| Tree-GRPO / GiGPO | 否 | 搜索树 / 多条轨迹 | 树内与同提示下的轨迹得分 / 轨迹与同状态动作得分 | 分组标准化；仅计算优势 | [23](#ch-23) |

<a name="run-tests"></a>

## 快速开始

用 [uv](https://docs.astral.sh/uv/) 创建本地环境，运行第 1 题的参考解答测试。练习不需要下载模型权重或数据集。

```bash
git clone https://github.com/Zhoujun-Ye/hello-post-training.git
cd hello-post-training
uv sync --python 3.11
POSTTRAINLAB_TARGET=reference bash run-test 1
```

1. 阅读[练习 1](#ex-1) 中的函数说明，在 `exercises/01_returns.py` 中实现 `discounted_returns`。
2. 运行 `POSTTRAINLAB_TARGET=exercises bash run-test 1`，检查自己的实现。
3. 对照[测试用例](tests/test_01_returns.py)和[参考解答](reference/01_returns.py)核对折扣回报。后续练习只需替换命令末尾的题号。

<details>
<summary>独立作业目录与全量测试</summary>

在仓库根目录创建 Git 忽略的 `personal/` 目录，之后在其中完成练习：

```bash
test -e personal || cp -R exercises personal
POSTTRAINLAB_TARGET=personal bash run-test 1
```

省略题号即可运行所选目录的全部测试。默认目标是 `exercises/`，未实现的函数会抛出 `NotImplementedError`。

```bash
POSTTRAINLAB_TARGET=personal bash run-test
POSTTRAINLAB_TARGET=reference bash run-test
```

</details>

### 配套示例

[示例](examples/README.md)默认使用参考解答。例如，运行 `.venv/bin/python examples/01_baseline_variance.py` 可比较不同基线下的梯度估计。

| 示例 | 比较内容 | 练习 |
| :--- | :--- | :--- |
| [01 基线与方差](examples/01_baseline_variance.py) | 不同基线下的梯度均值与方差 | 3 |
| [02 长度与裁剪](examples/02_rlvr_compare.py) | 回答长度和裁剪方式对逐 token 梯度的影响 | 15、20 |
| [03 观测掩码](examples/03_agentic_mask_effect.py) | 排除工具输出后，按 token 和按轮次分配的损失权重 | 31、34、35 |
| [04 搜索与蒸馏](examples/04_search_distill_loop.py) | 训练集搜索覆盖率与留出集无搜索 Pass@1 | 38 |

<a name="curriculum"></a>

## 课程目录

[强化学习基础](#foundations) · [大模型后训练](#post-training) · [Agentic RL](#agentic-rl) · [递归自我改进](#rsi) · [附录 A](#appendix)

<a name="foundations"></a>

### I · 强化学习基础

| 章节 | 核心内容 | PyTorch 练习 | 配套资料 |
| :--- | :--- | :--- | :--- |
| <a name="ch-1"></a>[01 强化学习基本概念](docs/zh/part1-foundations/ch01_fundamentals.md) | MDP 建模、轨迹概率分解、折扣回报、价值函数与优势 | 阅读 | |
| <a name="ch-2"></a>[02 贝尔曼方程](docs/zh/part1-foundations/ch02_bellman.md) | 贝尔曼期望与最优方程、压缩映射与不动点收敛 | 阅读 | |
| <a name="ch-3"></a>[03 策略梯度与基线](docs/zh/part1-foundations/ch03_policy_gradient_baselines.md) | 对数导数技巧、Reward-to-Go、无偏基线与最优方差缩减 | <a name="ex-1"></a>[1. 折扣回报](exercises/01_returns.py) | [测试](tests/test_01_returns.py) · [解答](reference/01_returns.py) |
|  | | <a name="ex-2"></a>[2. 回答的逐 token 对数概率](exercises/02_response_log_probs.py) | [测试](tests/test_02_response_log_probs.py) · [解答](reference/02_response_log_probs.py) |
|  | | <a name="ex-3"></a>[3. REINFORCE 与基线](exercises/03_reinforce.py) | [测试](tests/test_03_reinforce.py) · [解答](reference/03_reinforce.py) |
|  | | <a name="ex-4"></a>[4. REINFORCE 训练步](exercises/04_reinforce_step.py) | [测试](tests/test_04_reinforce_step.py) · [解答](reference/04_reinforce_step.py) |
| <a name="ch-4"></a>[04 价值函数、TD 与 Actor-Critic](docs/zh/part1-foundations/ch04_value_td_actor_critic.md) | 时序差分自举、TD 误差与 Actor-Critic 架构 | 参见[练习 5](#ex-5) | |
| <a name="ch-5"></a>[05 多步回报与 GAE](docs/zh/part1-foundations/ch05_nstep_gae.md) | 多步回报、偏差—方差权衡与广义优势估计递推 | <a name="ex-5"></a>[5. 广义优势估计（GAE）](exercises/05_gae.py) | [测试](tests/test_05_gae.py) · [解答](reference/05_gae.py) |

<a name="post-training"></a>

### II · 大模型后训练

| 章节 | 核心内容 | PyTorch 练习 | 配套资料 |
| :--- | :--- | :--- | :--- |
| <a name="ch-6"></a>[06 中期训练、SFT 与评估](docs/zh/part2-post-training/ch06_sft_midtraining.md) | 因果位移、响应掩码交叉熵、梯度累积与 Pass@k / Maj@k | <a name="ex-6"></a>[6. 带掩码的 SFT 损失](exercises/06_masked_sft.py) | [测试](tests/test_06_masked_sft.py) · [解答](reference/06_masked_sft.py) |
|  | | <a name="ex-7"></a>[7. SFT 训练步](exercises/07_sft_step.py) | [测试](tests/test_07_sft_step.py) · [解答](reference/07_sft_step.py) |
|  | | <a name="ex-8"></a>[8. Pass@k 与 Maj@k](exercises/08_post_training_metrics.py) | [测试](tests/test_08_post_training_metrics.py) · [解答](reference/08_post_training_metrics.py) |
| <a name="ch-7"></a>[07 PPO 与 KL 正则化](docs/zh/part2-post-training/ch07_ppo.md) | 重要性采样、单侧裁剪目标、价值裁剪与 k1/k2/k3 KL 估计器 | <a name="ex-9"></a>[9. PPO 裁剪与熵](exercises/09_ppo.py) | [测试](tests/test_09_ppo.py) · [解答](reference/09_ppo.py) |
|  | | <a name="ex-10"></a>[10. KL 估计与逐 token 奖励](exercises/10_kl_estimators.py) | [测试](tests/test_10_kl_estimators.py) · [解答](reference/10_kl_estimators.py) |
|  | | <a name="ex-11"></a>[11. PPO 训练步](exercises/11_ppo_step.py) | [测试](tests/test_11_ppo_step.py) · [解答](reference/11_ppo_step.py) |
|  | | <a name="ex-12"></a>[12. KL 的数值与梯度](exercises/12_kl_gradients.py) | [测试](tests/test_12_kl_gradients.py) · [解答](reference/12_kl_gradients.py) |
| <a name="ch-8"></a>[08 直接偏好优化（DPO）](docs/zh/part2-post-training/ch08_dpo.md) | Bradley-Terry 偏好模型、配分函数消去与隐式奖励边际损失 | <a name="ex-13"></a>[13. DPO 损失](exercises/13_dpo.py) | [测试](tests/test_13_dpo.py) · [解答](reference/13_dpo.py) |
|  | | <a name="ex-14"></a>[14. DPO 训练步](exercises/14_dpo_step.py) | [测试](tests/test_14_dpo_step.py) · [解答](reference/14_dpo_step.py) |
| <a name="ch-9"></a>[09 GRPO 与组内基线](docs/zh/part2-post-training/ch09_grpo.md) | 组内相对优势、长度偏差、RLOO 留一基线与 REINFORCE++ | <a name="ex-15"></a>[15. 组内优势估计](exercises/15_grpo.py) | [测试](tests/test_15_grpo.py) · [解答](reference/15_grpo.py) |
|  | | <a name="ex-16"></a>[16. GRPO 训练步](exercises/16_grpo_step.py) | [测试](tests/test_16_grpo_step.py) · [解答](reference/16_grpo_step.py) |
|  | | <a name="ex-17"></a>[17. RLOO 训练步](exercises/17_rloo_step.py) | [测试](tests/test_17_rloo_step.py) · [解答](reference/17_rloo_step.py) |
|  | | <a name="ex-18"></a>[18. REINFORCE++ 训练步](exercises/18_reinforce_pp_step.py) | [测试](tests/test_18_reinforce_pp_step.py) · [解答](reference/18_reinforce_pp_step.py) |
|  | | <a name="ex-19"></a>[19. 分组采样](exercises/19_group_sampling.py) | [测试](tests/test_19_group_sampling.py) · [解答](reference/19_group_sampling.py) |
| <a name="ch-10"></a>[10 DAPO 与 Dr. GRPO](docs/zh/part2-post-training/ch10_dapo_drgrpo.md) | Clip-Higher 非对称裁剪、token 级归约、动态采样与去长度偏差 | <a name="ex-20"></a>[20. RLVR 目标函数变体](exercises/20_rlvr_variants.py) | [测试](tests/test_20_rlvr_variants.py) · [解答](reference/20_rlvr_variants.py) |
|  | | <a name="ex-21"></a>[21. DAPO 训练步](exercises/21_dapo_step.py) | [测试](tests/test_21_dapo_step.py) · [解答](reference/21_dapo_step.py) |
|  | | <a name="ex-22"></a>[22. Dr. GRPO 训练步](exercises/22_dr_grpo_step.py) | [测试](tests/test_22_dr_grpo_step.py) · [解答](reference/22_dr_grpo_step.py) |
| <a name="ch-11"></a>[11 GSPO 与截断重要性采样](docs/zh/part2-post-training/ch11_gspo.md)<br>另见[练习 20](#ex-20)、[练习 29](#ex-29) | 序列级几何平均概率比、方差抑制与截断重要性权重 | <a name="ex-23"></a>[23. GSPO 训练步](exercises/23_gspo_step.py) | [测试](tests/test_23_gspo_step.py) · [解答](reference/23_gspo_step.py) |
| <a name="ch-12"></a>[12 CISPO](docs/zh/part2-post-training/ch12_cispo.md)<br>另见[练习 20](#ex-20) | 冻结截断重要性权重，避免越界 token 梯度完全归零 | <a name="ex-24"></a>[24. CISPO 训练步](exercises/24_cispo_step.py) | [测试](tests/test_24_cispo_step.py) · [解答](reference/24_cispo_step.py) |
| <a name="ch-13"></a>[13 On-Policy 蒸馏（OPD）](docs/zh/part2-post-training/ch13_opd.md) | 学生在线采样前缀、局部反向 KL 信用与序列级蒸馏梯度 | <a name="ex-25"></a>[25. 蒸馏与信用分配](exercises/25_distillation.py) | [测试](tests/test_25_distillation.py) · [解答](reference/25_distillation.py) |
|  | | <a name="ex-26"></a>[26. OPD 训练步](exercises/26_opd_step.py) | [测试](tests/test_26_opd_step.py) · [解答](reference/26_opd_step.py) |
| <a name="ch-14"></a>[14 多教师蒸馏（MOPD）](docs/zh/part2-post-training/ch14_mopd.md) | 专家路由、概率混合与对数概率混合的散度差异 | 参见[练习 25](#ex-25) | |
| <a name="ch-15"></a>[15 数据筛选与课程学习](docs/zh/part2-post-training/ch15_data_curriculum.md) | 混合组概率、全对/全错样本过滤与难度课程调度 | 参见[练习 19](#ex-19) | |
| <a name="ch-16"></a>[16 奖励设计与验证器](docs/zh/part2-post-training/ch16_rewards_verifiers.md) | 奖励模型训练、Goodhart 过优化与规则验证器误报审计 | <a name="ex-27"></a>[27. 奖励模型与偏差](exercises/27_reward_model.py) | [测试](tests/test_27_reward_model.py) · [解答](reference/27_reward_model.py) |
|  | | <a name="ex-28"></a>[28. 奖励模型训练步](exercises/28_reward_model_step.py) | [测试](tests/test_28_reward_model_step.py) · [解答](reference/28_reward_model_step.py) |
| <a name="ch-17"></a><a name="ch-17-1"></a>[17.1 RL Infra（上）：显存与 Rollout 引擎](docs/zh/part2-post-training/ch17_rl_systems_infra.md) | 显存预算、前缀复用、长尾推理与序列打包 | | |
| <a name="ch-17-2"></a>[17.2 RL Infra（中）：分布式并行与异步 RL](docs/zh/part2-post-training/ch17b_rl_parallel_async.md) | 五种并行方式、权重重排、队列反压与版本滞后 | | |
| <a name="ch-17-3"></a>[17.3 RL Infra（下）：训推不一致与沙箱](docs/zh/part2-post-training/ch17c_rl_mismatch_sandboxes.md) | 离策略校正、TIS 加权 PPO 与沙箱故障归因 | <a name="ex-29"></a>[29. 截断重要性采样](exercises/29_rollout_correction.py) | [测试](tests/test_29_rollout_correction.py) · [解答](reference/29_rollout_correction.py) |
|  | | <a name="ex-30"></a>[30. 策略滞后与校正](exercises/30_off_policy.py) | [测试](tests/test_30_off_policy.py) · [解答](reference/30_off_policy.py) |

<a name="agentic-rl"></a>

### III · Agentic RL

| 章节 | 核心内容 | PyTorch 练习 | 配套资料 |
| :--- | :--- | :--- | :--- |
| <a name="ch-18"></a>[18 POMDP 与观测掩码](docs/zh/part3-agentic-rl/ch18_agentic_pomdp.md) | 隐状态信念更新、轨迹分解与动作/观测 token 掩码 | <a name="ex-31"></a>[31. 多轮采样与动作掩码](exercises/31_agentic_rollout.py) | [测试](tests/test_31_agentic_rollout.py) · [解答](reference/31_agentic_rollout.py) |
| <a name="ch-19"></a>[19 环境与可验证任务](docs/zh/part3-agentic-rl/ch19_agentic_environments.md) | 沙箱隔离、终止与截断边界、多轮动作片段回报反传 | <a name="ex-32"></a>[32. 多轮 REINFORCE](exercises/32_agentic_step.py) | [测试](tests/test_32_agentic_step.py) · [解答](reference/32_agentic_step.py) |
| <a name="ch-20"></a>[20 自博弈与世界模型](docs/zh/part3-agentic-rl/ch20_agentic_selfplay_worldmodels.md) | 命题—求解非对称自博弈与 Dyna 风格环境模拟器 | 阅读 | |
| <a name="ch-21"></a>[21 冷启动与错误恢复](docs/zh/part3-agentic-rl/ch21_agentic_coldstart.md) | 拒绝采样微调（RFT）、错误恢复轨迹筛选与成功回放 | <a name="ex-33"></a>[33. RFT 与成功轨迹回放](exercises/33_agentic_replay.py) | [测试](tests/test_33_agentic_replay.py) · [解答](reference/33_agentic_replay.py) |
| <a name="ch-22"></a>[22 多轮策略优化](docs/zh/part3-agentic-rl/ch22_agentic_mt_grpo.md) | 环境故障剔除、轮次折扣、按词与按轮任务权重诊断 | <a name="ex-34"></a>[34. 多轮优化目标](exercises/34_agentic_objectives.py) | [测试](tests/test_34_agentic_objectives.py) · [解答](reference/34_agentic_objectives.py) |
|  | | <a name="ex-35"></a>[35. 长度偏差与任务权重](exercises/35_agentic_diagnostics.py) | [测试](tests/test_35_agentic_diagnostics.py) · [解答](reference/35_agentic_diagnostics.py) |
| <a name="ch-23"></a>[23 步骤级信用分配](docs/zh/part3-agentic-rl/ch23_agentic_tree_gigpo.md) | 共享前缀树搜索（Tree-GRPO）与锚点状态分组（GiGPO） | <a name="ex-36"></a>[36. Tree-GRPO 与 GiGPO](exercises/36_agentic_credit.py) | [测试](tests/test_36_agentic_credit.py) · [解答](reference/36_agentic_credit.py) |
| <a name="ch-24"></a>[24 轮次级价值估计](docs/zh/part3-agentic-rl/ch24_agentic_vapo_vineppo.md) | 解耦 $\lambda$ 的轮次级 GAE（VAPO）与蒙特卡洛分支估值（VinePPO） | <a name="ex-37"></a>[37. 轮次级 GAE 与分支价值](exercises/37_agentic_values.py) | [测试](tests/test_37_agentic_values.py) · [解答](reference/37_agentic_values.py) |
| <a name="ch-25"></a>[25 稀有成功轨迹回放](docs/zh/part3-agentic-rl/ch25_agentic_replay_hybrid.md) | 在线 RL 与离线成功轨迹混合训练、分布偏移与回放比例 | 参见[练习 33](#ex-33) | |
| <a name="ch-26"></a>[26 上下文管理与推理时扩展](docs/zh/part3-agentic-rl/ch26_agentic_context_scaling.md) | 记忆压缩充分性、深度与广度预算分配及选择器瓶颈 | 阅读 | |

<a name="rsi"></a>

### IV · 递归自我改进

| 章节 | 核心内容 | PyTorch 练习 | 配套资料 |
| :--- | :--- | :--- | :--- |
| <a name="ch-27"></a>[27 外循环策略迭代](docs/zh/part4-rsi/ch27_rsi_rl_foundations.md) | 搜索改进算子、蒸馏投影与等算力冻结对照组设计 | 参见[练习 38](#ex-38) | |
| <a name="ch-28"></a>[28 搜索、蒸馏与自我演化](docs/zh/part4-rsi/ch28_rsi_search_distill_evolution.md) | 验证过滤 SFT 权重、搜索增益上界与迭代蒸馏闭环 | <a name="ex-38"></a>[38. 搜索、验证与蒸馏](exercises/38_search_distill.py) | [测试](tests/test_38_search_distill.py) · [解答](reference/38_search_distill.py) |
| <a name="ch-29"></a>[29 模型坍塌与独立评估](docs/zh/part4-rsi/ch29_rsi_grounding_limits.md) | 尾部遗忘、代理奖励 Goodhart 漂移与无搜索留出集检验 | 参见[练习 38](#ex-38) | |

<a name="appendix"></a>

### 附录 A · 理论回顾

| 章节 | 核心内容 | PyTorch 练习 | 配套资料 |
| :--- | :--- | :--- | :--- |
| <a name="ch-a"></a>[目标函数、梯度与 KL](docs/zh/appendix/appendix_a_theoretical_synthesis.md) | 全书目标函数统一梯度框架、KL 估计器数值与梯度对偶 | 参见[练习 12](#ex-12) | |

## 仓库结构

```text
docs/          中文与英文教材（zh/、en/）
exercises/     PyTorch 练习与共享采样工具
reference/     参考解答
examples/      四个 CPU 示例
tests/         逐题单元测试与仓库契约检查
run-test       单题与全量测试入口
ALGORITHMS.md  论文公式与实现对照
```

## 参考与致谢

感谢 [Datawhale `hello-agents`](https://github.com/datawhalechina/hello-agents)（《从零开始构建智能体》）的作者与贡献者。Hello Post-Training 的命名，以及将原理讲解与编程实践结合的开源教材形式，都受到这部作品的启发。

[论文与实现](ALGORITHMS.md)按练习编号列出原始公式、实现约定和教学中采用的简化。主要参考资料包括：

- **强化学习基础** · Sutton & Barto, [*Reinforcement Learning: An Introduction*](https://mitpress.mit.edu/9780262039246/reinforcement-learning/) · [OpenAI Spinning Up](https://github.com/openai/spinningup)
- **对齐与偏好学习** · [InstructGPT](https://arxiv.org/abs/2203.02155) · [PPO](https://arxiv.org/abs/1707.06347) · [DPO](https://arxiv.org/abs/2305.18290)
- **组内比较与裁剪** · [DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300) · [DAPO](https://arxiv.org/abs/2503.14476) · [GSPO](https://arxiv.org/abs/2507.18071) · [MiniMax-M1 (CISPO)](https://arxiv.org/abs/2506.13585)
- **智能体与信用分配** · [ReAct](https://arxiv.org/abs/2210.03629) · [Tree-GRPO](https://arxiv.org/abs/2509.21240) · [GiGPO](https://arxiv.org/abs/2505.10978)

<details>
<summary>引用 Hello Post-Training（BibTeX）</summary>

```bibtex
@misc{ye2026helloposttraining,
  author       = {Ye, ZhouJun},
  title        = {{Hello Post-Training}},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/Zhoujun-Ye/hello-post-training}
}
```

</details>
