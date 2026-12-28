<div align="center">

**简体中文** · [English](README_EN.md)

<img src="assets/hello-post-training.svg" width="100%" alt="Hello Post-Training">

### 在 CPU 上，从零写出大模型后训练算法

[![GitHub Stars](https://img.shields.io/github/stars/Zhoujun-Ye/hello-post-training?style=flat&color=16796A)](https://github.com/Zhoujun-Ye/hello-post-training/stargazers)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![Bilingual ZH/EN](https://img.shields.io/badge/Bilingual-ZH%2FEN-365A87)
![29 Chapters + Appendix](https://img.shields.io/badge/29_Chapters-%2B_Appendix-365A87)
![15 SVG Figures](https://img.shields.io/badge/15_SVG_Figures-365A87)
![38 Exercises](https://img.shields.io/badge/38_Exercises-16796A)
![212 CPU Tests](https://img.shields.io/badge/212_CPU_Tests-16796A)

**[5 分钟上手](#run-tests)** · **[在线阅读](docs/zh/README.md)** · [4 个演示](#demos) · [12 种算法](#algorithms) · [面试与排错](#debug) · [学习路线](#tracks) · [课程目录](#curriculum)

</div>

**同样答对一道题，为什么短回答里每个 token 的梯度是长回答的 8 倍？** [看实测结果](#demos)，再从奖励一路追到 `backward()`。会用张量和自动求导就能开始，不用下载模型权重或数据集。

## 为什么做 Hello Post-Training？

| 学习方式 | 从公式到梯度 |
| :--- | :--- |
| **只看论文与教材** | 公式写清了目标，但 `.detach()` 放在哪？掩码对齐哪个 token？哪个分母决定梯度大小？ |
| **直接读大型训练框架** | 在 verl、OpenRLHF、TRL 里找约 20 行的算法核心，容易先绕进数万行工程代码、分布式调度和多卡配置。 |
| **Hello Post-Training** | 用纯 PyTorch 在 CPU 上从零实现。**29 章双语教程**和 **15 张原创 SVG 图解**讲直觉，**38 道练习**配 **212 项测试**，连梯度的精确值也能核对。参考解答本地实测不到 1 秒（仅计测试执行）。 |

<a name="demos"></a>

## 四个让人恍然大悟的对比演示

**演示 02 · 长度和裁剪各改变了什么？** 同一道题，短答（2 个 token）和长答（16 个 token）各有一对一错。先比较两个正确回答的逐 token 梯度，再把长答中两个 token 的概率比分别调到 1.30 和 1.80。以下是实测输出节选：

```bash
.venv/bin/python examples/02_rlvr_compare.py
```

```text
优势与每词梯度 / Advantage and |dL/d log p| at r=1
Method       A(right)  A(wrong)     Short      Long   Short/Long
GRPO           +1.000    -1.000    0.12500   0.01562        8.0x
RLOO           +0.667    -0.667    0.16667   0.16667        1.0x
Dr. GRPO       +0.500    -0.500    0.00781   0.00781        1.0x
只有 GRPO 按回答长度取平均。 / Only GRPO here divides by response length.

长正确回答 / Long correct answer   sequence ratio=1.055
裁剪后每词梯度 / Token gradient magnitude after clipping
Method          Upper     r=1.30    r=1.80
PPO/GRPO         1.20    0.00000   0.00000
DAPO             1.40    0.03611   0.00000
GSPO (seq)       1.20    0.01648   0.01648
CISPO            1.40    0.03611   0.03889
```

**先看分母，再看裁剪对象。** [GRPO](#ch-9) 按各自的回答长度取平均，短答每个 token 的梯度因此放大到长答的 8 倍。看最右列的 `1.80`：[DAPO](#ch-10) 已超过上限，[GSPO](#ch-11) 看的是整句的 `1.055`，[CISPO](#ch-12) 则只截断并冻结权重，梯度仍能沿 `log p` 回传。

[四个演示](examples/README.md)默认使用参考解答，[配置好环境](#run-tests)就能运行。

| 演示 | 核心问题 | 回到原理 |
| :--- | :--- | :--- |
| [01 · 基线](examples/01_baseline_variance.py) | 不改变梯度期望，能把方差降到零吗？ | [策略梯度](#ch-3) |
| [02 · 裁剪](examples/02_rlvr_compare.py) | token 比率达到 1.80，哪些算法还保留梯度？ | [RLVR 变体](#ch-10) |
| [03 · 工具调用](examples/03_agentic_mask_effect.py) | 把工具返回值也计入损失，会发生什么？ | [动作掩码](#ch-18) |
| [04 · 蒸馏](examples/04_search_distill_loop.py) | 为什么训练覆盖率越高，留出集 Pass@1 反而越低？ | [验证器审计](#ch-29) |

> **先猜一道题：** 模型回答了两道题，每题答两次。第一题得了 9 分和 9 分，第二题得了 0 分和 2 分。在 GRPO 中，哪个回答的组内优势最大？

<details>
<summary><b>揭晓答案，看看第 15 题是怎么测的</b></summary>

**拿 2 分的回答。** GRPO 在同一道题的回答之间做比较。两个 9 分都等于组内均值，优势都是 0。另一组均值是 1，只有 2 分的回答高于均值。

[第 15 题的测试](tests/test_15_grpo.py) 特意把分母里的 `std_eps` 设为 `0.25`。按总体标准差计算，`[0, 2]` 得到 `[-0.8, 0.8]`，`[9, 9]` 得到 `[0, 0]`。试着写出 [`group_advantages`](exercises/15_grpo.py)，再想一想：如果两个 9 分都换成 0 分，结果会变吗？

</details>

## 翻开教材看四张图

点击图片放大，点击图下的问题跳到对应章节和练习。

<table>
  <tr>
    <td width="50%" align="center">
      <a href="assets/figures/fig05_ppo_clipping_kl.svg"><img src="assets/figures/fig05_ppo_clipping_kl.svg" width="100%" alt="优势正负决定裁剪方向"></a><br>
      <a href="#ch-7"><b>07 · PPO</b> 哪一侧的梯度归零？</a>
    </td>
    <td width="50%" align="center">
      <a href="assets/figures/fig07_grpo_group_advantage.svg"><img src="assets/figures/fig07_grpo_group_advantage.svg" width="100%" alt="同组优势与长短回答的逐词权重"></a><br>
      <a href="#ch-9"><b>09 · GRPO</b> 短答为何每个词权重更大？</a>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="assets/figures/fig11_agentic_pomdp_mask.svg"><img src="assets/figures/fig11_agentic_pomdp_mask.svg" width="100%" alt="动作参与损失，观测只作上下文"></a><br>
      <a href="#ch-18"><b>18 · Agentic RL</b> 工具输出要读，但要学吗？</a>
    </td>
    <td width="50%" align="center">
      <a href="assets/figures/fig13_rsi_search_distill.svg"><img src="assets/figures/fig13_rsi_search_distill.svg" width="100%" alt="搜索、验证和蒸馏后的独立评测"></a><br>
      <a href="#ch-28"><b>28 · RSI</b> 多试几次，能教会学生吗？</a>
    </td>
  </tr>
</table>

<a name="run-tests"></a>

## 5 分钟上手

用 [uv](https://docs.astral.sh/uv/) 在项目目录创建 Python 3.11 环境并安装 PyTorch 2.7.1：

```bash
git clone https://github.com/Zhoujun-Ye/hello-post-training.git
cd hello-post-training
uv sync --python 3.11
POSTTRAINLAB_TARGET=reference bash run-test 1
```

看到 `OK`，说明参考实现通过了测试。现在轮到你了：

1. 打开 [第 1 题](exercises/01_returns.py)，读完 `discounted_returns` 的说明，替换函数里的 `TODO`。
2. 运行 `POSTTRAINLAB_TARGET=exercises bash run-test 1` 检查自己的实现。没通过？先看[测试用例](tests/test_01_returns.py)，再对照[参考解答](reference/01_returns.py)。
3. 接着做 [第 2 题](exercises/02_response_log_probs.py)，算出回答中每个 token 的对数概率。把命令里的题号换成 `2` 即可。

训练题已按需导入 [Rollout 工具](exercises/_rollout.py)。直接调用 `generate` 采样、`score` 计算所选词元的对数概率、`replay` 获取模型原始输出。多轮分批更新时，定义损失分子和归一化分母，交给 `optimize` 累积梯度并更新参数。

<details>
<summary>怎样单独保存作业，或一次运行全部测试？</summary>

在仓库根目录执行一次 `test -e personal || cp -R exercises personal`。之后在 Git 忽略的 `personal/` 里答题，运行 `POSTTRAINLAB_TARGET=personal bash run-test 1` 检查。

省略题号即可跑完整套测试。例如 `POSTTRAINLAB_TARGET=reference bash run-test` 检查所有参考解答。默认的 `bash run-test` 检查 `exercises/`，尚未完成的题会报 `NotImplementedError`。

</details>

<a name="algorithms"></a>

## 一张表看懂 12 大主流后训练算法

下表对比本仓库的练习实现。**旧策略**指更新前负责采样的策略，**组**指同一提示下的多条回答。先看谁和谁比，再看损失除以什么。

| 算法 | 需要 Critic？ | Rollout 策略 | 信用分配 / 优势信号 | 裁剪与归一化 | 章节 |
| :--- | :---: | :--- | :--- | :--- | :---: |
| **SFT** | 否 | 离线示范 | 目标 token | 不裁剪；有效 token 均值 | [06](#ch-6) |
| **PPO** | 是 | 旧策略 | Critic + GAE | 逐 token 裁剪；有效 token 均值 | [07](#ch-7) |
| **DPO** | 否 | 离线偏好对 | 相对参考策略的偏好差 | 不裁剪；句内求和，按对平均 | [08](#ch-8) |
| **GRPO** | 否 | 旧策略分组 | 组内奖励标准化 | 逐 token 裁剪；逐答平均 | [09](#ch-9) |
| **RLOO** | 否 | 同策略分组 | 奖励减去其余回答均值 | 不裁剪；句内求和，按回答平均 | [09](#ch-9) |
| **REINFORCE++** | 否 | 旧策略 | 含 KL 惩罚的未来回报，全局标准化 | 逐 token 裁剪；逐答平均 | [09](#ch-9) |
| **DAPO** | 否 | 旧策略筛组补采 | 组内标准化修正后的奖励 | 非对称裁剪；保留的 token 均值 | [10](#ch-10) |
| **Dr. GRPO** | 否 | 旧策略分组 | 只减组均值 | 逐 token 裁剪；除以回答数 × 长度上限 | [10](#ch-10) |
| **GSPO** | 否 | 旧策略分组 | 组内奖励标准化 | 裁剪整句几何平均比率；回答等权 | [11](#ch-11) |
| **CISPO** | 否 | 旧策略分组 | 组内优势分给各 token | 权重截顶后冻结；有效 token 均值 | [12](#ch-12) |
| **OPD** | 否 | 学生在线采样 | 教师与学生在采样时的对数概率差 | 不裁剪；有效 token 均值 | [13](#ch-13) |
| **Tree-GRPO / GiGPO** | 否 | 树搜索 / 多条轨迹 | 树内与树间 / 整条轨迹与同状态动作 | 分组标准化；本题只算优势 | [23](#ch-23) |

<a name="debug"></a>

## 高频面试与排错速查

<details>
<summary><b>展开 6 个问题，直接跳到对应章节</b></summary>

1. [GRPO 的长度偏差从哪来？](#ch-10) 把分母换成 DAPO 的有效 token 数或 Dr. GRPO 的固定预算，长短回答的权重怎么变？
2. [KL 的 k1、k2、k3，数值估得准，梯度就一定对吗？](#ch-7) 固定样本再反传，哪部分梯度会丢失？
3. [CISPO 为什么超过裁剪上限还有梯度？](#ch-12) 把 `.detach()` 从权重移到 `log p` 会怎样？
4. [OPD 和离线蒸馏的区别是什么？](#ch-13) 学生走错一步后，教师还能在这个前缀上给反馈吗？
5. [工具输出为什么要从策略损失中屏蔽，却要保留在注意力里？](#ch-18) 把动作掩码当成注意力掩码，会让下一步看不到什么？
6. [训练覆盖率上升，留出集 Pass@1 反而下降，是 Goodhart 效应吗？](#ch-29) 如何用独立评测区分真正的进步和对验证器漏洞的利用？

</details>

<a name="tracks"></a>

## 学习全景图与推荐路线

<img src="assets/figures/fig00_curriculum_map.svg" width="100%" alt="Hello Post-Training Curriculum Roadmap">

| 路线 | 适合谁 | 章节 | 重点练习 | 预计用时 |
| :--- | :--- | :--- | :--- | :--- |
| **路线 A · 系统学习** | 会张量操作，刚入门 RL | [01–29](#ch-1) + [附录 A](#ch-a) | 1–38 | 35–50 小时 |
| **路线 B · RLVR 速通** | 准备面试、想对比损失函数 | [03](#ch-3)、[05](#ch-5)、[07–12](#ch-7) | 12、15、20 | 5–8 小时 |
| **路线 C · Agentic RL** | 正在做工具调用与多轮交互 | [09](#ch-9)、[18–26](#ch-18) | 31–37 | 8–12 小时 |

[教程导读](docs/zh/README.md)给每章都配了一道检查理解的问题。

<a name="curriculum"></a>

## 课程目录

[强化学习基础](#foundations) · [大模型后训练](#post-training) · [Agentic RL](#agentic-rl) · [递归自我改进](#rsi) · [附录 A](#appendix)

全部 29 章与附录 A 均提供中英双语 Markdown 教程，有编程任务的章节直连对应 PyTorch 练习。“复用”指同一题在不同章节中有不同的切入点。

<a name="foundations"></a>

### I · 强化学习基础

一条轨迹结束时才拿到奖励，之前的每个动作该分到多少？从折扣回报算起，再用基线降低策略梯度估计的方差。

| 章节 | 核心问题 | PyTorch 练习 | 对照 |
| :--- | :--- | :--- | :--- |
| <a name="ch-1"></a>[01 强化学习基本概念](docs/zh/part1-foundations/ch01_fundamentals.md) | 奖励和回报有何区别？ | 阅读 |  |
| <a name="ch-2"></a>[02 贝尔曼方程](docs/zh/part1-foundations/ch02_bellman.md) | 如何递推未来价值？ | 阅读 |  |
| <a name="ch-3"></a>[03 策略梯度与基线](docs/zh/part1-foundations/ch03_policy_gradient_baselines.md) | 基线为何能降方差？ | [1. 折扣回报](exercises/01_returns.py) | [测试](tests/test_01_returns.py) [解答](reference/01_returns.py) |
|  | | [2. 回答的逐 token 对数概率](exercises/02_response_log_probs.py) | [测试](tests/test_02_response_log_probs.py) [解答](reference/02_response_log_probs.py) |
|  | | [3. REINFORCE 与基线](exercises/03_reinforce.py) | [测试](tests/test_03_reinforce.py) [解答](reference/03_reinforce.py) |
|  | | [4. REINFORCE 训练步](exercises/04_reinforce_step.py) | [测试](tests/test_04_reinforce_step.py) [解答](reference/04_reinforce_step.py) |
| <a name="ch-4"></a>[04 价值函数、TD 与 Actor-Critic](docs/zh/part1-foundations/ch04_value_td_actor_critic.md) | TD 误差如何指导策略？ | [复用 5: 广义优势估计（GAE）](exercises/05_gae.py) | [测试](tests/test_05_gae.py) [解答](reference/05_gae.py) |
| <a name="ch-5"></a>[05 多步回报与 GAE](docs/zh/part1-foundations/ch05_nstep_gae.md) | 如何权衡偏差与方差？ | [5. 广义优势估计（GAE）](exercises/05_gae.py) | [测试](tests/test_05_gae.py) [解答](reference/05_gae.py) |

<a name="post-training"></a>

### II · 大模型后训练

给模型一条示范、一对偏好回答，或一组带分数的回答，训练目标分别怎么写？对照第 6、13、15 题，看看 SFT、DPO 和 GRPO 各自需要什么信号。

| 章节 | 核心问题 | PyTorch 练习 | 对照 |
| :--- | :--- | :--- | :--- |
| <a name="ch-6"></a>[06 中期训练、SFT 与评估](docs/zh/part2-post-training/ch06_sft_midtraining.md) | 哪些 token 计入损失？ | [6. 带掩码的 SFT 损失](exercises/06_masked_sft.py) | [测试](tests/test_06_masked_sft.py) [解答](reference/06_masked_sft.py) |
|  | | [7. SFT 训练步](exercises/07_sft_step.py) | [测试](tests/test_07_sft_step.py) [解答](reference/07_sft_step.py) |
|  | | [8. Pass@k 与 Maj@k](exercises/08_post_training_metrics.py) | [测试](tests/test_08_post_training_metrics.py) [解答](reference/08_post_training_metrics.py) |
| <a name="ch-7"></a>[07 PPO 与 KL 正则化](docs/zh/part2-post-training/ch07_ppo.md) | 裁剪和 KL 各约束什么？ | [9. PPO 裁剪与熵](exercises/09_ppo.py) | [测试](tests/test_09_ppo.py) [解答](reference/09_ppo.py) |
|  | | [10. KL 估计与逐 token 奖励](exercises/10_kl_estimators.py) | [测试](tests/test_10_kl_estimators.py) [解答](reference/10_kl_estimators.py) |
|  | | [11. PPO 训练步](exercises/11_ppo_step.py) | [测试](tests/test_11_ppo_step.py) [解答](reference/11_ppo_step.py) |
|  | | [12. KL 的数值与梯度](exercises/12_kl_gradients.py) | [测试](tests/test_12_kl_gradients.py) [解答](reference/12_kl_gradients.py) |
| <a name="ch-8"></a>[08 直接偏好优化（DPO）](docs/zh/part2-post-training/ch08_dpo.md) | 如何从偏好对学习？ | [13. DPO 损失](exercises/13_dpo.py) | [测试](tests/test_13_dpo.py) [解答](reference/13_dpo.py) |
|  | | [14. DPO 训练步](exercises/14_dpo_step.py) | [测试](tests/test_14_dpo_step.py) [解答](reference/14_dpo_step.py) |
| <a name="ch-9"></a>[09 GRPO 与组内基线](docs/zh/part2-post-training/ch09_grpo.md) | 同组同分时还有信号吗？ | [15. 组内优势估计](exercises/15_grpo.py) | [测试](tests/test_15_grpo.py) [解答](reference/15_grpo.py) |
|  | | [16. GRPO 训练步](exercises/16_grpo_step.py) | [测试](tests/test_16_grpo_step.py) [解答](reference/16_grpo_step.py) |
|  | | [17. RLOO 训练步](exercises/17_rloo_step.py) | [测试](tests/test_17_rloo_step.py) [解答](reference/17_rloo_step.py) |
|  | | [18. REINFORCE++ 训练步](exercises/18_reinforce_pp_step.py) | [测试](tests/test_18_reinforce_pp_step.py) [解答](reference/18_reinforce_pp_step.py) |
|  | | [19. 分组采样](exercises/19_group_sampling.py) | [测试](tests/test_19_group_sampling.py) [解答](reference/19_group_sampling.py) |
| <a name="ch-10"></a>[10 DAPO 与 Dr. GRPO](docs/zh/part2-post-training/ch10_dapo_drgrpo.md) | 长回答会被赋予更大权重吗？ | [20. RLVR 目标函数变体](exercises/20_rlvr_variants.py) | [测试](tests/test_20_rlvr_variants.py) [解答](reference/20_rlvr_variants.py) |
|  | | [21. DAPO 训练步](exercises/21_dapo_step.py) | [测试](tests/test_21_dapo_step.py) [解答](reference/21_dapo_step.py) |
|  | | [22. Dr. GRPO 训练步](exercises/22_dr_grpo_step.py) | [测试](tests/test_22_dr_grpo_step.py) [解答](reference/22_dr_grpo_step.py) |
| <a name="ch-11"></a>[11 GSPO 与截断重要性采样](docs/zh/part2-post-training/ch11_gspo.md) | 按序列还是按 token 算比率？ | [复用 20: RLVR 目标函数变体](exercises/20_rlvr_variants.py) | [测试](tests/test_20_rlvr_variants.py) [解答](reference/20_rlvr_variants.py) |
|  | | [23. GSPO 训练步](exercises/23_gspo_step.py) | [测试](tests/test_23_gspo_step.py) [解答](reference/23_gspo_step.py) |
|  | | [复用 29: 截断重要性采样](exercises/29_rollout_correction.py) | [测试](tests/test_29_rollout_correction.py) [解答](reference/29_rollout_correction.py) |
| <a name="ch-12"></a>[12 CISPO](docs/zh/part2-post-training/ch12_cispo.md) | 裁剪权重后梯度还在吗？ | [复用 20: RLVR 目标函数变体](exercises/20_rlvr_variants.py) | [测试](tests/test_20_rlvr_variants.py) [解答](reference/20_rlvr_variants.py) |
|  | | [24. CISPO 训练步](exercises/24_cispo_step.py) | [测试](tests/test_24_cispo_step.py) [解答](reference/24_cispo_step.py) |
| <a name="ch-13"></a>[13 On-Policy 蒸馏（OPD）](docs/zh/part2-post-training/ch13_opd.md) | 谁生成蒸馏用的回答？ | [25. 蒸馏与信用分配](exercises/25_distillation.py) | [测试](tests/test_25_distillation.py) [解答](reference/25_distillation.py) |
|  | | [26. OPD 训练步](exercises/26_opd_step.py) | [测试](tests/test_26_opd_step.py) [解答](reference/26_opd_step.py) |
| <a name="ch-14"></a>[14 多教师蒸馏（MOPD）](docs/zh/part2-post-training/ch14_mopd.md) | 教师意见不一怎么办？ | [复用 25: 蒸馏与信用分配](exercises/25_distillation.py) | [测试](tests/test_25_distillation.py) [解答](reference/25_distillation.py) |
| <a name="ch-15"></a>[15 数据筛选与课程学习](docs/zh/part2-post-training/ch15_data_curriculum.md) | 哪些题能提供组内差异？ | [复用 19: 分组采样](exercises/19_group_sampling.py) | [测试](tests/test_19_group_sampling.py) [解答](reference/19_group_sampling.py) |
| <a name="ch-16"></a>[16 奖励设计与验证器](docs/zh/part2-post-training/ch16_rewards_verifiers.md) | 高分是否意味着正确？ | [27. 奖励模型与偏差](exercises/27_reward_model.py) | [测试](tests/test_27_reward_model.py) [解答](reference/27_reward_model.py) |
|  | | [28. 奖励模型训练步](exercises/28_reward_model_step.py) | [测试](tests/test_28_reward_model_step.py) [解答](reference/28_reward_model_step.py) |
| <a name="ch-17"></a>[17 Rollout 引擎与异步 RL](docs/zh/part2-post-training/ch17_rl_systems_infra.md) | 如何校正策略滞后？ | [29. 截断重要性采样](exercises/29_rollout_correction.py) | [测试](tests/test_29_rollout_correction.py) [解答](reference/29_rollout_correction.py) |
|  | | [30. 策略滞后与校正](exercises/30_off_policy.py) | [测试](tests/test_30_off_policy.py) [解答](reference/30_off_policy.py) |

<a name="agentic-rl"></a>

### III · Agentic RL

一次工具调用包含模型的动作和环境的返回值。先标出哪些 token 应该参与训练，再研究如何把最终奖励分给不同轮次。

| 章节 | 核心问题 | PyTorch 练习 | 对照 |
| :--- | :--- | :--- | :--- |
| <a name="ch-18"></a>[18 POMDP 与观测掩码](docs/zh/part3-agentic-rl/ch18_agentic_pomdp.md) | 工具输出该参与损失吗？ | [31. 多轮采样与动作掩码](exercises/31_agentic_rollout.py) | [测试](tests/test_31_agentic_rollout.py) [解答](reference/31_agentic_rollout.py) |
| <a name="ch-19"></a>[19 环境与可验证任务](docs/zh/part3-agentic-rl/ch19_agentic_environments.md) | 如何判定任务成功？ | [32. 多轮 REINFORCE](exercises/32_agentic_step.py) | [测试](tests/test_32_agentic_step.py) [解答](reference/32_agentic_step.py) |
| <a name="ch-20"></a>[20 自博弈与世界模型](docs/zh/part3-agentic-rl/ch20_agentic_selfplay_worldmodels.md) | 谁来模拟下一步？ | 阅读 |  |
| <a name="ch-21"></a>[21 冷启动与错误恢复](docs/zh/part3-agentic-rl/ch21_agentic_coldstart.md) | 首次成功从哪里来？ | [33. RFT 与成功轨迹回放](exercises/33_agentic_replay.py) | [测试](tests/test_33_agentic_replay.py) [解答](reference/33_agentic_replay.py) |
| <a name="ch-22"></a>[22 多轮策略优化](docs/zh/part3-agentic-rl/ch22_agentic_mt_grpo.md) | 如何平衡不同轮数的轨迹？ | [34. 多轮优化目标](exercises/34_agentic_objectives.py) | [测试](tests/test_34_agentic_objectives.py) [解答](reference/34_agentic_objectives.py) |
|  | | [35. 长度偏差与任务权重](exercises/35_agentic_diagnostics.py) | [测试](tests/test_35_agentic_diagnostics.py) [解答](reference/35_agentic_diagnostics.py) |
| <a name="ch-23"></a>[23 步骤级信用分配](docs/zh/part3-agentic-rl/ch23_agentic_tree_gigpo.md) | 如何比较同一起点的分支？ | [36. Tree-GRPO 与 GiGPO](exercises/36_agentic_credit.py) | [测试](tests/test_36_agentic_credit.py) [解答](reference/36_agentic_credit.py) |
| <a name="ch-24"></a>[24 轮次级价值估计](docs/zh/part3-agentic-rl/ch24_agentic_vapo_vineppo.md) | 如何估计某一轮的价值？ | [37. 轮次级 GAE 与分支价值](exercises/37_agentic_values.py) | [测试](tests/test_37_agentic_values.py) [解答](reference/37_agentic_values.py) |
| <a name="ch-25"></a>[25 稀有成功轨迹回放](docs/zh/part3-agentic-rl/ch25_agentic_replay_hybrid.md) | 何时重用旧轨迹？ | [复用 33: RFT 与成功轨迹回放](exercises/33_agentic_replay.py) | [测试](tests/test_33_agentic_replay.py) [解答](reference/33_agentic_replay.py) |
| <a name="ch-26"></a>[26 上下文管理与推理时扩展](docs/zh/part3-agentic-rl/ch26_agentic_context_scaling.md) | 预算有限时保留哪些历史？ | 阅读 |  |

<a name="rsi"></a>

### IV · 递归自我改进

多试几次能答对，模型就学会了吗？把搜索出的正确答案蒸馏回模型，再关掉搜索，用留出集上的 Pass@1 检验。

| 章节 | 核心问题 | PyTorch 练习 | 对照 |
| :--- | :--- | :--- | :--- |
| <a name="ch-27"></a>[27 外循环策略迭代](docs/zh/part4-rsi/ch27_rsi_rl_foundations.md) | 一轮改进如何进入下一轮？ | [复用 38: 搜索、验证与蒸馏](exercises/38_search_distill.py) | [测试](tests/test_38_search_distill.py) [解答](reference/38_search_distill.py) |
| <a name="ch-28"></a>[28 搜索、蒸馏与自我演化](docs/zh/part4-rsi/ch28_rsi_search_distill_evolution.md) | 如何把搜索结果写回策略？ | [38. 搜索、验证与蒸馏](exercises/38_search_distill.py) | [测试](tests/test_38_search_distill.py) [解答](reference/38_search_distill.py) |
| <a name="ch-29"></a>[29 模型坍塌与独立评估](docs/zh/part4-rsi/ch29_rsi_grounding_limits.md) | 如何独立验证能力提升？ | [复用 38: 搜索、验证与蒸馏](exercises/38_search_distill.py) | [测试](tests/test_38_search_distill.py) [解答](reference/38_search_distill.py) |

<a name="appendix"></a>

### 附录 · 理论回顾

| 章节 | 核心问题 | PyTorch 练习 | 对照 |
| :--- | :--- | :--- | :--- |
| <a name="ch-a"></a>[附录 A 目标函数、梯度与 KL](docs/zh/appendix/appendix_a_theoretical_synthesis.md) | 数值相同，梯度也相同吗？ | [复用 12: KL 的数值与梯度](exercises/12_kl_gradients.py) | [测试](tests/test_12_kl_gradients.py) [解答](reference/12_kl_gradients.py) |

## 仓库结构

```text
docs/          中英双语教程（zh/ 与 en/，29 章 + 附录 A）
exercises/     38 道中英双语手撕练习（纯 CPU PyTorch）
reference/     38 份带注释参考解答
examples/      4 个纯 CPU 顿悟对比演示脚本
tests/         逐题单元测试与仓库契约检查
run-test       单题 / 全套 CPU 测试入口
ALGORITHMS.md  论文与实现对照
```

## 参与完善课程

发现公式、代码或翻译有问题？欢迎[提交 Issue](https://github.com/Zhoujun-Ye/hello-post-training/issues/new)，附上章号或题号、你的预期和实际结果。也欢迎用一个最小测试用例，指出现有实现漏掉的边界情况。

## 致谢与参考

特别感谢 **[Datawhale `hello-agents`](https://github.com/datawhalechina/hello-agents)**《从零开始构建智能体》的作者和贡献者。Hello Post-Training 的名字和开源教材设计都受到了 Hello-Agents 的启发。我们尤其喜欢它循序渐进的讲法：先看图建立直觉，再从零动手实现，最后回到工程里容易踩的坑。这里也想把这份体验带给你，比如亲手挪一次 `.detach()`，看看哪条梯度消失了。

以下是课程的主要参考资料。[论文与实现对照](ALGORITHMS.md)按题号标出原文公式，以及练习做了哪些简化。

- **强化学习基础** · Sutton & Barto, [*Reinforcement Learning: An Introduction*](https://mitpress.mit.edu/9780262039246/reinforcement-learning/) · [OpenAI Spinning Up](https://github.com/openai/spinningup)
- **对齐与偏好学习** · [InstructGPT](https://arxiv.org/abs/2203.02155) · [PPO](https://arxiv.org/abs/1707.06347) · [DPO](https://arxiv.org/abs/2305.18290)
- **组内比较与裁剪** · [DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300) · [DAPO](https://arxiv.org/abs/2503.14476) · [GSPO](https://arxiv.org/abs/2507.18071) · [MiniMax-M1 (CISPO)](https://arxiv.org/abs/2506.13585)
- **智能体与信用分配** · [ReAct](https://arxiv.org/abs/2210.03629) · [Tree-GRPO](https://arxiv.org/abs/2509.21240) · [GiGPO](https://arxiv.org/abs/2505.10978)

<details>
<summary><b>引用 Hello Post-Training（BibTeX）</b></summary>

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

**如果这份教程帮到了你，欢迎点个 Star 支持！** · [返回课程目录](#curriculum)
