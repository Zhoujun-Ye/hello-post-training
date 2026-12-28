<div align="center">

[简体中文](README.md) · **English**

<img src="assets/hello-post-training.svg" width="100%" alt="Hello Post-Training">

### Build LLM post-training algorithms from scratch on a CPU

[![GitHub Stars](https://img.shields.io/github/stars/Zhoujun-Ye/hello-post-training?style=flat&color=16796A)](https://github.com/Zhoujun-Ye/hello-post-training/stargazers)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![Bilingual ZH/EN](https://img.shields.io/badge/Bilingual-ZH%2FEN-365A87)
![29 Chapters + Appendix](https://img.shields.io/badge/29_Chapters-%2B_Appendix-365A87)
![15 SVG Figures](https://img.shields.io/badge/15_SVG_Figures-365A87)
![38 Exercises](https://img.shields.io/badge/38_Exercises-16796A)
![212 CPU Tests](https://img.shields.io/badge/212_CPU_Tests-16796A)

**[Quick start](#run-tests)** · **[Read online](docs/en/README.md)** · [4 demos](#demos) · [12 algorithms](#algorithms) · [Interview & debugging](#debug) · [Study tracks](#tracks) · [Curriculum](#curriculum)

</div>

**Two correct answers. Why does each token in the shorter one get 8× the gradient?** [See the numbers](#demos), then trace the reward all the way to `backward()`. All you need is a working knowledge of tensors and autograd. No model weights or datasets to download.

## Why Hello Post-Training?

| Starting point | From equation to gradient |
| :--- | :--- |
| **Papers & Textbooks** | The objective is clear. But where does `.detach()` go? Which token does the mask cover? Which denominator scales the gradient? |
| **Production Frameworks** | In verl, OpenRLHF or TRL, finding the 20 lines that implement an update can mean navigating tens of thousands of lines of code, distributed orchestration and multi-GPU setup. |
| **Hello Post-Training** | Build from scratch in plain PyTorch on CPU. **29 bilingual chapters** and **15 original SVG figures** build intuition. **38 exercises** and **212 tests** check your work down to exact gradients. The reference suite took under a second locally (test execution only). |

<a name="demos"></a>

## Four “Aha!” CPU Demos

**Demo 02 · What changes with length? What changes with clipping?** One prompt gets a right and a wrong answer at each length (2 and 16 tokens). Compare per-token gradients for the two correct answers, then set two token ratios in the longer one to 1.30 and 1.80. Here’s an excerpt from the run:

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

**Read the denominator first, then the clipping rule.** [GRPO](#ch-9) averages over each answer’s length, giving the shorter answer 8× the gradient per token. Now read the `1.80` column. [DAPO](#ch-10) hits its cap, [GSPO](#ch-11) sees a sequence ratio of just `1.055`, and [CISPO](#ch-12) caps and detaches the weight while gradients still flow through `log p`.

[All four demos](examples/README.md) use the reference solutions by default. Run them right after [setup](#run-tests).

| Demo | Key question | Where to look |
| :--- | :--- | :--- |
| [01 · Baselines](examples/01_baseline_variance.py) | Can variance vanish without changing the expected gradient? | [Policy gradients](#ch-3) |
| [02 · Clipping](examples/02_rlvr_compare.py) | Which methods keep a gradient at a token ratio of 1.80? | [RLVR variants](#ch-10) |
| [03 · Tool use](examples/03_agentic_mask_effect.py) | What changes when a tool’s output enters the loss? | [Action masks](#ch-18) |
| [04 · Distillation](examples/04_search_distill_loop.py) | Why does higher training coverage coincide with lower held-out Pass@1? | [Verifier audit](#ch-29) |

> **Try it yourself.** Two answers to one prompt both score 9. Two answers to another prompt score 0 and 2. Which of the four answers has the highest GRPO group advantage?

<details>
<summary><b>Reveal the answer from exercise 15</b></summary>

**The answer that scored 2.** GRPO compares answers to the same prompt. Both 9s match their group mean, so both advantages are zero. The other group has a mean of 1. Only the 2 beats it.

[The test for exercise 15](tests/test_15_grpo.py) sets `std_eps` to `0.25` in the denominator. Using the population standard deviation, `[0, 2]` gives `[-0.8, 0.8]` and `[9, 9]` gives `[0, 0]`. Try implementing [`group_advantages`](exercises/15_grpo.py). What if both 9s were zeros instead?

</details>

## Inside the textbook

Open a diagram at full size or follow its caption to the exercises.

<table>
  <tr>
    <td width="50%" align="center">
      <a href="assets/figures/fig05_ppo_clipping_kl.svg"><img src="assets/figures/fig05_ppo_clipping_kl.svg" width="100%" alt="The sign of the advantage flips the clipping gate"></a><br>
      <a href="#ch-7"><b>07 · PPO</b> Which side stops updating?</a>
    </td>
    <td width="50%" align="center">
      <a href="assets/figures/fig07_grpo_group_advantage.svg"><img src="assets/figures/fig07_grpo_group_advantage.svg" width="100%" alt="Group advantages and per-token weights for short and long answers"></a><br>
      <a href="#ch-9"><b>09 · GRPO</b> Why do short answers get more weight per token?</a>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="assets/figures/fig11_agentic_pomdp_mask.svg"><img src="assets/figures/fig11_agentic_pomdp_mask.svg" width="100%" alt="Actions count toward loss; observations remain context"></a><br>
      <a href="#ch-18"><b>18 · Agentic RL</b> Should the model imitate a tool’s reply?</a>
    </td>
    <td width="50%" align="center">
      <a href="assets/figures/fig13_rsi_search_distill.svg"><img src="assets/figures/fig13_rsi_search_distill.svg" width="100%" alt="Search, verification, distillation and independent evaluation"></a><br>
      <a href="#ch-28"><b>28 · RSI</b> Can many attempts teach a one-shot solver?</a>
    </td>
  </tr>
</table>

<a name="run-tests"></a>

## Five-minute quick start

Use [uv](https://docs.astral.sh/uv/) to set up Python 3.11 and PyTorch 2.7.1 in a local environment:

```bash
git clone https://github.com/Zhoujun-Ye/hello-post-training.git
cd hello-post-training
uv sync --python 3.11
POSTTRAINLAB_TARGET=reference bash run-test 1
```

An `OK` means the reference solution passed. Now try it yourself:

1. Open [exercise 1](exercises/01_returns.py), read the docstring for `discounted_returns`, and replace the `TODO`.
2. Run `POSTTRAINLAB_TARGET=exercises bash run-test 1` to check your code. Stuck? Read the [test case](tests/test_01_returns.py) before comparing your code with the [worked solution](reference/01_returns.py).
3. Move on to [exercise 2](exercises/02_response_log_probs.py) to compute log probabilities for each response token. Change the number in the command to `2`.

Training exercises import the [rollout helpers](exercises/_rollout.py) they need. Use `generate` to sample, `score` for selected-token log-probabilities and `replay` for raw model outputs. For batched updates, supply the loss numerator and normalization mass to `optimize`, which handles gradient accumulation and optimizer steps.

<details>
<summary>How do I keep my answers separate or run the whole suite?</summary>

Run `test -e personal || cp -R exercises personal` once from the repository root. Work in the Git-ignored `personal/` directory and check your code with `POSTTRAINLAB_TARGET=personal bash run-test 1`.

Omit the number to run all tests. For example, `POSTTRAINLAB_TARGET=reference bash run-test` checks every worked solution. By default, `bash run-test` checks `exercises/` and raises `NotImplementedError` for unfinished exercises.

</details>

<a name="algorithms"></a>

## 12 Post-Training Algorithms at a Glance

These are the exercise implementations. **Old** means the policy that sampled before the update. A **group** contains answers to one prompt. Compare who gets credit, then check the denominator.

| Algorithm | Critic needed? | Rollout policy | Credit / advantage signal | Clipping & normalization | Ch. |
| :--- | :---: | :--- | :--- | :--- | :---: |
| **SFT** | No | Offline demos | Target tokens | No clip; mean over valid tokens | [06](#ch-6) |
| **PPO** | Yes | Old policy | Critic + GAE | Token clip; valid-token mean | [07](#ch-7) |
| **DPO** | No | Offline pairs | Preference margin vs. reference | No clip; sum per answer, mean over pairs | [08](#ch-8) |
| **GRPO** | No | Old, grouped | Group reward z-score | Token clip; mean per answer | [09](#ch-9) |
| **RLOO** | No | On-policy groups | Reward minus mean of peers | No clip; sum per answer, then average | [09](#ch-9) |
| **REINFORCE++** | No | Old policy | Globally whitened KL-shaped returns | Token clip; mean per answer | [09](#ch-9) |
| **DAPO** | No | Old, filter and refill | Group z-score of shaped rewards | Asymmetric clip; mean over retained tokens | [10](#ch-10) |
| **Dr. GRPO** | No | Old, grouped | Subtract group mean only | Token clip; divide by answer count × length cap | [10](#ch-10) |
| **GSPO** | No | Old, grouped | Group reward z-score | Clip geometric mean ratio; equal answer weights | [11](#ch-11) |
| **CISPO** | No | Old, grouped | Group advantage per token | Cap and detach weight; valid-token mean | [12](#ch-12) |
| **OPD** | No | Student policy | Teacher vs. student log-prob gap at sampling | No clip; valid-token mean | [13](#ch-13) |
| **Tree-GRPO / GiGPO** | No | Trees / trajectories | Within and across trees / episode and same-state actions | Group z-scores; credit only in this exercise | [23](#ch-23) |

<a name="debug"></a>

## Interview & Debugging Quick-Jump

<details>
<summary><b>Six questions with links to the relevant chapters</b></summary>

1. [Where does GRPO’s length bias come from?](#ch-10) What happens to short and long answers when DAPO counts retained tokens or Dr. GRPO uses a fixed budget?
2. [Can k1, k2 or k3 get the KL value right but the gradient wrong?](#ch-7) What disappears when you backpropagate through fixed samples?
3. [Why does CISPO still have a gradient above the cap?](#ch-12) What breaks if you move `.detach()` from the weight to `log p`?
4. [How does OPD differ from offline distillation?](#ch-13) Can the teacher give feedback on the prefix the student actually reached after a mistake?
5. [Why mask tool observations out of the policy loss but keep them in attention?](#ch-18) What would the next action miss if you reused the action mask for attention?
6. [Training coverage rises, but held-out Pass@1 falls. Is this Goodhart’s law?](#ch-29) How can an independent evaluation distinguish learning from exploiting the verifier?

</details>

<a name="tracks"></a>

## Course map and study tracks

<img src="assets/figures/fig00_curriculum_map.svg" width="100%" alt="Hello Post-Training Curriculum Roadmap">

| Track | Best for | Chapters | Key exercises | Estimated time |
| :--- | :--- | :--- | :--- | :--- |
| **A · Full course** | New to RL, comfortable with tensors | [01–29](#ch-1) + [Appendix A](#ch-a) | 1–38 | 35–50 h |
| **B · RLVR** | Interview prep or comparing losses | [03](#ch-3), [05](#ch-5), [07–12](#ch-7) | 12, 15, 20 | 5–8 h |
| **C · Agentic RL** | Building agents that use tools | [09](#ch-9), [18–26](#ch-18) | 31–37 | 8–12 h |

The [tutorial guide](docs/en/README.md) pairs every chapter with a checkpoint question.

<a name="curriculum"></a>

## Curriculum

[RL foundations](#foundations) · [LLM post-training](#post-training) · [Agentic RL](#agentic-rl) · [Recursive self-improvement](#rsi) · [Appendix A](#appendix)

All 29 chapters and Appendix A are available in both Chinese and English Markdown, linked directly to the 38 PyTorch exercises. “Revisit” marks a different use of an existing exercise.

<a name="foundations"></a>

### I · RL foundations

When a reward arrives at the end of a trajectory, how much credit should earlier actions get? Start with discounted returns, then use a baseline to reduce variance.

| Chapter | Focus | PyTorch exercise | Check |
| :--- | :--- | :--- | :--- |
| <a name="ch-1"></a>[01 RL Fundamentals](docs/en/part1-foundations/ch01_fundamentals.md) | Reward or return? | Reading |  |
| <a name="ch-2"></a>[02 Bellman Equations](docs/en/part1-foundations/ch02_bellman.md) | How does the next state affect value? | Reading |  |
| <a name="ch-3"></a>[03 Policy Gradients and Baselines](docs/en/part1-foundations/ch03_policy_gradient_baselines.md) | Why does a baseline reduce variance? | [1. Discounted Returns](exercises/01_returns.py) | [Tests](tests/test_01_returns.py) [Solution](reference/01_returns.py) |
|  | | [2. Response Log Probabilities](exercises/02_response_log_probs.py) | [Tests](tests/test_02_response_log_probs.py) [Solution](reference/02_response_log_probs.py) |
|  | | [3. REINFORCE and Baselines](exercises/03_reinforce.py) | [Tests](tests/test_03_reinforce.py) [Solution](reference/03_reinforce.py) |
|  | | [4. REINFORCE Step](exercises/04_reinforce_step.py) | [Tests](tests/test_04_reinforce_step.py) [Solution](reference/04_reinforce_step.py) |
| <a name="ch-4"></a>[04 Value Functions, TD, and Actor-Critic](docs/en/part1-foundations/ch04_value_td_actor_critic.md) | How does TD error guide the actor? | [Revisit 5: GAE](exercises/05_gae.py) | [Tests](tests/test_05_gae.py) [Solution](reference/05_gae.py) |
| <a name="ch-5"></a>[05 Multi-Step Returns and GAE](docs/en/part1-foundations/ch05_nstep_gae.md) | How does GAE trade bias for variance? | [5. GAE](exercises/05_gae.py) | [Tests](tests/test_05_gae.py) [Solution](reference/05_gae.py) |

<a name="post-training"></a>

### II · LLM post-training

How does the loss change when you have a demonstration, a preference pair, or a group of scored answers? Compare SFT, DPO and GRPO in exercises 6, 13 and 15.

| Chapter | Focus | PyTorch exercise | Check |
| :--- | :--- | :--- | :--- |
| <a name="ch-6"></a>[06 Mid-Training, SFT, and Evaluation](docs/en/part2-post-training/ch06_sft_midtraining.md) | Which tokens count toward loss? | [6. Masked SFT](exercises/06_masked_sft.py) | [Tests](tests/test_06_masked_sft.py) [Solution](reference/06_masked_sft.py) |
|  | | [7. SFT Step](exercises/07_sft_step.py) | [Tests](tests/test_07_sft_step.py) [Solution](reference/07_sft_step.py) |
|  | | [8. Pass@k and Maj@k](exercises/08_post_training_metrics.py) | [Tests](tests/test_08_post_training_metrics.py) [Solution](reference/08_post_training_metrics.py) |
| <a name="ch-7"></a>[07 PPO and KL Regularization](docs/en/part2-post-training/ch07_ppo.md) | What do clipping and KL constrain? | [9. PPO Clipping and Entropy](exercises/09_ppo.py) | [Tests](tests/test_09_ppo.py) [Solution](reference/09_ppo.py) |
|  | | [10. KL Estimates and Token Rewards](exercises/10_kl_estimators.py) | [Tests](tests/test_10_kl_estimators.py) [Solution](reference/10_kl_estimators.py) |
|  | | [11. PPO Step](exercises/11_ppo_step.py) | [Tests](tests/test_11_ppo_step.py) [Solution](reference/11_ppo_step.py) |
|  | | [12. KL Values and Gradients](exercises/12_kl_gradients.py) | [Tests](tests/test_12_kl_gradients.py) [Solution](reference/12_kl_gradients.py) |
| <a name="ch-8"></a>[08 Direct Preference Optimization (DPO)](docs/en/part2-post-training/ch08_dpo.md) | How do preferences enter the loss? | [13. DPO Loss](exercises/13_dpo.py) | [Tests](tests/test_13_dpo.py) [Solution](reference/13_dpo.py) |
|  | | [14. DPO Step](exercises/14_dpo_step.py) | [Tests](tests/test_14_dpo_step.py) [Solution](reference/14_dpo_step.py) |
| <a name="ch-9"></a>[09 GRPO and Group Baselines](docs/en/part2-post-training/ch09_grpo.md) | What if all scores tie? | [15. Group Advantage Estimation](exercises/15_grpo.py) | [Tests](tests/test_15_grpo.py) [Solution](reference/15_grpo.py) |
|  | | [16. GRPO Step](exercises/16_grpo_step.py) | [Tests](tests/test_16_grpo_step.py) [Solution](reference/16_grpo_step.py) |
|  | | [17. RLOO Step](exercises/17_rloo_step.py) | [Tests](tests/test_17_rloo_step.py) [Solution](reference/17_rloo_step.py) |
|  | | [18. REINFORCE++ Step](exercises/18_reinforce_pp_step.py) | [Tests](tests/test_18_reinforce_pp_step.py) [Solution](reference/18_reinforce_pp_step.py) |
|  | | [19. Group Sampling](exercises/19_group_sampling.py) | [Tests](tests/test_19_group_sampling.py) [Solution](reference/19_group_sampling.py) |
| <a name="ch-10"></a>[10 DAPO and Dr. GRPO](docs/en/part2-post-training/ch10_dapo_drgrpo.md) | Do longer answers get more weight? | [20. RLVR Variants](exercises/20_rlvr_variants.py) | [Tests](tests/test_20_rlvr_variants.py) [Solution](reference/20_rlvr_variants.py) |
|  | | [21. DAPO Step](exercises/21_dapo_step.py) | [Tests](tests/test_21_dapo_step.py) [Solution](reference/21_dapo_step.py) |
|  | | [22. Dr. GRPO Step](exercises/22_dr_grpo_step.py) | [Tests](tests/test_22_dr_grpo_step.py) [Solution](reference/22_dr_grpo_step.py) |
| <a name="ch-11"></a>[11 GSPO and Truncated Importance Sampling](docs/en/part2-post-training/ch11_gspo.md) | One ratio per sequence or token? | [Revisit 20: RLVR Variants](exercises/20_rlvr_variants.py) | [Tests](tests/test_20_rlvr_variants.py) [Solution](reference/20_rlvr_variants.py) |
|  | | [23. GSPO Step](exercises/23_gspo_step.py) | [Tests](tests/test_23_gspo_step.py) [Solution](reference/23_gspo_step.py) |
|  | | [Revisit 29: Truncated Importance Sampling](exercises/29_rollout_correction.py) | [Tests](tests/test_29_rollout_correction.py) [Solution](reference/29_rollout_correction.py) |
| <a name="ch-12"></a>[12 CISPO](docs/en/part2-post-training/ch12_cispo.md) | Does clipping weights stop gradients? | [Revisit 20: RLVR Variants](exercises/20_rlvr_variants.py) | [Tests](tests/test_20_rlvr_variants.py) [Solution](reference/20_rlvr_variants.py) |
|  | | [24. CISPO Step](exercises/24_cispo_step.py) | [Tests](tests/test_24_cispo_step.py) [Solution](reference/24_cispo_step.py) |
| <a name="ch-13"></a>[13 On-Policy Distillation (OPD)](docs/en/part2-post-training/ch13_opd.md) | Who samples the responses? | [25. Distillation and Credit Assignment](exercises/25_distillation.py) | [Tests](tests/test_25_distillation.py) [Solution](reference/25_distillation.py) |
|  | | [26. OPD Step](exercises/26_opd_step.py) | [Tests](tests/test_26_opd_step.py) [Solution](reference/26_opd_step.py) |
| <a name="ch-14"></a>[14 Multi-Teacher Distillation (MOPD)](docs/en/part2-post-training/ch14_mopd.md) | What if teachers disagree? | [Revisit 25: Distillation and Credit Assignment](exercises/25_distillation.py) | [Tests](tests/test_25_distillation.py) [Solution](reference/25_distillation.py) |
| <a name="ch-15"></a>[15 Data Curation and Curriculum Learning](docs/en/part2-post-training/ch15_data_curriculum.md) | Which prompts yield varied scores? | [Revisit 19: Group Sampling](exercises/19_group_sampling.py) | [Tests](tests/test_19_group_sampling.py) [Solution](reference/19_group_sampling.py) |
| <a name="ch-16"></a>[16 Reward Design and Verifiers](docs/en/part2-post-training/ch16_rewards_verifiers.md) | Does a high score imply correctness? | [27. Reward Models and Bias](exercises/27_reward_model.py) | [Tests](tests/test_27_reward_model.py) [Solution](reference/27_reward_model.py) |
|  | | [28. Reward Model Step](exercises/28_reward_model_step.py) | [Tests](tests/test_28_reward_model_step.py) [Solution](reference/28_reward_model_step.py) |
| <a name="ch-17"></a>[17 Rollout Engines and Async RL](docs/en/part2-post-training/ch17_rl_systems_infra.md) | How can we correct policy lag? | [29. Truncated Importance Sampling](exercises/29_rollout_correction.py) | [Tests](tests/test_29_rollout_correction.py) [Solution](reference/29_rollout_correction.py) |
|  | | [30. Policy Lag and Correction](exercises/30_off_policy.py) | [Tests](tests/test_30_off_policy.py) [Solution](reference/30_off_policy.py) |

<a name="agentic-rl"></a>

### III · Agentic RL

A tool call mixes model actions with environment output. Decide which tokens should receive gradients, then assign credit across turns.

| Chapter | Focus | PyTorch exercise | Check |
| :--- | :--- | :--- | :--- |
| <a name="ch-18"></a>[18 POMDPs and Observation Masking](docs/en/part3-agentic-rl/ch18_agentic_pomdp.md) | Should tool output enter the loss? | [31. Multi-Turn Rollouts and Masks](exercises/31_agentic_rollout.py) | [Tests](tests/test_31_agentic_rollout.py) [Solution](reference/31_agentic_rollout.py) |
| <a name="ch-19"></a>[19 Environments and Verifiable Tasks](docs/en/part3-agentic-rl/ch19_agentic_environments.md) | How do we verify success? | [32. Multi-Turn REINFORCE](exercises/32_agentic_step.py) | [Tests](tests/test_32_agentic_step.py) [Solution](reference/32_agentic_step.py) |
| <a name="ch-20"></a>[20 Self-Play and World Models](docs/en/part3-agentic-rl/ch20_agentic_selfplay_worldmodels.md) | Who simulates the next step? | Reading |  |
| <a name="ch-21"></a>[21 Cold Starts and Error Recovery](docs/en/part3-agentic-rl/ch21_agentic_coldstart.md) | Where does the first success come from? | [33. RFT and Success Replay](exercises/33_agentic_replay.py) | [Tests](tests/test_33_agentic_replay.py) [Solution](reference/33_agentic_replay.py) |
| <a name="ch-22"></a>[22 Multi-Turn Policy Optimization](docs/en/part3-agentic-rl/ch22_agentic_mt_grpo.md) | How should we weight unequal trajectories? | [34. Multi-Turn Objectives](exercises/34_agentic_objectives.py) | [Tests](tests/test_34_agentic_objectives.py) [Solution](reference/34_agentic_objectives.py) |
|  | | [35. Length Bias and Task Weights](exercises/35_agentic_diagnostics.py) | [Tests](tests/test_35_agentic_diagnostics.py) [Solution](reference/35_agentic_diagnostics.py) |
| <a name="ch-23"></a>[23 Step-Level Credit Assignment](docs/en/part3-agentic-rl/ch23_agentic_tree_gigpo.md) | How do we compare sibling branches? | [36. Tree-GRPO and GiGPO](exercises/36_agentic_credit.py) | [Tests](tests/test_36_agentic_credit.py) [Solution](reference/36_agentic_credit.py) |
| <a name="ch-24"></a>[24 Turn-Level Value Estimation](docs/en/part3-agentic-rl/ch24_agentic_vapo_vineppo.md) | How much is a turn worth? | [37. Turn-Level GAE and Branch Values](exercises/37_agentic_values.py) | [Tests](tests/test_37_agentic_values.py) [Solution](reference/37_agentic_values.py) |
| <a name="ch-25"></a>[25 Replaying Rare Successes](docs/en/part3-agentic-rl/ch25_agentic_replay_hybrid.md) | When should we replay a success? | [Revisit 33: RFT and Success Replay](exercises/33_agentic_replay.py) | [Tests](tests/test_33_agentic_replay.py) [Solution](reference/33_agentic_replay.py) |
| <a name="ch-26"></a>[26 Context Management and Test-Time Scaling](docs/en/part3-agentic-rl/ch26_agentic_context_scaling.md) | Which history fits the budget? | Reading |  |

<a name="rsi"></a>

### IV · Recursive self-improvement

Did the model learn, or did it just get more attempts? Distill verified answers, turn off search, and compare held-out Pass@1 before and after the update.

| Chapter | Focus | PyTorch exercise | Check |
| :--- | :--- | :--- | :--- |
| <a name="ch-27"></a>[27 Outer-Loop Policy Iteration](docs/en/part4-rsi/ch27_rsi_rl_foundations.md) | What carries over between iterations? | [Revisit 38: Search, Verify, and Distill](exercises/38_search_distill.py) | [Tests](tests/test_38_search_distill.py) [Solution](reference/38_search_distill.py) |
| <a name="ch-28"></a>[28 Search, Distillation, and Self-Evolution](docs/en/part4-rsi/ch28_rsi_search_distill_evolution.md) | How can search teach the policy? | [38. Search, Verify, and Distill](exercises/38_search_distill.py) | [Tests](tests/test_38_search_distill.py) [Solution](reference/38_search_distill.py) |
| <a name="ch-29"></a>[29 Model Collapse and Independent Evaluation](docs/en/part4-rsi/ch29_rsi_grounding_limits.md) | How do we verify gains independently? | [Revisit 38: Search, Verify, and Distill](exercises/38_search_distill.py) | [Tests](tests/test_38_search_distill.py) [Solution](reference/38_search_distill.py) |

<a name="appendix"></a>

### Appendix · Theory

| Chapter | Focus | PyTorch exercise | Check |
| :--- | :--- | :--- | :--- |
| <a name="ch-a"></a>[Appendix A Objectives, Gradients, and KL](docs/en/appendix/appendix_a_theoretical_synthesis.md) | Equal values, equal gradients? | [Revisit 12: KL Values and Gradients](exercises/12_kl_gradients.py) | [Tests](tests/test_12_kl_gradients.py) [Solution](reference/12_kl_gradients.py) |

## Repository layout

```text
docs/          Bilingual tutorials (zh/ and en/, 29 chapters + Appendix A)
exercises/     38 bilingual from-scratch PyTorch exercises
reference/     38 commented worked solutions
examples/      4 CPU-only walkthrough demo scripts
tests/         Unit tests and repository contract checks
run-test       Single-exercise and full-suite CPU test runner
ALGORITHMS.md  Papers and implementation notes
```

## Contributing

Found a mistake in a derivation, implementation or translation? [Open an issue](https://github.com/Zhoujun-Ye/hello-post-training/issues/new) with the chapter or exercise number, what you expected and what you observed. A small test that exposes a missing edge case is especially helpful.

## References & Acknowledgments

Our warm thanks to the authors and contributors of **[Datawhale `hello-agents`](https://github.com/datawhalechina/hello-agents)** (《从零开始构建智能体》). Hello-Agents inspired both the name of Hello Post-Training and its design as an open-source textbook. We especially love the way each lesson builds on the last: develop intuition with a diagram, implement the idea from scratch, then explore the engineering pitfalls. Here, that might mean moving a single `.detach()` and watching which gradient disappears.

See [Papers and implementation notes](ALGORITHMS.md) for the equations behind each exercise and the simplifications we made.

- **RL foundations** · Sutton & Barto, [*Reinforcement Learning: An Introduction*](https://mitpress.mit.edu/9780262039246/reinforcement-learning/) · [OpenAI Spinning Up](https://github.com/openai/spinningup)
- **Alignment and preferences** · [InstructGPT](https://arxiv.org/abs/2203.02155) · [PPO](https://arxiv.org/abs/1707.06347) · [DPO](https://arxiv.org/abs/2305.18290)
- **Group comparisons and clipping** · [DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300) · [DAPO](https://arxiv.org/abs/2503.14476) · [GSPO](https://arxiv.org/abs/2507.18071) · [MiniMax-M1 (CISPO)](https://arxiv.org/abs/2506.13585)
- **Agents and credit assignment** · [ReAct](https://arxiv.org/abs/2210.03629) · [Tree-GRPO](https://arxiv.org/abs/2509.21240) · [GiGPO](https://arxiv.org/abs/2505.10978)

<details>
<summary><b>Cite Hello Post-Training (BibTeX)</b></summary>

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

**If this tutorial helped you, a Star helps the next learner find it. Thank you!** · [Back to curriculum](#curriculum)
