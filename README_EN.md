<div align="center">

[简体中文](README.md) · **English**

<img src="assets/hello-post-training.svg" width="100%" alt="Hello Post-Training">

**Hands-On LLM Post-Training: From Policy Gradients to Agentic RL**

[![GitHub Stars](https://img.shields.io/github/stars/Zhoujun-Ye/hello-post-training?style=flat&label=Stars&color=16796A)](https://github.com/Zhoujun-Ye/hello-post-training/stargazers)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-365A87)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)
![CPU-Only](https://img.shields.io/badge/CPU--Only-16796A)
![31 Chapters + Appendix](https://img.shields.io/badge/31_Chapters_%2B_Appendix-365A87)
![38 Exercises](https://img.shields.io/badge/38_Exercises-365A87)
![Bilingual ZH/EN](https://img.shields.io/badge/Bilingual-ZH%2FEN-365A87)

[Read Online](docs/en/README.md) · [Algorithm Overview](#algorithms) · [Quick Start](#run-tests) · [Curriculum](#curriculum) · [Papers & Implementations](ALGORITHMS.md)

</div>

Hello Post-Training pairs a bilingual textbook in Chinese and English with a PyTorch lab that runs entirely on CPU. The course covers reinforcement learning foundations, LLM post-training (SFT, PPO, DPO, GRPO, DAPO, GSPO, CISPO, OPD), Agentic RL (POMDPs, observation masking, Tree-GRPO, GiGPO, VAPO), and recursive self-improvement. The textbook includes 31 chapters, Appendix A, and 15 original vector figures; the lab provides 38 runnable exercises backed by 212 unit tests.

<a name="tracks"></a>

## Course Architecture

<img src="assets/figures/fig00_curriculum_map.svg" width="100%" alt="Hello Post-Training Curriculum Roadmap">

| Learning track | Chapters | Key exercises | Focus |
| :--- | :--- | :--- | :--- |
| Full course | [01–29](#ch-1) and [Appendix A](#ch-a) | 1–38 | Policy gradients, training, and evaluation |
| RLVR | [03](#ch-3), [05](#ch-5), [07–12](#ch-7) | 12, 15, 20 | Group baselines, ratio clipping, and length bias |
| Agentic RL | [09](#ch-9), [18–26](#ch-18) | 31–37 | Observation masking, multi-turn credit, and value estimation |

## Selected Figures

<table>
  <tr>
    <td width="50%" align="center">
      <a href="assets/figures/fig05_ppo_clipping_kl.svg"><img src="assets/figures/fig05_ppo_clipping_kl.svg" width="100%" alt="The sign of the advantage determines which side PPO clips"></a><br>
      <a href="#ch-7">Chapter 07 · One-sided PPO clipping and reference KL</a>
    </td>
    <td width="50%" align="center">
      <a href="assets/figures/fig07_grpo_group_advantage.svg"><img src="assets/figures/fig07_grpo_group_advantage.svg" width="100%" alt="Group advantages and per-token weights for short and long answers"></a><br>
      <a href="#ch-9">Chapter 09 · GRPO group advantages and length bias</a>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="assets/figures/fig11_agentic_pomdp_mask.svg"><img src="assets/figures/fig11_agentic_pomdp_mask.svg" width="100%" alt="Actions count toward loss; observations remain context"></a><br>
      <a href="#ch-18">Chapter 18 · Agentic POMDPs and observation masking</a>
    </td>
    <td width="50%" align="center">
      <a href="assets/figures/fig13_rsi_search_distill.svg"><img src="assets/figures/fig13_rsi_search_distill.svg" width="100%" alt="Search, verification, distillation and independent evaluation"></a><br>
      <a href="#ch-28">Chapter 28 · The search, verification, and distillation loop</a>
    </td>
  </tr>
</table>

<a name="algorithms"></a>

## Algorithm Overview

The table compares the exercise implementations. The old policy generates samples before the update. A group consists of responses to the same prompt.

| Algorithm | Critic | Data source | Signal or advantage | Clipping and reduction | Ch. |
| :--- | :---: | :--- | :--- | :--- | :---: |
| SFT | No | Demonstrations | Target tokens | No clipping; mean over valid tokens | [06](#ch-6) |
| PPO | Yes | Old policy | Critic and GAE | Token clipping; mean over valid tokens | [07](#ch-7) |
| DPO | No | Preference pairs | Preference margin relative to reference | No clipping; sum within responses, average over pairs | [08](#ch-8) |
| GRPO | No | Old policy, grouped | Within-group reward z-score | Token clipping; equal weights for response means | [09](#ch-9) |
| RLOO | No | On-policy groups | Reward minus mean of other responses | No clipping; sum within responses, then average | [09](#ch-9) |
| REINFORCE++ | No | Old policy | Globally standardized KL-adjusted returns | Token clipping; equal weights for response means | [09](#ch-9) |
| DAPO | No | Old policy, filter and refill | Within-group z-score of shaped rewards | Asymmetric clipping; mean over retained tokens | [10](#ch-10) |
| Dr. GRPO | No | Old policy, grouped | Reward minus group mean | Token clipping; divide by response count × length limit | [10](#ch-10) |
| GSPO | No | Old policy, grouped | Within-group reward z-score | Clip the geometric mean of token ratios; equal response weights | [11](#ch-11) |
| CISPO | No | Old policy, grouped | Response advantage shared across tokens | Cap and detach token weights; mean over valid tokens | [12](#ch-12) |
| OPD | No | Student policy | Teacher minus sampled student log probability | No clipping; mean over valid tokens | [13](#ch-13) |
| Tree-GRPO / GiGPO | No | Trees / trajectories | Tree and prompt scores / episode and same-state action scores | Group standardization; advantages only | [23](#ch-23) |

<a name="run-tests"></a>

## Quick Start

Use [uv](https://docs.astral.sh/uv/) to create a local environment and test the reference solution for exercise 1. No model weights or datasets need to be downloaded.

```bash
git clone https://github.com/Zhoujun-Ye/hello-post-training.git
cd hello-post-training
uv sync --python 3.11
POSTTRAINLAB_TARGET=reference bash run-test 1
```

1. Read the specification for [exercise 1](#ex-1) and implement `discounted_returns` in `exercises/01_returns.py`.
2. Run `POSTTRAINLAB_TARGET=exercises bash run-test 1` to check your implementation.
3. Compare the discounted returns with the [test cases](tests/test_01_returns.py) and [reference solution](reference/01_returns.py). For later exercises, change the number at the end of the command.

<details>
<summary>Personal workspace and full test suite</summary>

To keep your solutions separate, create a Git-ignored `personal/` directory from the repository root and work there:

```bash
test -e personal || cp -R exercises personal
POSTTRAINLAB_TARGET=personal bash run-test 1
```

Omit the exercise number to run the full suite against the selected directory. The default target is `exercises/`, where unfinished functions raise `NotImplementedError`.

```bash
POSTTRAINLAB_TARGET=personal bash run-test
POSTTRAINLAB_TARGET=reference bash run-test
```

</details>

### Examples

The [examples](examples/README.md) use the reference solutions by default. For the first comparison, run `.venv/bin/python examples/01_baseline_variance.py`.

| Example | Comparison | Exercises |
| :--- | :--- | :--- |
| [01 Baselines and variance](examples/01_baseline_variance.py) | Mean and variance of gradient estimates under different baselines | 3 |
| [02 Length and clipping](examples/02_rlvr_compare.py) | Token gradients across response lengths and clipping rules | 15, 20 |
| [03 Observation masking](examples/03_agentic_mask_effect.py) | Token and turn weighting after excluding tool output from the loss | 31, 34, 35 |
| [04 Search and distillation](examples/04_search_distill_loop.py) | Training coverage with search and held-out Pass@1 without search | 38 |

<a name="curriculum"></a>

## Curriculum

[RL foundations](#foundations) · [LLM post-training](#post-training) · [Agentic RL](#agentic-rl) · [Recursive self-improvement](#rsi) · [Appendix A](#appendix)

<a name="foundations"></a>

### I · Reinforcement Learning Foundations

| Chapter | Key topics | PyTorch exercises | Resources |
| :--- | :--- | :--- | :--- |
| <a name="ch-1"></a>[01 RL Fundamentals](docs/en/part1-foundations/ch01_fundamentals.md) | MDP formulation, trajectory factorization, returns, values, and advantage | Reading | |
| <a name="ch-2"></a>[02 Bellman Equations](docs/en/part1-foundations/ch02_bellman.md) | Bellman expectation & optimality backups, contraction, and fixed points | Reading | |
| <a name="ch-3"></a>[03 Policy Gradients and Baselines](docs/en/part1-foundations/ch03_policy_gradient_baselines.md) | Log-derivative trick, reward-to-go, unbiased baselines, and variance reduction | <a name="ex-1"></a>[1. Discounted Returns](exercises/01_returns.py) | [Tests](tests/test_01_returns.py) · [Solution](reference/01_returns.py) |
|  | | <a name="ex-2"></a>[2. Response Log Probabilities](exercises/02_response_log_probs.py) | [Tests](tests/test_02_response_log_probs.py) · [Solution](reference/02_response_log_probs.py) |
|  | | <a name="ex-3"></a>[3. REINFORCE and Baselines](exercises/03_reinforce.py) | [Tests](tests/test_03_reinforce.py) · [Solution](reference/03_reinforce.py) |
|  | | <a name="ex-4"></a>[4. REINFORCE Step](exercises/04_reinforce_step.py) | [Tests](tests/test_04_reinforce_step.py) · [Solution](reference/04_reinforce_step.py) |
| <a name="ch-4"></a>[04 Value Functions, TD, and Actor-Critic](docs/en/part1-foundations/ch04_value_td_actor_critic.md) | Bootstrapping, TD error, and Actor-Critic updates | See [Exercise 5](#ex-5) | |
| <a name="ch-5"></a>[05 Multi-Step Returns and GAE](docs/en/part1-foundations/ch05_nstep_gae.md) | Multi-step returns, bias-variance tradeoff, and GAE recursion | <a name="ex-5"></a>[5. GAE](exercises/05_gae.py) | [Tests](tests/test_05_gae.py) · [Solution](reference/05_gae.py) |

<a name="post-training"></a>

### II · LLM Post-Training

| Chapter | Key topics | PyTorch exercises | Resources |
| :--- | :--- | :--- | :--- |
| <a name="ch-6"></a>[06 Mid-Training, SFT, and Evaluation](docs/en/part2-post-training/ch06_sft_midtraining.md) | Causal shift, response-masked cross-entropy, microbatching, Pass@k & Maj@k | <a name="ex-6"></a>[6. Masked SFT](exercises/06_masked_sft.py) | [Tests](tests/test_06_masked_sft.py) · [Solution](reference/06_masked_sft.py) |
|  | | <a name="ex-7"></a>[7. SFT Step](exercises/07_sft_step.py) | [Tests](tests/test_07_sft_step.py) · [Solution](reference/07_sft_step.py) |
|  | | <a name="ex-8"></a>[8. Pass@k and Maj@k](exercises/08_post_training_metrics.py) | [Tests](tests/test_08_post_training_metrics.py) · [Solution](reference/08_post_training_metrics.py) |
| <a name="ch-7"></a>[07 PPO and KL Regularization](docs/en/part2-post-training/ch07_ppo.md) | Importance ratios, one-sided clipping, value clipping, and k1/k2/k3 KL estimators | <a name="ex-9"></a>[9. PPO Clipping and Entropy](exercises/09_ppo.py) | [Tests](tests/test_09_ppo.py) · [Solution](reference/09_ppo.py) |
|  | | <a name="ex-10"></a>[10. KL Estimates and Token Rewards](exercises/10_kl_estimators.py) | [Tests](tests/test_10_kl_estimators.py) · [Solution](reference/10_kl_estimators.py) |
|  | | <a name="ex-11"></a>[11. PPO Step](exercises/11_ppo_step.py) | [Tests](tests/test_11_ppo_step.py) · [Solution](reference/11_ppo_step.py) |
|  | | <a name="ex-12"></a>[12. KL Values and Gradients](exercises/12_kl_gradients.py) | [Tests](tests/test_12_kl_gradients.py) · [Solution](reference/12_kl_gradients.py) |
| <a name="ch-8"></a>[08 Direct Preference Optimization (DPO)](docs/en/part2-post-training/ch08_dpo.md) | Bradley-Terry preferences, partition cancellation, and implicit reward margin | <a name="ex-13"></a>[13. DPO Loss](exercises/13_dpo.py) | [Tests](tests/test_13_dpo.py) · [Solution](reference/13_dpo.py) |
|  | | <a name="ex-14"></a>[14. DPO Step](exercises/14_dpo_step.py) | [Tests](tests/test_14_dpo_step.py) · [Solution](reference/14_dpo_step.py) |
| <a name="ch-9"></a>[09 GRPO and Group Baselines](docs/en/part2-post-training/ch09_grpo.md) | Group-relative advantages, length bias, RLOO leave-one-out, and REINFORCE++ | <a name="ex-15"></a>[15. Group Advantage Estimation](exercises/15_grpo.py) | [Tests](tests/test_15_grpo.py) · [Solution](reference/15_grpo.py) |
|  | | <a name="ex-16"></a>[16. GRPO Step](exercises/16_grpo_step.py) | [Tests](tests/test_16_grpo_step.py) · [Solution](reference/16_grpo_step.py) |
|  | | <a name="ex-17"></a>[17. RLOO Step](exercises/17_rloo_step.py) | [Tests](tests/test_17_rloo_step.py) · [Solution](reference/17_rloo_step.py) |
|  | | <a name="ex-18"></a>[18. REINFORCE++ Step](exercises/18_reinforce_pp_step.py) | [Tests](tests/test_18_reinforce_pp_step.py) · [Solution](reference/18_reinforce_pp_step.py) |
|  | | <a name="ex-19"></a>[19. Group Sampling](exercises/19_group_sampling.py) | [Tests](tests/test_19_group_sampling.py) · [Solution](reference/19_group_sampling.py) |
| <a name="ch-10"></a>[10 DAPO and Dr. GRPO](docs/en/part2-post-training/ch10_dapo_drgrpo.md) | Clip-Higher, token-level reduction, dynamic sampling, and debiasing length | <a name="ex-20"></a>[20. RLVR Variants](exercises/20_rlvr_variants.py) | [Tests](tests/test_20_rlvr_variants.py) · [Solution](reference/20_rlvr_variants.py) |
|  | | <a name="ex-21"></a>[21. DAPO Step](exercises/21_dapo_step.py) | [Tests](tests/test_21_dapo_step.py) · [Solution](reference/21_dapo_step.py) |
|  | | <a name="ex-22"></a>[22. Dr. GRPO Step](exercises/22_dr_grpo_step.py) | [Tests](tests/test_22_dr_grpo_step.py) · [Solution](reference/22_dr_grpo_step.py) |
| <a name="ch-11"></a>[11 GSPO and Truncated Importance Sampling](docs/en/part2-post-training/ch11_gspo.md)<br>See also [Exercise 20](#ex-20), [Exercise 29](#ex-29) | Sequence-level geometric ratios, variance control, and truncated IS weights | <a name="ex-23"></a>[23. GSPO Step](exercises/23_gspo_step.py) | [Tests](tests/test_23_gspo_step.py) · [Solution](reference/23_gspo_step.py) |
| <a name="ch-12"></a>[12 CISPO](docs/en/part2-post-training/ch12_cispo.md)<br>See also [Exercise 20](#ex-20) | Detached clipped importance weights that keep out-of-band gradients alive | <a name="ex-24"></a>[24. CISPO Step](exercises/24_cispo_step.py) | [Tests](tests/test_24_cispo_step.py) · [Solution](reference/24_cispo_step.py) |
| <a name="ch-13"></a>[13 On-Policy Distillation (OPD)](docs/en/part2-post-training/ch13_opd.md) | Student-sampled prefixes, local reverse-KL credit, and sequence gradients | <a name="ex-25"></a>[25. Distillation and Credit Assignment](exercises/25_distillation.py) | [Tests](tests/test_25_distillation.py) · [Solution](reference/25_distillation.py) |
|  | | <a name="ex-26"></a>[26. OPD Step](exercises/26_opd_step.py) | [Tests](tests/test_26_opd_step.py) · [Solution](reference/26_opd_step.py) |
| <a name="ch-14"></a>[14 Multi-Teacher Distillation (MOPD)](docs/en/part2-post-training/ch14_mopd.md) | Specialist routing and probability vs log-probability teacher mixtures | See [Exercise 25](#ex-25) | |
| <a name="ch-15"></a>[15 Data Curation and Curriculum Learning](docs/en/part2-post-training/ch15_data_curriculum.md) | Mixed-group probability, zero-variance filtering, and curriculum scheduling | See [Exercise 19](#ex-19) | |
| <a name="ch-16"></a>[16 Reward Design and Verifiers](docs/en/part2-post-training/ch16_rewards_verifiers.md) | Reward modeling, Goodhart over-optimization, and verifier false-positive audits | <a name="ex-27"></a>[27. Reward Models and Bias](exercises/27_reward_model.py) | [Tests](tests/test_27_reward_model.py) · [Solution](reference/27_reward_model.py) |
|  | | <a name="ex-28"></a>[28. Reward Model Step](exercises/28_reward_model_step.py) | [Tests](tests/test_28_reward_model_step.py) · [Solution](reference/28_reward_model_step.py) |
| <a name="ch-17"></a><a name="ch-17-1"></a>[17.1 RL Infra I: Memory and Rollout Engines](docs/en/part2-post-training/ch17_rl_systems_infra.md) | Memory budgets, prefix reuse, long-tail decoding and sequence packing | | |
| <a name="ch-17-2"></a>[17.2 RL Infra II: Parallelism and Async RL](docs/en/part2-post-training/ch17b_rl_parallel_async.md) | Five parallelism axes, weight resharding, backpressure and version lag | | |
| <a name="ch-17-3"></a>[17.3 RL Infra III: Mismatch and Sandboxes](docs/en/part2-post-training/ch17c_rl_mismatch_sandboxes.md) | Off-policy correction, TIS-weighted PPO and sandbox fault attribution | <a name="ex-29"></a>[29. Truncated Importance Sampling](exercises/29_rollout_correction.py) | [Tests](tests/test_29_rollout_correction.py) · [Solution](reference/29_rollout_correction.py) |
|  | | <a name="ex-30"></a>[30. Policy Lag and Correction](exercises/30_off_policy.py) | [Tests](tests/test_30_off_policy.py) · [Solution](reference/30_off_policy.py) |

<a name="agentic-rl"></a>

### III · Agentic RL

| Chapter | Key topics | PyTorch exercises | Resources |
| :--- | :--- | :--- | :--- |
| <a name="ch-18"></a>[18 POMDPs and Observation Masking](docs/en/part3-agentic-rl/ch18_agentic_pomdp.md) | Belief-state updates, trajectory factorization, and action/observation masks | <a name="ex-31"></a>[31. Multi-Turn Rollouts and Masks](exercises/31_agentic_rollout.py) | [Tests](tests/test_31_agentic_rollout.py) · [Solution](reference/31_agentic_rollout.py) |
| <a name="ch-19"></a>[19 Environments and Verifiable Tasks](docs/en/part3-agentic-rl/ch19_agentic_environments.md) | Sandbox isolation, termination vs truncation, and multi-turn span returns | <a name="ex-32"></a>[32. Multi-Turn REINFORCE](exercises/32_agentic_step.py) | [Tests](tests/test_32_agentic_step.py) · [Solution](reference/32_agentic_step.py) |
| <a name="ch-20"></a>[20 Self-Play and World Models](docs/en/part3-agentic-rl/ch20_agentic_selfplay_worldmodels.md) | Proposer-solver self-play and Dyna-style learned world models | Reading | |
| <a name="ch-21"></a>[21 Cold Starts and Error Recovery](docs/en/part3-agentic-rl/ch21_agentic_coldstart.md) | Rejection-sampling fine-tuning (RFT), recovery trajectories, and replay | <a name="ex-33"></a>[33. RFT and Success Replay](exercises/33_agentic_replay.py) | [Tests](tests/test_33_agentic_replay.py) · [Solution](reference/33_agentic_replay.py) |
| <a name="ch-22"></a>[22 Multi-Turn Policy Optimization](docs/en/part3-agentic-rl/ch22_agentic_mt_grpo.md) | Fault filtering, turn discounting, and token vs turn task-mass diagnostics | <a name="ex-34"></a>[34. Multi-Turn Objectives](exercises/34_agentic_objectives.py) | [Tests](tests/test_34_agentic_objectives.py) · [Solution](reference/34_agentic_objectives.py) |
|  | | <a name="ex-35"></a>[35. Length Bias and Task Weights](exercises/35_agentic_diagnostics.py) | [Tests](tests/test_35_agentic_diagnostics.py) · [Solution](reference/35_agentic_diagnostics.py) |
| <a name="ch-23"></a>[23 Step-Level Credit Assignment](docs/en/part3-agentic-rl/ch23_agentic_tree_gigpo.md) | Shared-prefix branching (Tree-GRPO) and anchor-state grouping (GiGPO) | <a name="ex-36"></a>[36. Tree-GRPO and GiGPO](exercises/36_agentic_credit.py) | [Tests](tests/test_36_agentic_credit.py) · [Solution](reference/36_agentic_credit.py) |
| <a name="ch-24"></a>[24 Turn-Level Value Estimation](docs/en/part3-agentic-rl/ch24_agentic_vapo_vineppo.md) | Decoupled $\lambda$ turn-level GAE (VAPO) and Monte Carlo branching values (VinePPO) | <a name="ex-37"></a>[37. Turn-Level GAE and Branch Values](exercises/37_agentic_values.py) | [Tests](tests/test_37_agentic_values.py) · [Solution](reference/37_agentic_values.py) |
| <a name="ch-25"></a>[25 Replaying Rare Successes](docs/en/part3-agentic-rl/ch25_agentic_replay_hybrid.md) | Hybrid online RL + verified replay buffer and distribution shift | See [Exercise 33](#ex-33) | |
| <a name="ch-26"></a>[26 Context Management and Test-Time Scaling](docs/en/part3-agentic-rl/ch26_agentic_context_scaling.md) | Memory sufficiency, depth vs breadth compute budgets, and selector limits | Reading | |

<a name="rsi"></a>

### IV · Recursive Self-Improvement

| Chapter | Key topics | PyTorch exercises | Resources |
| :--- | :--- | :--- | :--- |
| <a name="ch-27"></a>[27 Outer-Loop Policy Iteration](docs/en/part4-rsi/ch27_rsi_rl_foundations.md) | Search improvement operators, distillation projection, and matched controls | See [Exercise 38](#ex-38) | |
| <a name="ch-28"></a>[28 Search, Distillation, and Self-Evolution](docs/en/part4-rsi/ch28_rsi_search_distill_evolution.md) | Verified SFT weighting, search-gain bounds, and iterative distillation | <a name="ex-38"></a>[38. Search, Verify, and Distill](exercises/38_search_distill.py) | [Tests](tests/test_38_search_distill.py) · [Solution](reference/38_search_distill.py) |
| <a name="ch-29"></a>[29 Model Collapse and Independent Evaluation](docs/en/part4-rsi/ch29_rsi_grounding_limits.md) | Tail forgetting, proxy Goodhart drift, and held-out search-free Pass@1 | See [Exercise 38](#ex-38) | |

<a name="appendix"></a>

### Appendix A · Theory

| Chapter | Key topics | PyTorch exercises | Resources |
| :--- | :--- | :--- | :--- |
| <a name="ch-a"></a>[Objectives, Gradients, and KL](docs/en/appendix/appendix_a_theoretical_synthesis.md) | Unified gradient framework and KL estimator value-vs-gradient duality | See [Exercise 12](#ex-12) | |

## Repository Structure

```text
docs/          Chinese and English editions (zh/, en/)
exercises/     PyTorch exercises and shared rollout utilities
reference/     Worked solutions
examples/      Four CPU examples
tests/         Exercise tests and repository contracts
run-test       Test runner for one exercise or the full suite
ALGORITHMS.md  Paper equations and implementation notes
```

## References & Acknowledgments

We thank the authors and contributors of [Datawhale `hello-agents`](https://github.com/datawhalechina/hello-agents) (《从零开始构建智能体》). Their work inspired the name Hello Post-Training and our approach to pairing an open-source textbook with hands-on programming exercises.

[Papers & Implementations](ALGORITHMS.md) maps each exercise to the source equations and documents implementation choices and simplifications. Core references include:

- **RL foundations** · Sutton & Barto, [*Reinforcement Learning: An Introduction*](https://mitpress.mit.edu/9780262039246/reinforcement-learning/) · [OpenAI Spinning Up](https://github.com/openai/spinningup)
- **Alignment and preferences** · [InstructGPT](https://arxiv.org/abs/2203.02155) · [PPO](https://arxiv.org/abs/1707.06347) · [DPO](https://arxiv.org/abs/2305.18290)
- **Group comparisons and clipping** · [DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300) · [DAPO](https://arxiv.org/abs/2503.14476) · [GSPO](https://arxiv.org/abs/2507.18071) · [MiniMax-M1 (CISPO)](https://arxiv.org/abs/2506.13585)
- **Agents and credit assignment** · [ReAct](https://arxiv.org/abs/2210.03629) · [Tree-GRPO](https://arxiv.org/abs/2509.21240) · [GiGPO](https://arxiv.org/abs/2505.10978)

<details>
<summary>Cite Hello Post-Training (BibTeX)</summary>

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
