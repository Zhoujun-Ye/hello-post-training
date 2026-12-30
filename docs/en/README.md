# Hello Post-Training · English Edition

[Course Home](../../README_EN.md) · [简体中文](../zh/README.md) · [Quick Start](../../README_EN.md#run-tests) · [Papers & Implementations](../../ALGORITHMS.md)

The course begins with estimating returns and follows how language models learn from demonstrations, preferences, and verifiable rewards. The final two parts extend policy optimization to multi-turn interactions and recursive self-improvement.

[RL Foundations](#foundations) · [LLM Post-Training](#post-training) · [Agentic RL](#agents) · [Recursive Self-Improvement](#rsi) · [Appendix A](#appendix) · [Notation](#notation)

<a name="roadmap"></a>

## Reading Tracks

<img src="../../assets/figures/fig00_curriculum_map.svg" width="100%" alt="Hello Post-Training Curriculum Roadmap">

| Track | Chapters | Key exercises |
| :--- | :--- | :--- |
| Full course | [01–29](#foundations) and [Appendix A](#appendix) | 1–38 |
| RLVR | [03](#guide-3), [05](#guide-5), [07–12](#guide-7) | 12, 15, 20 |
| Agentic RL | [09](#guide-9), [18–26](#agents) | 31–37 |

Chapters and exercises have separate numbering. For example, Chapter 03 covers exercises 1–4. Run `POSTTRAINLAB_TARGET=exercises bash run-test 1` from the repository root to check your implementation of exercise 1. The [tests](../../tests/) and [reference solutions](../../reference/) use the same exercise numbers.

<a name="foundations"></a>

## I · Reinforcement Learning Foundations

[Example 01](../../examples/01_baseline_variance.py) compares gradient variance across baselines with the policy held fixed.

| Chapter | Reading focus | Exercises |
| :--- | :--- | :--- |
| [01 RL Fundamentals](part1-foundations/ch01_fundamentals.md) | Immediate rewards, discounted returns, and trajectory distributions | Reading |
| [02 Bellman Equations](part1-foundations/ch02_bellman.md) | Value recursion and terminal conditions | Reading |
| <a name="guide-3"></a>[03 Policy Gradients and Baselines](part1-foundations/ch03_policy_gradient_baselines.md) | Mean and variance of policy gradient estimates | <a name="exercise-1"></a>[1](../../exercises/01_returns.py) · <a name="exercise-2"></a>[2](../../exercises/02_response_log_probs.py) · <a name="exercise-3"></a>[3](../../exercises/03_reinforce.py) · <a name="exercise-4"></a>[4](../../exercises/04_reinforce_step.py) |
| [04 Value Functions, TD, and Actor-Critic](part1-foundations/ch04_value_td_actor_critic.md) | Bootstrapped TD targets and actor updates | [See 5](#exercise-5) |
| <a name="guide-5"></a>[05 Multi-Step Returns and GAE](part1-foundations/ch05_nstep_gae.md) | Bias and variance in multi-step estimation | <a name="exercise-5"></a>[5](../../exercises/05_gae.py) |

<a name="post-training"></a>

## II · LLM Post-Training

[Example 02](../../examples/02_rlvr_compare.py) compares token gradients under different length normalization and ratio clipping rules.

| Chapter | Reading focus | Exercises |
| :--- | :--- | :--- |
| [06 Mid-Training, SFT, and Evaluation](part2-post-training/ch06_sft_midtraining.md) | Prompt and response masks, Pass@k, and Maj@k | <a name="exercise-6"></a>[6](../../exercises/06_masked_sft.py) · <a name="exercise-7"></a>[7](../../exercises/07_sft_step.py) · <a name="exercise-8"></a>[8](../../exercises/08_post_training_metrics.py) |
| <a name="guide-7"></a>[07 PPO and KL Regularization](part2-post-training/ch07_ppo.md) | Ratios against the old policy and KL penalties against the reference | <a name="exercise-9"></a>[9](../../exercises/09_ppo.py) · <a name="exercise-10"></a>[10](../../exercises/10_kl_estimators.py) · <a name="exercise-11"></a>[11](../../exercises/11_ppo_step.py) · <a name="exercise-12"></a>[12](../../exercises/12_kl_gradients.py) |
| [08 Direct Preference Optimization (DPO)](part2-post-training/ch08_dpo.md) | Pairwise log probabilities relative to the reference policy | <a name="exercise-13"></a>[13](../../exercises/13_dpo.py) · <a name="exercise-14"></a>[14](../../exercises/14_dpo_step.py) |
| <a name="guide-9"></a>[09 GRPO and Group Baselines](part2-post-training/ch09_grpo.md) | Group standardization, leave-one-out baselines, and tied rewards | <a name="exercise-15"></a>[15](../../exercises/15_grpo.py) · <a name="exercise-16"></a>[16](../../exercises/16_grpo_step.py) · <a name="exercise-17"></a>[17](../../exercises/17_rloo_step.py) · <a name="exercise-18"></a>[18](../../exercises/18_reinforce_pp_step.py) · <a name="exercise-19"></a>[19](../../exercises/19_group_sampling.py) |
| [10 DAPO and Dr. GRPO](part2-post-training/ch10_dapo_drgrpo.md) | Dynamic sampling, asymmetric clipping, and fixed length budgets | <a name="exercise-20"></a>[20](../../exercises/20_rlvr_variants.py) · <a name="exercise-21"></a>[21](../../exercises/21_dapo_step.py) · <a name="exercise-22"></a>[22](../../exercises/22_dr_grpo_step.py) |
| [11 GSPO and Truncated Importance Sampling](part2-post-training/ch11_gspo.md) | Sequence ratios and sampling distribution corrections | [See 20](#exercise-20) · <a name="exercise-23"></a>[23](../../exercises/23_gspo_step.py) · [See 29](#exercise-29) |
| [12 CISPO](part2-post-training/ch12_cispo.md) | Capped importance weights and log-probability gradients | [See 20](#exercise-20) · <a name="exercise-24"></a>[24](../../exercises/24_cispo_step.py) |
| [13 On-Policy Distillation (OPD)](part2-post-training/ch13_opd.md) | Teacher feedback on prefixes sampled by the student | <a name="exercise-25"></a>[25](../../exercises/25_distillation.py) · <a name="exercise-26"></a>[26](../../exercises/26_opd_step.py) |
| [14 Multi-Teacher Distillation (MOPD)](part2-post-training/ch14_mopd.md) | Teacher routing and distribution aggregation | [See 25](#exercise-25) |
| [15 Data Curation and Curriculum Learning](part2-post-training/ch15_data_curriculum.md) | Prompt difficulty and within-group reward variation | [See 19](#exercise-19) |
| [16 Reward Design and Verifiers](part2-post-training/ch16_rewards_verifiers.md) | Reward model bias and verifier false positives | <a name="exercise-27"></a>[27](../../exercises/27_reward_model.py) · <a name="exercise-28"></a>[28](../../exercises/28_reward_model_step.py) |
| [17.1 RL Infra I: Memory and Rollout Engines](part2-post-training/ch17_rl_systems_infra.md) | Memory budgets, prefix reuse, long-tail decoding and sequence packing | |
| [17.2 RL Infra II: Parallelism and Async RL](part2-post-training/ch17b_rl_parallel_async.md) | Five parallelism axes, weight resharding, backpressure and version lag | |
| [17.3 RL Infra III: Mismatch and Sandboxes](part2-post-training/ch17c_rl_mismatch_sandboxes.md) | Off-policy correction, TIS-weighted PPO and sandbox fault attribution | <a name="exercise-29"></a>[29](../../exercises/29_rollout_correction.py) · <a name="exercise-30"></a>[30](../../exercises/30_off_policy.py) |

<a name="agents"></a>

## III · Agentic RL

[Example 03](../../examples/03_agentic_mask_effect.py) keeps tool output in context while excluding it from the policy loss.

| Chapter | Reading focus | Exercises |
| :--- | :--- | :--- |
| [18 POMDPs and Observation Masking](part3-agentic-rl/ch18_agentic_pomdp.md) | Actions and observations in context and in the loss | <a name="exercise-31"></a>[31](../../exercises/31_agentic_rollout.py) |
| [19 Environments and Verifiable Tasks](part3-agentic-rl/ch19_agentic_environments.md) | Environment feedback, success criteria, and error handling | <a name="exercise-32"></a>[32](../../exercises/32_agentic_step.py) |
| [20 Self-Play and World Models](part3-agentic-rl/ch20_agentic_selfplay_worldmodels.md) | Transition differences between simulated and real environments | Reading |
| [21 Cold Starts and Error Recovery](part3-agentic-rl/ch21_agentic_coldstart.md) | Collecting and filtering initial successful trajectories | <a name="exercise-33"></a>[33](../../exercises/33_agentic_replay.py) |
| [22 Multi-Turn Policy Optimization](part3-agentic-rl/ch22_agentic_mt_grpo.md) | Loss weighting by token, turn, and task | <a name="exercise-34"></a>[34](../../exercises/34_agentic_objectives.py) · <a name="exercise-35"></a>[35](../../exercises/35_agentic_diagnostics.py) |
| [23 Step-Level Credit Assignment](part3-agentic-rl/ch23_agentic_tree_gigpo.md) | Within-tree comparisons in Tree-GRPO and same-state comparisons in GiGPO | <a name="exercise-36"></a>[36](../../exercises/36_agentic_credit.py) |
| [24 Turn-Level Value Estimation](part3-agentic-rl/ch24_agentic_vapo_vineppo.md) | Bootstrapping at truncation and estimating values from branches | <a name="exercise-37"></a>[37](../../exercises/37_agentic_values.py) |
| [25 Replaying Rare Successes](part3-agentic-rl/ch25_agentic_replay_hybrid.md) | Distribution shift between replay data and the current policy | [See 33](#exercise-33) |
| [26 Context Management and Test-Time Scaling](part3-agentic-rl/ch26_agentic_context_scaling.md) | History compression and inference budget allocation | Reading |

<a name="rsi"></a>

## IV · Recursive Self-Improvement

[Example 04](../../examples/04_search_distill_loop.py) compares search coverage on training prompts with held-out Pass@1 without search after distillation.

| Chapter | Reading focus | Exercises |
| :--- | :--- | :--- |
| [27 Outer-Loop Policy Iteration](part4-rsi/ch27_rsi_rl_foundations.md) | Candidate generation, policy updates, and cost-matched controls | [See 38](#exercise-38) |
| [28 Search, Distillation, and Self-Evolution](part4-rsi/ch28_rsi_search_distill_evolution.md) | Verified samples and per-prompt weights | <a name="exercise-38"></a>[38](../../exercises/38_search_distill.py) |
| [29 Model Collapse and Independent Evaluation](part4-rsi/ch29_rsi_grounding_limits.md) | Training coverage and held-out evaluation without search | [See 38](#exercise-38) |

<a name="appendix"></a>

## Appendix A · Theory

| Chapter | Reading focus | Exercises |
| :--- | :--- | :--- |
| [Objectives, Gradients, and KL](appendix/appendix_a_theoretical_synthesis.md) | KL estimator values, gradients, and stop-gradient operations | [See 12](#exercise-12) |

<a name="notation"></a>

## Notation

| Symbol | Meaning |
| :--- | :--- |
| $\mathcal{S}, \mathcal{A}, \mathcal{O}$ | State, action and observation spaces |
| $\tau, H$ | Trajectory and horizon |
| $\pi_{\theta}, \pi_{\theta_{\mathrm{old}}}$ | Current policy and pre-update snapshot |
| $\pi_{\beta}, \pi_{\mathrm{ref}}$ | Behavior policy that sampled the data and reference policy for KL regularization |
| $G_t, \delta_t$ | Return from time t and one-step TD error |
| $V^\pi(s), Q^\pi(s,a)$ | State value and action value |
| $A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)$ | Advantage relative to the state baseline |
| $r_t(\theta)$ | PPO probability ratio for the same action under the current and old policies |
| $D_{\mathrm{KL}}(p \parallel q)$ | KL divergence from p to q, with expectation under p |
| $\mathrm{sg}[x]$ | Keep the value but stop the gradient, as in `x.detach()` |
| $m_{i,t}$ | Action mask: zero excludes a loss term, not the token from context |
| $G, L_i$ | Draws per prompt in group methods and valid action tokens in response i |

## Acknowledgments

We thank the authors and contributors of [Datawhale `hello-agents`](https://github.com/datawhalechina/hello-agents) (《从零开始构建智能体》). Their work inspired the name Hello Post-Training and our approach to pairing an open-source textbook with hands-on programming exercises.
