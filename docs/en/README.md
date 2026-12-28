# Hello Post-Training · English Tutorial

[Course home](../../README_EN.md) · [中文教程](../zh/README.md) · [Quick start](../../README_EN.md#run-tests)

**Follow a single answer through training.** First decide which action earned the reward. Then write the loss, let the model call a tool and check whether it can solve a new problem without help.

[Foundations](#foundations) · [Post-training](#post-training) · [Agentic RL](#agents) · [Self-improvement](#rsi) · [Appendix A](#appendix) · [Notation](#notation)

<a name="roadmap"></a>

<img src="../../assets/figures/fig00_curriculum_map.svg" width="100%" alt="Hello Post-Training Curriculum Roadmap">

## Choose a starting point

| Track | Read | Practice | Check your understanding |
| :--- | :--- | :--- | :--- |
| **A · Full course** | [01–29](#foundations) + [Appendix A](#appendix) | 1–38 | Explain one update from reward to gradient. |
| **B · Interviews and RLVR** | [03](#guide-3), 05, [07–12](#guide-7) | 12, 15, 20 | Compare KL, group baselines and clipping on the same tokens. |
| **C · Agentic RL** | [09](#guide-9), [18–26](#agents) | 31–37 | Trace credit through a tool interaction. |

Chapter numbers and exercise numbers are separate. Chapter 03 uses exercises 1–4. **Revisit** means a new question about an existing implementation, not another assignment.

> [!TIP]
> **Try one study cycle.** Predict the answer to the checkpoint question, work a two-row example by hand, then implement the exercise. Run `POSTTRAINLAB_TARGET=exercises bash run-test 1` from the repo root, replacing 1 with the exercise number. Compare with the [worked solutions](../../reference/) only after checking the [tests](../../tests/).

<a name="foundations"></a>

## I · RL foundations

[Demo 01 · Baselines](../../examples/01_baseline_variance.py) · Compare gradient variance while holding the expected gradient fixed.

| Chapter | Checkpoint question | Exercises |
| :--- | :--- | :--- |
| [01 RL Fundamentals](part1-foundations/ch01_fundamentals.md) | Can identical immediate rewards lead to different returns? | Reading |
| [02 Bellman Equations](part1-foundations/ch02_bellman.md) | Do you bootstrap at a true terminal? | Reading |
| <a name="guide-3"></a>[03 Policy Gradients and Baselines](part1-foundations/ch03_policy_gradient_baselines.md) | Why can a baseline leave the mean unchanged? | [1](../../exercises/01_returns.py) · [2](../../exercises/02_response_log_probs.py) · [3](../../exercises/03_reinforce.py) · [4](../../exercises/04_reinforce_step.py) |
| [04 Value Functions, TD, and Actor-Critic](part1-foundations/ch04_value_td_actor_critic.md) | Which part of the TD target is estimated? | [Revisit 5](../../exercises/05_gae.py) |
| [05 Multi-Step Returns and GAE](part1-foundations/ch05_nstep_gae.md) | When does GAE reduce to return minus baseline? | [5](../../exercises/05_gae.py) |

<a name="post-training"></a>

## II · LLM post-training

[Demo 02 · Clipping](../../examples/02_rlvr_compare.py) · Follow two outlier tokens through different objectives.

| Chapter | Checkpoint question | Exercises |
| :--- | :--- | :--- |
| [06 Mid-Training, SFT, and Evaluation](part2-post-training/ch06_sft_midtraining.md) | Does a prompt enter attention, loss or both? | [6](../../exercises/06_masked_sft.py) · [7](../../exercises/07_sft_step.py) · [8](../../exercises/08_post_training_metrics.py) |
| <a name="guide-7"></a>[07 PPO and KL Regularization](part2-post-training/ch07_ppo.md) | Which policy anchors clipping? Which anchors KL? | [9](../../exercises/09_ppo.py) · [10](../../exercises/10_kl_estimators.py) · [11](../../exercises/11_ppo_step.py) · [12](../../exercises/12_kl_gradients.py) |
| [08 Direct Preference Optimization (DPO)](part2-post-training/ch08_dpo.md) | What happens if you swap the preference pair? | [13](../../exercises/13_dpo.py) · [14](../../exercises/14_dpo_step.py) |
| <a name="guide-9"></a>[09 GRPO and Group Baselines](part2-post-training/ch09_grpo.md) | What gradient remains when all siblings pass? | [15](../../exercises/15_grpo.py) · [16](../../exercises/16_grpo_step.py) · [17](../../exercises/17_rloo_step.py) · [18](../../exercises/18_reinforce_pp_step.py) · [19](../../exercises/19_group_sampling.py) |
| [10 DAPO and Dr. GRPO](part2-post-training/ch10_dapo_drgrpo.md) | Double a response’s length. Which denominator changes? | [20](../../exercises/20_rlvr_variants.py) · [21](../../exercises/21_dapo_step.py) · [22](../../exercises/22_dr_grpo_step.py) |
| [11 GSPO and Truncated Importance Sampling](part2-post-training/ch11_gspo.md) | Can averaging hide a token ratio spike? | [Revisit 20](../../exercises/20_rlvr_variants.py) · [23](../../exercises/23_gspo_step.py) · [Revisit 29](../../exercises/29_rollout_correction.py) |
| [12 CISPO](part2-post-training/ch12_cispo.md) | Why can a clipped weight still pass a gradient? | [Revisit 20](../../exercises/20_rlvr_variants.py) · [24](../../exercises/24_cispo_step.py) |
| [13 On-Policy Distillation (OPD)](part2-post-training/ch13_opd.md) | Which prefix does the teacher see after a student error? | [25](../../exercises/25_distillation.py) · [26](../../exercises/26_opd_step.py) |
| [14 Multi-Teacher Distillation (MOPD)](part2-post-training/ch14_mopd.md) | Is averaging probabilities the same as averaging log probabilities? | [Revisit 25](../../exercises/25_distillation.py) |
| [15 Data Curation and Curriculum Learning](part2-post-training/ch15_data_curriculum.md) | Should you discard every all-failure group? | [Revisit 19](../../exercises/19_group_sampling.py) |
| [16 Reward Design and Verifiers](part2-post-training/ch16_rewards_verifiers.md) | Does a higher pass rate imply fewer false positives? | [27](../../exercises/27_reward_model.py) · [28](../../exercises/28_reward_model_step.py) |
| [17 Rollout Engines and Async RL](part2-post-training/ch17_rl_systems_infra.md) | Why can identical weights yield different log probabilities? | [29](../../exercises/29_rollout_correction.py) · [30](../../exercises/30_off_policy.py) |

<a name="agents"></a>

## III · Agentic RL

[Demo 03 · Observation masking](../../examples/03_agentic_mask_effect.py) · Keep a tool result in context but out of the loss.

| Chapter | Checkpoint question | Exercises |
| :--- | :--- | :--- |
| [18 POMDPs and Observation Masking](part3-agentic-rl/ch18_agentic_pomdp.md) | Whose action is a tool error? | [31](../../exercises/31_agentic_rollout.py) |
| [19 Environments and Verifiable Tasks](part3-agentic-rl/ch19_agentic_environments.md) | Which failures can the checker detect? | [32](../../exercises/32_agentic_step.py) |
| [20 Self-Play and World Models](part3-agentic-rl/ch20_agentic_selfplay_worldmodels.md) | Where do the simulator and the real environment diverge? | Reading |
| [21 Cold Starts and Error Recovery](part3-agentic-rl/ch21_agentic_coldstart.md) | What can you replay before the first success? | [33](../../exercises/33_agentic_replay.py) |
| [22 Multi-Turn Policy Optimization](part3-agentic-rl/ch22_agentic_mt_grpo.md) | Do equally weighted turns give each token equal weight? | [34](../../exercises/34_agentic_objectives.py) · [35](../../exercises/35_agentic_diagnostics.py) |
| [23 Step-Level Credit Assignment](part3-agentic-rl/ch23_agentic_tree_gigpo.md) | What baseline should sibling branches share? | [36](../../exercises/36_agentic_credit.py) |
| [24 Turn-Level Value Estimation](part3-agentic-rl/ch24_agentic_vapo_vineppo.md) | Which value bootstraps a truncated turn? | [37](../../exercises/37_agentic_values.py) |
| [25 Replaying Rare Successes](part3-agentic-rl/ch25_agentic_replay_hybrid.md) | Does an old success still represent today’s policy? | [Revisit 33](../../exercises/33_agentic_replay.py) |
| [26 Context Management and Test-Time Scaling](part3-agentic-rl/ch26_agentic_context_scaling.md) | Spend the budget on more history or another try? | Reading |

<a name="rsi"></a>

## IV · Recursive self-improvement

[Demo 04 · Search and distillation](../../examples/04_search_distill_loop.py) · Compare training coverage with unaided held-out Pass@1.

| Chapter | Checkpoint question | Exercises |
| :--- | :--- | :--- |
| [27 Outer-Loop Policy Iteration](part4-rsi/ch27_rsi_rl_foundations.md) | How do you cost-match a frozen control? | [Revisit 38](../../exercises/38_search_distill.py) |
| [28 Search, Distillation, and Self-Evolution](part4-rsi/ch28_rsi_search_distill_evolution.md) | How much weight does a prompt with three passes get? | [38](../../exercises/38_search_distill.py) |
| [29 Model Collapse and Independent Evaluation](part4-rsi/ch29_rsi_grounding_limits.md) | Does rising coverage mean the student learned? | [Revisit 38](../../exercises/38_search_distill.py) |

<a name="appendix"></a>

## Appendix A · Objectives and gradients

Use the same two logits to check three objectives. Compare values first, then gradients.

| Chapter | Checkpoint question | Exercises |
| :--- | :--- | :--- |
| [Appendix A Objectives, Gradients, and KL](appendix/appendix_a_theoretical_synthesis.md) | Which detach changes the KL gradient? | [Revisit 12](../../exercises/12_kl_gradients.py) |

<a name="notation"></a>

## Notation cheat sheet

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

**Reading a new loss?** Label the sampling policy, circle the valid positions, write down the denominator and mark each frozen term. If two losses agree, compare gradients before concluding that the updates match.

**Acknowledgments & further reading** · Thank you to the team behind [Datawhale `hello-agents`](https://github.com/datawhalechina/hello-agents) (《从零开始构建智能体》) for inspiring this tutorial. Pair it with Chapter 18: build a tool-calling loop, then mark which tokens should contribute to the policy loss.

[Run the four demos](../../examples/README.md) · [Papers and code](../../ALGORITHMS.md) · [Back to the roadmap](#roadmap)
