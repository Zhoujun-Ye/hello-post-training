"""31. 多轮采样与动作掩码 / Multi-Turn Rollouts and Action Masks

Tutorial ZH: [第 18 章](../docs/zh/part3-agentic-rl/ch18_agentic_pomdp.md)
Tutorial EN: [Chapter 18](../docs/en/part3-agentic-rl/ch18_agentic_pomdp.md)

概览 / Overview
保留完整交互历史，同时区分策略生成的动作和环境返回的观测。
Keep the full interaction history while distinguishing policy actions from environment observations.

测试 / Test
    POSTTRAINLAB_TARGET=exercises bash run-test 31
"""

from torch import Tensor

from exercises._agentic_types import Environment, Policy, Rollout


def collect_rollout(env: Environment, policy: Policy, max_turns: int) -> Rollout:
    """在内存环境中采集一条轨迹。 / Collect one episode in memory.

    公式与步骤 / Formula & Steps:
        重置一次。每轮把初始观测和此前所有动作、观测对组成不可变元组交给策略，再执行动作。
        Reset once. At each turn pass the full immutable tuple (initial observation, then all
        action/observation pairs) to policy. Record the transition before checking for a stop.

    参数与形状 / Args & Shapes:
        env.step(action) 返回观测、奖励、终止和截断标志；policy 从历史选动作，max_turns 限制轮数。
        env.step returns (observation, reward, terminated, truncated); policy maps history to
        an action ID. max_turns is the integer action budget.

    返回 / Returns:
        Rollout 含初始观测、有序轮次和两个标志。 / Rollout with initial observation, ordered
        Turn(action, observation, reward) records including the last one, and both flags.

    约束与边界 / Rules & Edge Cases:
        max_turns < 1 时在重置前抛出 ValueError。任一标志或预算耗尽即停。
        真实终止优先；若未终止就耗尽预算，则记为截断。
        Raise ValueError before reset for max_turns < 1. Stop on either flag or budget exhaustion.
        Termination overrides truncation; exhausting the budget without termination is truncation.

    提示 / Hint:
        仅用给定环境和策略，不调用外部工具。 / Use only the supplied env and policy, never external tools.
    """
    raise NotImplementedError("TODO 31a: multi-turn rollout")


def action_mask(roles: Tensor) -> Tensor:
    """标出策略采样的位置。 / Mark policy-sampled tokens.

    公式与步骤 / Formula & Steps:
        仅角色 1 参与训练。 / Select role 1 only.

    参数与形状 / Args & Shapes:
        roles：整数角色编号 [B,T]。 / roles: integer role IDs [B,T].

    返回 / Returns:
        与输入对齐的布尔掩码。 / A bool [B,T] mask aligned with the input.

    约束与边界 / Rules & Edge Cases:
        排除提示或控制符 0、工具观测 2 和填充 3。 / Exclude prompt/control (0), tool observations
        (2) and padding (3).

    提示 / Hint:
        按来源判断，采样得到的 EOS 也是动作。 / A sampled EOS is still an action.
    """
    raise NotImplementedError("TODO 31b: observation/action mask")


def collect_span_batch(envs, policy, max_turns):
    """采集并右填充多条变长轨迹。 / Collect and right-pad variable-length trajectories.
    每个环境返回非空 token 元组，策略接收完整扁平历史元组，返回非空动作元组。
    Use the same stop rules as collect_rollout. reset and observations are nonempty ID tuples.
    Pass each nonempty policy action tuple intact to env.step. Keep the final observation.
    返回字典 / Return a dict padded to longest history L and most turns K in this batch:
    input_ids [B,L] pad 0, roles [B,L] (0 prompt, 1 action, 2 observation, 3 padding),
    bool attention_mask and action_mask [B,L], turn_ids [B,L] (zero-based on actions, -1 elsewhere),
    rewards float [B,K] pad 0, bool turn_mask [B,K], terminated and truncated bool [B].
    若环境列表为空、轮数不足 1 或片段为空则报错。 / Reject empty batches/spans or max_turns < 1.
    """
    raise NotImplementedError("TODO 31c: collect_span_batch")
