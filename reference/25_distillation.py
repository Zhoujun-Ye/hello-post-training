"""25. 在策略蒸馏与教师路由 / On-Policy Distillation and Teacher Routing

Tutorial ZH: [第 13 章](../docs/zh/part2-post-training/ch13_opd.md)
Tutorial EN: [Chapter 13](../docs/en/part2-post-training/ch13_opd.md)
Tutorial ZH: [第 14 章](../docs/zh/part2-post-training/ch14_mopd.md)
Tutorial EN: [Chapter 14](../docs/en/part2-post-training/ch14_mopd.md)

概览：在学生前缀上比较局部与序列信号，再按领域选择教师。
Overview: Compare local and sequence credit on student prefixes and route teachers by domain.

测试 / Test: POSTTRAINLAB_TARGET=exercises bash run-test 25
参考解 / Solution: POSTTRAINLAB_TARGET=reference bash run-test 25
"""

import torch


def opd_reverse_kl(student_logits, teacher_logits, mask, ids=None):
    """比较局部反向 KL 的采样值与精确值。 / Compare sampled and exact local reverse KL.

    公式与步骤 / Formula & Steps
        固定学生前缀，按 ids 取学生与教师对数概率 s、t。
        On fixed student prefixes, gather student and teacher log-probs s and t at sampled ids.
        采样值 / Sampled KL: mean_valid(s - t).
        策略梯度代理损失 / REINFORCE loss: -mean_valid(s * (t - s).detach()).
        无 ids 时遍历词表。 / With ids=None, compute exact vocabulary KL:
        mean_valid(sum_v p_student(v) * (log p_student(v) - log p_teacher(v))).

    参数与形状 / Args & Shapes
        student_logits, teacher_logits: 对齐的 / aligned [B,T,V]; mask: bool [B,T].
        ids: 可选，当前学生策略采样的编号 / optional on-policy student IDs [B,T].

    返回 / Returns
        有效词元平均标量损失。 / Scalar loss averaged over valid tokens.

    约束与边界 / Rules & Edge Cases
        至少一个有效词元；冻结教师。 / Require at least one valid token and freeze the teacher.

    提示 / Hint
        前向返回采样 KL，反向使用策略梯度。 / Return sampled KL with the REINFORCE gradient.
    """
    student_log_probs = student_logits[mask].float().log_softmax(dim=-1) # [N, V]
    teacher_log_probs = teacher_logits.detach()[mask].float().log_softmax(dim=-1) # [N, V]

    if ids is None:
        student_probs = student_log_probs.exp() # [N, V]
        kl_per_token = (student_probs * (student_log_probs - teacher_log_probs)).sum(dim=-1) # [N]
        return kl_per_token.mean()

    sampled_ids = ids[mask].unsqueeze(-1) # [N, 1], N = number of valid tokens
    student_logp = student_log_probs.gather(-1, sampled_ids).squeeze(-1)  # [N]
    teacher_logp = teacher_log_probs.gather(-1, sampled_ids).squeeze(-1)  # [N]

    advantages = (teacher_logp - student_logp).detach()
    sampled_kl = -advantages.mean()
    policy_loss = -(student_logp * advantages).mean()
    # The parenthesized term is zero in forward but carries the policy gradient.
    return sampled_kl + (policy_loss - policy_loss.detach())


@torch.no_grad()
def mopd_token_advantages(old, input_ids, teachers, teacher_ids, mask):
    """先按领域路由，再由冻结教师打分。 / Route by domain before scoring.

    公式与步骤 / Formula & Steps
        按 teacher_ids 分组，教师只给本组打分。恢复原行序后，逐动作计算教师减旧学生。
        Group by teacher_ids, score each group, restore row order, then subtract old.

    参数与形状 / Args & Shapes
        input_ids: 学生完整轨迹 / student rollouts [B,T+1]; teacher_ids: integer [B] in [0, len(teachers)).
        teachers[d](ids): 输入 [N,T+1]，返回后 T 个词元在各自前缀下的对数概率 [N,T]。
        Each scorer maps [N,T+1] to log-probs for ids[:,1:] given their prefixes, matching old's dtype and device.
        old: 旧学生对数概率 / old student log-probs [B,T]; mask: bool [B,T] (动作 / actions).

    返回 / Returns
        按原行序返回脱图的局部权重，非动作置零。 / Detached local weights [B,T], zero on non-actions.

    约束与边界 / Rules & Edge Cases
        禁用梯度，每位教师只对分到的样本调用一次，跳过空组。
        Under no_grad, call each active scorer once on its own rows only. Skip empty groups.
    """
    chosen = torch.empty_like(old)
    for d in teacher_ids.unique().tolist():
        rows = teacher_ids == d
        chosen[rows] = teachers[d](input_ids[rows])
    return opd_token_advantages(old, chosen, mask)


@torch.no_grad()
def opd_token_advantages(old, teacher, mask):
    """计算局部 OPD 权重。 / Compute local OPD weights.

    公式与步骤 / Formula & Steps
        同一学生前缀下，逐动作计算教师减学生。 / At matching student prefixes, use teacher - old for each sampled action.

    参数与形状 / Args & Shapes
        old, teacher: 旧学生与冻结教师的词元对数概率 [B,T]。
        Old student and frozen teacher token log-probs [B,T]; mask: bool [B,T] (动作 / actions).

    返回 / Returns
        脱离计算图的动作权重 [B,T]。 / Detached action weights [B,T].

    约束与边界 / Rules & Edge Cases
        非动作置零，两端均不反传。 / Zero non-actions; neither input receives gradients.

    提示 / Hint
        只看当前动作，不累加未来回报。 / Use the current gap, not reward-to-go.
    """
    return (teacher - old).masked_fill(~mask, 0)


@torch.no_grad()
def opd_sequence_advantages(old, teacher, mask):
    """计算序列反向 KL 的上升权重。 / Compute credit for sequence reverse-KL ascent.

    公式与步骤 / Formula & Steps
        在新采样的学生轨迹上，从 t 开始累加教师减学生的动作差值。
        On fresh student trajectories, sum teacher - old over actions at or after t.

    参数与形状 / Args & Shapes
        old, teacher: 采样词元对数概率 / sampled-token log-probs [B,T]; mask: bool [B,T]，标记动作 / marks actions.

    返回 / Returns
        脱离计算图的后续回报 [B,T]。 / Detached return-to-go [B,T].

    约束与边界 / Rules & Edge Cases
        跳过观测但不截断轨迹，观测处置零。 / Skip observations without ending the trace; output zero there.

    提示 / Hint
        不要让观测处的 NaN 影响之前的动作。 / Masked NaNs must not contaminate earlier actions.
    """
    gaps = opd_token_advantages(old, teacher, mask)
    # Observations contribute zero but do not break the suffix sum.
    return gaps.flip(-1).cumsum(-1).flip(-1).masked_fill(~mask, 0)


@torch.no_grad()
def hybrid_advantages(outcome, local, mask, weight):
    """融合 RLVR 与局部 OPD。 / Combine RLVR and local OPD credit.

    公式与步骤 / Formula & Steps
        每个动作共享结果分，再加局部项。 / For actions, use outcome + weight * local.

    参数与形状 / Args & Shapes
        outcome: 已中心化 / already centered [B]; local, bool mask: [B,T]; weight: 标量 / scalar.

    返回 / Returns
        脱离计算图的混合优势 [B,T]。 / Detached hybrid advantages [B,T].

    约束与边界 / Rules & Edge Cases
        非动作即使含 NaN 也置零。 / Zero non-actions even when local scores are NaN.

    提示 / Hint
        结果相同的回答仍可得到不同权重。 / Local gaps can distinguish responses with identical outcomes.
    """
    return (outcome[:, None] + weight * local).masked_fill(~mask, 0)
