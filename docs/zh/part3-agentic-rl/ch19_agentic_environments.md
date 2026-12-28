**简体中文** · [English](../../en/part3-agentic-rl/ch19_agentic_environments.md) · [教程目录](../README.md) · [仓库主页](../../../README.md)

# 第 19 章 · 交互环境与可验证任务

> [!NOTE]
> **核心问题**：同一补丁两次得分不同，问题出在重置、执行还是评分？
>
> **学习目标**：设计隔离验证回路，计算误判对梯度的影响，完成跨轮更新。
>
> **先修与练习**：第 16、18 章与练习 31b；练习 32。
>
> **预计用时**：40 分钟。

## 1. 为什么需要它？一个真实场景

两个智能体拿到同一条工单。第一个写完补丁却超时了。第二个在同一目录启动，一行没改就通过了测试。**奖励到底衡量了什么？** 重置不彻底，即使测试完全准确，也会把功劳记到错误的行为上。

先不改训练器。把第二个智能体的第一条命令放到干净快照里重跑，它又失败了。再对比两次启动时的文件差异，第一份补丁赫然在列。这里缺的是一条便宜的对照：**什么也不改，能不能过？**

一个可验证环境（Verifiable Environment）要让动作能改变结果，观测能指导决策，不同尝试的得分可以比较。先扩题量再检查这些条件，错误也会一起放大。

## 2. 一图看懂与直觉推导

```mermaid
flowchart TD
    S["冻结快照"] --> W["每次独立重置"] --> A["动作：修改或测试"]
    A --> E["沙箱执行"]
    E --> O["公开诊断与退出码"] --> A
    E -->|"提交"| V["隔离测试：核验终态与轨迹"]
    H["隐藏用例与参考数据"] --> V
    V --> R["奖励：通过 1，失败 0"]
```

从得分逆着箭头看：提交可以改变被评判的文件，却不能改评分标准。一次有用的失败会说 `column user_id missing`，而不只说 `failed`。这能缩小下一次查询范围，又不必泄露隐藏答案。

**做一次空操作对照。** 四个工作区中只有一个真的修好了代码，另一个沿用了它的文件。记录得到 `[1,1,0,0]`，均值 0.50。换回独立快照、重放相同动作后得到 `[1,0,0,0]`，均值 0.25。一次泄漏连另外两条失败轨迹的组基线也改了。

## 3. 核心数学与算法拆解

### 五项约定

```math
\mathcal{I}=(x,s_0^{\mathrm{env}},\mathcal{T}_{\mathcal{E}},
\mathcal{O}_{\mathcal{E}},V),\qquad V(s_T^{\mathrm{env}},\tau)\in\lbrace0,1\rbrace.
```

指令和快照确定起点。转移核描述什么变了，观测核描述看到了什么。两者未必同步：数据库写入可能成功了，但回复超时。

1. 核验真实结果，不能把“已完成”当证据。
2. 拆分 $s=(s^{\mathrm{work}},s^{\mathrm{ver}})$。隐藏评分数据不可读，每个允许的动作还要满足下面的写保护条件。
3. 低成本地把 $G$ 次尝试重置到相同快照，另行控制或记录外部随机性。
4. 诊断信息要足以区分可恢复的错误。
5. 工具应提供题面没有、又能影响最优决策的信息。若查询只回显题面，策略很难学到何时值得排查。

```math
\mathcal{T}_{\mathcal{E}}((s')^{\mathrm{ver}}=s^{\mathrm{ver}}\mid s,a)=1
\qquad \forall a\in\mathcal{A}.
```

| 领域 | 如何取证 | 独立核验 | 期望行为 |
| --- | --- | --- | --- |
| 编程 | 搜文件、修改、运行测试 | 隐藏集成测试 | 检验调试假设 |
| 研究 | 搜索、抓取、计算 | 精确答案或逐项核对引用 | 多跳交叉验证 |
| 系统与工具 | GUI、API、SQL | 数据库、DOM 或文件差异 | 纠错且不误改其他状态 |

### 评分噪声怎样改变梯度

假设误判率只取决于真实二元结果 $R^{\star}$：成功被判失败的概率为 $\alpha$，失败被判成功的概率为 $\beta$。给定轨迹，可以把两种情况写在一起：

```math
q=\mathbb{E}[\tilde{R}\mid\tau]=(1-\alpha)R^{\star}+\beta(1-R^{\star})
=(1-\alpha-\beta)R^{\star}+\beta.
```

代入真实成功与失败，分别得到 $1-\alpha$ 和 $\beta$。两者之差决定真实改进还能被看到多少。

记 $S=\nabla_\theta\log P_\theta(\tau\mid x)$。因为 $\sum_\tau\nabla_\theta P_\theta(\tau\mid x)=\nabla_\theta 1$，得分向量均值为零。先对评分器的随机性取平均：

```math
\mathbb{E}[\tilde{R} S]=\mathbb{E}[qS]
=(1-\alpha-\beta)\nabla_\theta J^{\star}+\beta\mathbb{E}[S]
=(1-\alpha-\beta)\nabla_\theta J^{\star}.
```

上式只说平均方向。重复给同一条轨迹打分，分数仍是伯努利变量：

```math
\mathrm{Var}(\tilde{R}\mid\tau)=q(1-q)
=\alpha(1-\alpha)R^{\star}+\beta(1-\beta)(1-R^{\star}).
```

取 $\alpha=0.2,\beta=0.1$，真实通过率从 0.4 升至 0.6，观测值却只从 0.38 升至 0.52。差距缩到七成，单次评分仍有波动。若 $\alpha+\beta=1$，信号消失；若超过 1，方向反转。

### 用执行结果筛题

挖掘历史补丁时，在两个快照上分别跑两套测试。新增测试要暴露原缺陷（`FAIL_TO_PASS`），原有回归测试要一直通过（`PASS_TO_PASS`）。修复前就通过的新测试无法证明修复有效。

```math
(V_{\mathrm{new}}(s_{\mathrm{pre}}),V_{\mathrm{new}}(s_{\mathrm{post}}))=(0,1),
\quad (V_{\mathrm{reg}}(s_{\mathrm{pre}}),V_{\mathrm{reg}}(s_{\mathrm{post}}))=(1,1).
```

反向合成可以从唯一答案出发，逐跳移除证据，看能否走捷径；也可以给通过测试的代码引入语义错误，按失败日志写工单。开放任务既要核对必改项，也要核对不该动的部分；文章评分则要为每条标准找到证据。

## 4. 工程实战与常见踩坑

- [ ] 在干净快照上运行空操作和已知修复，两者应当一败一胜。
- [ ] 把公开诊断和隐藏判据分开，检查日志中是否带出了参考答案。
- [ ] 对超时先查实际状态：写入若已成功，盲目重试可能重复写入。

> [!WARNING]
> 若长解更容易超时，误判率就依赖轨迹，不能再把偏移一概当成常数，策略可能因此偏爱短解。上面的推导针对原始奖励梯度，不能直接套到任意标准化优势上。

> [!TIP]
> 先对同一份提交重复评分，再从新快照回放相同动作。前者单查评分器，后者还检查重置与工具行为。

## 5. 动手实现与互动自测

### 练习 32：从沙箱回放到一次更新

[32_agentic_step.py](../../../exercises/32_agentic_step.py) · [测试](../../../tests/test_32_agentic_step.py) · [参考实现](../../../reference/32_agentic_step.py)

```python
def agentic_batch_step(actor, optimizer, envs, collect, generator, *,
                       max_turns, max_action_tokens, gamma=1., bootstrap=None): ...
```

1. **采集。** 两个上限都必须为正，否则抛出 `ValueError`。把 31b 的 `collect_span_batch` 传作 `collect`，在 `no_grad` 下调用 `collect(envs, policy, max_turns)`。环境返回非空观测元组。每轮从完整历史开始，用 `torch.multinomial` 和传入的 `generator` 逐 token 自回归采样，直到采到 0（保留）或达到动作长度上限。EOS 只结束动作，环境标志和轮预算决定整局何时停止。
2. **倒推。** 仅对截断行，在最后观测之后用去填充的完整元组调用 `bootstrap(history_tuple)` 取得标量续值；未提供时为零。真正终止时直接取零，不调用它。按 `turn_mask` 跳过填充轮，填充回报为零。
3. **更新。** 每轮折扣一次，按 `turn_ids` 将同一回报广播给该轮所有动作 token。整批回放一次：将 `input_ids[:, :-1]` 和 `attention_mask=attention[:, :-1]` 传给 actor，输出直接对齐 `input_ids[:, 1:]` 和 `action_mask[:, 1:]`。只取动作，先在轨迹内求和再按批平均。反传、更新一次，返回 `(batch, returns, loss)`，后两者是脱离计算图的 `[B,K]` 张量和标量。

令 $k(t)$ 表示动作 token 所属的轮次。末轮之后的续值只用来启动倒推，不写入填充位。最小化：

```math
G_{i,k}=r_{i,k}+\gamma G_{i,k+1},\qquad
L=-\frac{1}{B}\sum_i\sum_{t:m_{i,t}=1}G_{i,k(t)}\log\pi_\theta(z_{i,t}\mid z_{i,\lt t}).
```

对照测试，取 $\gamma=0.5$。第一行奖励 `[1,2]` 后终止，回报 `[2,2]`，第一轮两个 token 都拿 2。第二行奖励 3 后截断，`bootstrap((1,0,2))` 返回 4，故回报为 `[5,0]`。这里的 0 是填充轮，不是又走了一轮。

```bash
POSTTRAINLAB_TARGET=exercises bash run-test 32
```

### 互动自测

**自测 1。** 为什么只读的隐藏测试文件仍可能泄题？

<details>
<summary>查看解答</summary>

只读只能防篡改。若能读出预期输出，就可能直接照抄而不修复一般情形。评分器需要独立的读取边界。

</details>

**自测 2。** 期望梯度为零时，评分器还能产生有成有败的组吗？举一组误判率。

<details>
<summary>查看解答</summary>

可以。令误报率和漏报率都为 0.5，每次独立抛硬币。两次一成一败的概率为 0.5，得分却与真实结果无关。

</details>

**自测 3。** 一条终止轨迹有两轮，回报为 3、4，动作长度为 2、1。若词表大小为 5 且分布均匀，单条轨迹的损失是多少？

<details>
<summary>查看解答</summary>

三个位置的权重依次是 3、3、4。每个位置的负对数概率是 $\log 5$，所以答案是 $10\log 5$。这里既不除以 3 个 token，也不除以 2 轮。

</details>

## 6. 本章小结与延伸阅读

- 每次独立重置才能把得分归给本次动作。
- 固定误判率会缩放期望梯度，混合组未必含有能力信号。
- 动作 EOS、轮预算、真正终止分别控制不同的边界。

验证器可信了，题库却被做完了。第 20 章让出题者寻找下一道值得花沙箱时间的题。

[ReAct](https://arxiv.org/abs/2210.03629) · [REINFORCE](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf) · [ALGORITHMS.md](../../../ALGORITHMS.md)

---

[上一章 · 18](ch18_agentic_pomdp.md) · [教程目录](../README.md) · [下一章 · 20](ch20_agentic_selfplay_worldmodels.md)
