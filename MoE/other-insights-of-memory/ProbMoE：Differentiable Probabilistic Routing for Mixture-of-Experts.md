文章链接：http://arxiv.org/abs/2606.01509

## 问题

传统 MoE 通过 Router 对 Expert 打分，再使用 Top-k 选择固定数量的 Expert。但 Top-k 是离散操作，无法直接通过反向传播优化专家选择过程。传统训练通常将 Top-k 选择视为固定结果，只通过 Softmax 权重传播梯度，导致 Router 缺少关于其他候选 Expert 组合的有效学习信号。

这会产生两个问题：
1. 专家利用率低： Router 的学习信号主要来自已经选中的 Expert，其他候选 Expert 缺少充分参与竞争的机会，容易导致路由分布越来越集中，少数 Expert 占据大量流量，其他 Expert 利用不足。
2. 计算资源分配不合理： 传统 MoE 固定每个 Token 激活的 Expert 数量，但不同 Token 的复杂程度不同。简单 Token 可能不需要这么多 Expert，而复杂 Token 可能需要更多 Expert，固定 Top-k 无法根据 Token 的实际需求调整计算资源。
此前的方法主要通过 Straight-Through Estimator、连续松弛或者随机扰动等方式改善路由训练，但没有直接对满足专家数量约束的整个 Expert 子集建立概率分布，也缺少对不同数量 Expert 子集进行统一概率建模的机制。

## 总结

提出 ProbMoE，一种基于概率推断的 MoE 路由框架，将 Expert 选择建模为带有基数约束的概率分布，通过动态规划计算归一化常数和每个 Expert 的精确边缘选择概率，再利用 Straight-Through Estimator 将离散采样与连续梯度结合，使 Router 能够同时学习 Expert 的选择和贡献权重。

分为两个版本：
1. ProbMoE Exact-k： 保持每个 Token 激活固定数量的 Expert，但不再使用确定性 Top-k，而是从满足 \(|S|=k\) 的专家子集概率分布中采样。反向传播通过精确边缘概率提供关于整个专家选择分布的学习信号，改善专家利用率和路由多样性。
2. ProbMoE Dynamic-k： 将固定数量约束放宽为 \(k_{\min}\leq |S|\leq k_{\max}\)，让模型同时推断应该选择哪些 Expert，以及应该选择多少个 Expert，从而根据 Token 和任务的复杂程度动态分配计算资源。
实验表明，Exact-k 在 OLMoE 和 Qwen 等模型上取得了具有竞争力的结果，并改善了专家利用率；Dynamic-k 则能够在减少平均激活 Expert 数量的同时，保持与 Exact-k 接近的任务性能。

## 思路

作者首先发现，传统 Top-k 路由训练存在一个根本问题：前向传播通过离散操作确定 Expert 子集，反向传播却忽略了专家子集选择本身的梯度，只优化已选 Expert 的 Softmax 权重。

由此产生一个思路：既然 Top-k 无法直接求导，就不再把 Expert 选择看作一个确定性操作，而是建立一个关于所有合法 Expert 子集的概率分布，通过学习这个分布来优化 Router。

具体分为两个阶段：

- ProbMoE Exact-k：建立固定数量的专家子集概率分布。

首先，为每个 Expert 建立一个 Bernoulli 选择概率：

\[
p_i=\sigma(r_i)
\]

其中 \(r_i\) 是 Router logit。

然后，将所有 Expert 的独立 Bernoulli 分布组合起来，并施加恰好选择 \(k\) 个 Expert 的约束：

\[
P(S\mid |S|=k)
=
\frac{1}{Z_k}
\prod_{j\in S}p_j
\prod_{j\notin S}(1-p_j)
\]

其中 \(Z_k\) 是所有合法子集的概率质量之和。

由于直接枚举所有专家子集的计算成本很高，作者使用动态规划计算 \(Z_k\)，复杂度为 \(O(Nk)\)。

前向传播时，从该概率分布中采样一个包含 \(k\) 个 Expert 的子集，保持稀疏计算。

反向传播时，计算每个 Expert 在整个概率分布中的边缘选择概率：

\[
m_j=P(j\in S\mid |S|=k)
=\frac{\partial\log Z_k}{\partial\log p_j}
\]

再利用 Straight-Through Estimator 将离散采样结果与连续边缘概率结合：

\[
g=\operatorname{stopgrad}(z-m)+m
\]

\[
w=g\odot\pi
\]

其中 \(z\) 是前向采样得到的专家选择掩码，\(m\) 是边缘概率，\(\pi\) 是 Softmax 路由权重。

这样，前向仍然只计算实际选中的 Expert，反向则可以通过边缘概率学习整个专家选择分布。

- ProbMoE Dynamic-k：进一步将 Expert 数量也纳入概率推断。

Exact-k 虽然解决了 Expert 身份的选择问题，但仍然要求所有 Token 激活相同数量的 Expert。

因此，作者将约束从：

\[
|S|=k
\]

改为：

\[
k_{\min}\leq |S|\leq k_{\max}
\]

新的归一化常数为：

\[
Z^*=\sum_{k=k_{\min}}^{k_{\max}}Z_k
\]

由此可以得到不同 Expert 数量的概率：

\[
P(|S|=k\mid \text{range})
=\frac{Z_k}{Z^*}
\]

训练时，先根据这个概率分布采样 Expert 数量 \(k\)，再从对应的 Exact-k 子集分布中采样具体 Expert。

反向传播则沿用 Exact-k 的方法，只需要将边缘概率替换为：

\[
m_j^*=
\frac{\partial\log Z^*}{\partial\log p_j}
\]

最终实现 Expert 身份与 Expert 数量的联合学习。

## 使用方法和技巧

### 1. Cardinality-constrained Bernoulli Distribution：带基数约束的 Bernoulli 概率分布

将每个 Expert 是否被选中看作 Bernoulli 随机变量：

\[
z_i\sim Bernoulli(p_i)
\]

其中 \(p_i=\sigma(r_i)\)。

然后通过条件约束构造合法的专家子集概率分布：

\[
P(S\mid |S|=k)
=
\frac{
\prod_{j\in S}p_j
\prod_{j\notin S}(1-p_j)
}{Z_k}
\]

这种方法的关键是：不是独立地决定每个 Expert 是否参与计算，而是对满足数量约束的整个专家子集进行联合概率建模。

### 2. Dynamic Programming：动态规划计算归一化常数

定义 \(A(i,t)\) 表示前 \(i\) 个 Expert 中恰好选择 \(t\) 个 Expert 的概率质量之和：

\[
A(i,t)=p_iA(i-1,t-1)
+(1-p_i)A(i-1,t)
\]

初始化：

\[
A(0,0)=1,\qquad A(0,t)=0
\]

最终：

\[
Z_k=A(N,k)
\]

计算复杂度为：

\[
O(Nk)
\]

Dynamic-k 则直接累加：

\[
Z^*=\sum_{k=k_{\min}}^{k_{\max}}A(N,k)
\]

通过这种方法，避免枚举全部组合数量为 \(\binom Nk\) 的专家子集。

### 3. Marginal Probability：利用边缘概率解决离散选择的梯度问题

定义 Expert \(j\) 被选中的边缘概率：

\[
m_j=P(j\in S\mid |S|=k)
\]

利用 SIMPLE 的梯度估计方法：

\[
m_j=\frac{\partial\log Z_k}{\partial\log p_j}
\]

这里对未选择因子 \(1-p_j\) 使用 stop-gradient 约定。

再结合 STE：

\[
g=\operatorname{stopgrad}(z-m)+m
\]

\[
w=g\odot\pi
\]

前向使用真实采样掩码 \(z\)，反向通过连续边缘概率 \(m\) 传播梯度。

### 4. Dynamic-k Routing：联合学习 Expert 身份和数量

将固定数量约束改为数量区间：

\[
k_{\min}\leq |S|\leq k_{\max}
\]

首先根据：

\[
P(K=k)=\frac{Z_k}{Z^*}
\]

采样当前 Token 所需的 Expert 数量，再通过 Exact-k 采样得到具体专家集合。

其中：
- \(k_{\min}\)：限制最少激活的 Expert 数量，避免路由过度稀疏。
- \(k_{\max}\)：限制最多激活的 Expert 数量，控制计算预算。

### 5. Reverse Dynamic Programming：通过反向回溯采样具体 Expert

在计算完动态规划表后，从最后一个 Expert 开始反向回溯。

假设当前还需要选择 \(t\) 个 Expert，则选择第 \(i\) 个 Expert 的条件概率为：

\[
P(z_i=1\mid t)
=
\frac{p_iA(i-1,t-1)}{A(i,t)}
\]

根据该概率决定是否选择当前 Expert：
- 选择：剩余需要选择的数量减一。
- 不选择：剩余数量不变。

最终得到满足基数约束的专家子集。

### 6. Routing Diversity：衡量专家利用率与路由多样性

作者使用多种指标分析路由分布：
- Top-4 Mass： 统计每层使用频率最高的 4 个 Expert 占据的路由流量比例。越低表示路由越不集中。
- Normalized Entropy： 衡量 Expert 分配分布的均匀程度。越高表示路由分布越分散。
- 99% Cumulative Probability Mass： 统计需要多少个 Expert 才能累计覆盖 99% 的路由概率质量。数量越多，说明路由概率覆盖的 Expert 范围越广。

实验发现，ProbMoE 的 Top-4 Mass 更低、Normalized Entropy 更高，说明其专家利用率和路由多样性有所改善。

### 7. Ablation Study：分别验证前向采样和反向梯度的作用

作者设计四种组合，实验发现，随机采样与边缘概率梯度结合的 ProbMoE 表现最好，说明性能提升来自两种机制的配合，而不是单纯增加随机性。

### 8. SDD（Sentential Decision Diagram）：优化固定数量路由的计算

除动态规划 Chain-DP 外，作者还提出 ProbMoE-SDD。

将固定的 Exactly-k-of-N 约束预先编译成 SDD 电路，训练过程中重复使用该电路计算采样结果和边缘概率，避免每次前向传播都重新构建动态规划表。

两种实现数学上等价，但 SDD 可以复用预编译结构，降低实际运行开销。

补充注意： 论文的核心贡献是路由概率建模及其梯度估计，而不是提出新的 Expert 结构或负载均衡损失。另外，Dynamic-k 的推理阶段采用 MAP 选择，但附录 Algorithm 3 的数量选择伪代码与动态选择目标存在表述上的不一致，实际复现时建议核对作者代码。