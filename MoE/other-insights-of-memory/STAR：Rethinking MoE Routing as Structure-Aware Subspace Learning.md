文章链接：http://arxiv.org/abs/2606.08814

## 问题

MoE 的核心优势是通过 Router 将不同输入分配给不同 Expert，使 Expert 能够形成专业化分工。但传统 MoE 通常使用浅层线性 Router，根据输入隐藏表示与可学习路由矩阵的乘积计算路由分数。这种方式对输入数据内部的结构缺乏显式建模，可能导致路由不稳定，Expert 无法根据输入的真实变化特征形成有效分工。

此前的工作主要通过 Load Balancing Loss、Expert Choice 等方法解决 Expert 利用不均衡的问题，但Expert 被均匀使用不代表 Expert 按照输入数据的真实结构形成了专业化分工。

例如，即使所有 Expert 的激活次数完全相同，也不代表不同 Expert 分别学习了输入中的不同特征。因此，传统 MoE 还存在一个问题：如何让 Router 感知输入隐藏表示的主要变化结构，并据此实现稳定的 Expert 专业化？

## 总结

提出 STAR（Structure-Aware Routing），一种结构感知的 MoE 路由框架。它将 MoE 路由重新定义为一个在线子空间学习问题，通过 GHA（Generalized Hebbian Algorithm）提取输入隐藏表示中的主要变化方向，再通过可学习矩阵 \(R\) 将主成分组合成不同 Expert 的路由方向，最后与传统线性 Router 的任务监督信号进行融合。

STAR 主要包含三个核心组件：
1. GHA： 在线学习输入隐藏表示的前 K 个主成分，提取输入数据的主要变化结构。
2. Basis Mixing： 使用可学习矩阵 \(R\) 混合不同主成分，构造 Expert 专属的路由方向，避免直接使用 PCA 主成分时产生的方差层级偏置。
3. Interpolation： 使用可学习参数 \(\alpha\)，融合 GHA 结构感知路由与传统线性 Router，使路由同时利用输入结构信息和下游任务监督信息。
此外，STAR 支持在推理阶段继续使用 GHA 更新主子空间，使 Router 能够适应测试数据的分布变化。

实验表明，STAR 在合成数据、LLM 预训练、BERT 微调以及分布外测试中均取得了优于多种 MoE 路由基线的结果。


## 思路

作者首先发现，传统 MoE 的路由设计主要依赖线性投影，而此前工作主要关注如何均衡 Expert 的使用次数，却没有充分考虑输入数据本身的结构。

由此产生一个思路：既然不同输入在隐藏空间中存在不同的变化方向，那么能否提取这些方向，并将其作为 Router 选择 Expert 的依据？

因此，作者将路由问题转化为主子空间学习问题，提出 STAR。

具体分为三个阶段：

1. 使用 GHA 提取输入隐藏表示的主要变化结构
首先，将输入隐藏表示的主要变化方向定义为 Principal Subspace（主子空间）。
假设输入为 \(x\in\mathbb R^d\)，其协方差矩阵为：
\[
\Sigma_x=\mathbb E[xx^\top]
\]
通过 PCA 寻找协方差矩阵中最大的 K 个特征值对应的特征向量，得到输入数据的主要变化方向。
但是，训练过程中隐藏表示不断变化，如果每次都重新计算协方差矩阵并执行 SVD，计算成本较高。
因此，作者采用 GHA 在线学习主成分：
\[
y_k=v_k^\top x
\]

\[
v_k\leftarrow v_k+
\eta y_k
\left(
x-\sum_{i=1}^{k}y_i v_i
\right)
\]
其中 \(V\in\mathbb R^{K\times d}\) 保存 K 个主成分方向。
每次获得新的隐藏表示，就执行若干次 GHA 更新，使 \(V\) 持续追踪输入数据的主要变化结构。

2. 使用 Basis Mixing 矩阵 R 构造 Expert 专属路由方向
作者发现，直接将 PCA 主成分分配给不同 Expert 存在问题。
因为 PCA 的主成分按照方差大小排序，如果直接令：
\[
Z=V
\]
那么不同 Expert 的路由方向会直接继承主成分的方差层级。
高方差方向对应的 Expert 更容易获得较大的路由分数，而低方差方向对应的 Expert 可能很少被选中，导致利用不均衡。
因此引入可学习矩阵：
\[
R\in\mathbb R^{K\times K}
\]
构造：
\[
\boxed{Z=RV}
\]
其中 \(Z\) 的每一行对应一个 Expert 的路由向量。
这样，每个 Expert 的路由方向都是多个主成分的线性组合，而不是直接对应某一个主成分。
这既保留了输入数据的主要结构信息，又能够打破 Expert 与 PCA 方差排序之间的一一对应关系。

3. 融合结构感知路由与传统线性 Router
作者进一步发现，GHA 属于无监督学习，只能提取输入数据的主要变化方向，却不知道哪些方向对下游任务最重要。
因此保留传统线性 Router：
\[
l_{\text{linear}}=xW_g^\top
\]
同时计算结构感知路由：
\[
l_{\text{GHA}}=xZ^\top
\]
使用可学习参数 \(\alpha\in\mathbb R^K\) 进行融合：
\[
\boxed{
s=\operatorname{Softmax}
\left(
\sigma(\alpha)\odot l_{\text{linear}}
+
(1-\sigma(\alpha))\odot l_{\text{GHA}}
\right)
}
\]
其中每个 Expert 都有独立的融合系数。
这样，Router 既能利用输入数据自身的结构信息，也能利用下游任务的梯度监督信息。
最后根据融合后的路由分数执行 Top-k，选择 Expert。

## 使用方法和技巧

### 1. Generalized Hebbian Algorithm（GHA）：在线提取主成分

使用 GHA 代替传统 PCA 的批量协方差矩阵分解，在线学习输入隐藏表示的前 K 个主成分。

核心更新：

\[
v_k\leftarrow v_k+
\eta y_k
\left(
x-\sum_{i=1}^{k}y_i v_i
\right)
\]

其中 \(y_k=v_k^\top x\)。

通过参数 \(m\) 控制每次 Forward Pass 执行的 GHA 更新次数，在主成分估计精度与计算开销之间进行权衡。

### 2. Basis Mixing：通过主成分混合缓解 Expert 利用不均衡

使用：

\[
Z=RV
\]

将不同主成分组合成 Expert 专属的路由方向。

作者通过 Routing Energy 分析其作用：

\[
L_k=\mathbb E[\ell_k(x)^2]
=r_k^\top\Lambda r_k
\]

其中：
- \(r_k\)：矩阵 \(R\) 的第 k 行。
- \(\Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_K)\)：主成分对应的特征值矩阵。
- \(L_k\)：第 k 个 Expert 的路由 Logit 能量。

当 \(R=I\) 时：

\[
L_k=\lambda_k
\]

不同 Expert 的路由能量直接继承 PCA 的方差层级，容易产生不均衡。

而对于随机正交混合矩阵，作者证明其期望路由能量在不同 Expert 之间相等。可学习的 \(R\) 则通过实验验证能够显著缓解这种能量集中现象。

### 3. Interpolation：融合无监督结构信息与任务监督信息

使用可学习向量 \(\alpha\)，为每个 Expert 分别控制两种路由方式的权重：

\[
s=\operatorname{Softmax}
\left(
\sigma(\alpha)\odot l_{\text{linear}}
+
(1-\sigma(\alpha))\odot l_{\text{GHA}}
\right)
\]

这样不需要完全依赖无监督学习得到的主成分，也不需要完全依赖传统线性 Router。

### 4. Mutual Information：衡量 Expert 是否真正按照输入结构进行专业化

在合成实验中，作者使用 Expert 分配结果 \(e\) 与输入潜在属性 \(s\) 之间的互信息：

\[
I(e,s)=
\sum_e\sum_s
p(e,s)\log
\frac{p(e,s)}{p(e)p(s)}
\]

互信息越高，说明 Expert 的选择与输入数据的真实结构关联越强。

此外，还使用归一化负载熵衡量 Expert 使用是否均衡：

\[
H_{\text{norm}}=
-\frac{\sum_{e=1}^{K}p(e)\log p(e)}
{\log K}
\]

越接近 1，表示 Expert 使用越均匀。

这两个指标分别衡量：
- \(I(e,s)\)：Expert 是否按照输入结构形成专业化。
- \(H_{\text{norm}}\)：Expert 是否得到均衡使用。

作者发现，随着 Expert 数量增加，Standard MoE 的专业化和负载均衡逐渐恶化；当 Expert 数量达到 40 时，Standard MoE 的互信息下降至 0.24，而 STAR 达到 0.98。

### 5. Test-Time Adaptation（TTA）：推理阶段在线适应输入分布变化

传统方法在训练结束后固定 Router 的主成分基底。

STAR 则允许在推理阶段继续使用 GHA，根据测试输入无监督更新主子空间，使路由方向适应新的数据分布。

实验包括：
- GLUE-X：在 7 个分布外测试任务中，STAR 在 5 个任务上优于对照方法，平均提升 0.65 个百分点。
- ImageNet-C：在不同图像损坏程度下，STAR 均优于 Standard MoE；进一步开启 TTA 后，平均准确率继续提升。
这种方式不需要额外的任务标签，也不需要重新执行下游任务微调。

### 6. Ablation Study：验证三个核心组件的必要性

作者分别移除 STAR 的关键组件：
实验设置	结果
完整 STAR	平均准确率 82.24%
移除 R	81.23%
移除 Interpolation	81.60%
使用随机正交基底代替 GHA	79.59%

结果表明，三个组件都对最终性能有贡献，尤其是数据驱动的 GHA 子空间学习。

另外，作者在大规模 LLM 预训练实验中，所有对比方法（包括 STAR）都使用了辅助负载均衡损失；其他实验则没有使用该损失。这说明 STAR 的结构感知路由可以与传统负载均衡机制结合，而不是替代它。Park和Park - 2026 - STAR Rethinking MoE Routing as Structure-Aware Subspace Learning.pdf


我的理解： 这篇文章对 MoE 机制研究的价值在于，它将 Router 的作用从简单的输入分类，扩展为对输入隐藏空间结构的在线建模。尤其值得关注的是 \(V\)、\(R\)、\(\alpha\) 三者的分工：\(V\) 负责发现输入结构，\(R\) 负责将结构映射为不同 Expert 的路由方向，\(\alpha\) 负责协调结构信息与任务监督信息。需要注意的是，PCA 的高方差方向不必然对应语义特征或知识记忆方向，论文也没有直接证明 STAR 能够让不同 Expert 存储不同类型的知识。