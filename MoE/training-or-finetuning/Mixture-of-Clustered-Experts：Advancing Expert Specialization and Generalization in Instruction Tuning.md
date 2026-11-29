文章链接：https://aclanthology.org/2025.emnlp-main.718/

## 问题

传统 MoE 主要采用 Token-level Routing，即根据每个 Token 的隐藏表示，通过 Router 选择 Top-k 个 Expert。但在指令微调场景中，训练数据包含大量不同领域和任务，例如数学、代码、知识问答和逻辑推理，具有较强的输入异质性。

这会产生两个问题：
1. 专家知识重叠与冗余： 不同任务的 Token 可能被分配给相似的 Expert，导致多个 Expert 学习重复知识，无法形成明确的专业化分工。
2. 缺少全局序列信息： 传统 Router 只在 Token 层面进行路由，虽然 Token 隐藏表示已经包含上下文信息，但没有显式地根据整个输入序列的语义和知识需求划分 Expert。因此，同一序列中不同 Token 可能被分散到不同 Expert，难以形成针对特定任务或领域的整体知识处理能力。
因此，作者希望在保留 Token-level Routing 优势的同时，引入 Sequence-level Routing，先根据整个输入序列的语义需求划分专家组，再由组内 Router 进行细粒度专家选择。

## 总结

提出 MoCE（Mixture-of-Clustered-Experts），一种采用两级路由机制的 MoE 架构，通过将 Expert 划分为多个 Expert Group，并使用 K-means 对输入序列进行聚类，实现专家组级别的专业化。

其核心是：
- Sequence-level Routing： 使用独立文本 Encoder 提取整个输入序列的 Embedding，通过 K-means 确定其所属 Cluster，并映射到对应的 Expert Group。
- Token-level Routing： 每个 Token 只能在已经激活的 Expert Group 内进行 Top-k 选择，由组内专属 Router 决定具体使用哪些 Expert。
这样既能让不同 Expert Group 学习不同领域或任务的知识，又能保留组内 Expert 对不同 Token 的细粒度分工能力。

此外，作者还提出 MoCE Variant，在原有专业化 Expert Group 之外增加 General Experts 和 General Router，使不同领域的输入能够共享通用知识。

实验表明，MoCE 在数学、代码、通用知识和推理任务上均取得了较好的表现。其平均成绩超过 PESC 等基线，也优于只针对单一领域训练的专家模型，说明这种分层路由有助于兼顾专家专业化与跨领域泛化。

## 思路

作者首先发现，传统 MoE 在处理高度异质的指令微调数据时，仅依靠 Token-level Routing 难以形成有效的专家分工。

由此产生一个思路：既然不同任务通常具有不同的整体语义和知识需求，那么就应该先根据整个输入序列进行粗粒度划分，再在划分后的专家集合中进行细粒度选择。

因此，作者提出 MoCE，将路由过程拆分为两个阶段：

- 第一阶段：Sequence-level Expert Group Allocation

  首先将原有 Expert 划分为多个 Expert Group，每个 Group 包含多个 Expert，并拥有独立的 Router。

  接着使用独立的文本 Encoder（Instructor 或 E5）提取输入序列的 Embedding，通过 K-means 将输入划分为多个 Cluster。

  然后将 Cluster 与 Expert Group 一一对应：
    \[
    C_\alpha\longleftrightarrow G_\alpha
    \]

    当输入序列被分配到 Cluster \(\alpha\) 时，就激活对应的 Expert Group \(G_\alpha\)。

  注意，同一输入序列中的所有 Token 都会被限制在这个 Group 内，不能选择其他 Group 中的 Expert。

- 第二阶段：Token-level Expert Allocation

  激活 Expert Group 后，继续采用传统 MoE 的 Token-level Routing。

    对于每个 Token，根据其隐藏表示 \(x\)，通过组内专属 Router \(R^\alpha\) 计算路由权重：
\[
y=\sum_{i=1}^{N_G}
\operatorname{TopK}(R^\alpha(x)_i,k)
A_i^\alpha(x)
\]

    其中 \(N_G\) 是当前 Group 内的 Expert 数量，\(A_i^\alpha\) 是对应的 Expert。

  作者主要采用 Top-2，即每个 Token 选择两个 Expert。

  这样，Sequence-level Routing 决定输入能够使用哪个专家组，Token-level Routing 决定具体 Token 使用组内哪些 Expert。

- MoCE Variant：增加通用专家

  作者进一步考虑到，不同领域之间也存在共享知识，例如语言理解、基础推理等。如果完全依赖 Cluster 划分，可能限制跨领域知识共享。

  因此，在原有专业化专家路径之外，增加一组所有输入都可以使用的 General Experts，以及对应的 General Router：
\[
y=y_{\text{specialized}}+y_{\text{general}}
\]

  其中：
    - \(y_{\text{specialized}}\)：由 Cluster 对应的 Expert Group 产生，负责领域或任务相关的专业知识。
    - \(y_{\text{general}}\)：由 General Experts 产生，负责不同输入之间共享的通用知识。
  最终将两条路径的输出相加，实现专业化知识与通用知识的协同处理。

## 使用方法和技巧

### Sequence Embedding + K-means：通过序列语义进行专家分组

使用独立的 Encoder 对整个输入序列进行编码，得到 Sequence Embedding：

\[
e=f_{\text{encoder}}(s)
\]

再使用 K-means 聚类，最小化组内 Embedding 到聚类中心的平方距离：

\[
J=\sum_{\alpha=1}^{M}
\sum_{e\in E_\alpha}
\|e-\mu_\alpha\|_2^2
\]

其中 \(M\) 是 Cluster 数量，\(\mu_\alpha\) 是对应聚类中心。

采用最近中心分配样本，并通过组内 Embedding 均值更新聚类中心。

### Elbow Method：自动确定专家组数量

不直接人为指定 Cluster 数量，而是逐渐增加 K-means 的聚类数量，观察组内平方距离总和的下降幅度。

当增加 Cluster 数量带来的改善明显减小时，选择对应的肘部作为聚类数量。

论文中：
- Instructor Embedding 对应 4 个 Cluster。
- E5 Embedding 对应 7 个 Cluster。
每个 Expert Group 包含 4 个 Expert。

### Hierarchical Dual-stage Routing：两级路由机制

将原本单一的 Token-level Routing 拆分为两个阶段：
1. Sequence-level Routing：根据整个输入序列的 Embedding 选择 Expert Group。
2. Token-level Routing：在对应 Group 内为每个 Token 选择 Top-k Expert。
这种设计将粗粒度的知识需求划分与细粒度的 Token 计算分配结合起来。

### General Experts：专业化与通用知识协同

在专业化 Expert Group 之外增加 General Experts 和 General Router。

专业化路径处理特定 Cluster 的知识，通用路径处理跨领域共享知识，最后将两者输出相加。

### PESC Adapter：降低 MoE 微调的参数与显存开销

采用 PESC 的 Adapter-based 结构，在预训练 Dense 模型的 FFN 中集成轻量级 Adapter，构建 MoCE 的 Expert，而不是为每个 Expert 单独训练完整的 FFN。

此外，使用 Load-balancing Loss 避免 Expert Collapse，防止路由过度集中于少数 Expert。

### Ablation Study：验证两级路由的必要性

作者分别去掉 Sequence-level Clustering 和 Token-level Routing，验证两个阶段的作用。

以 MBPP 为例：
方法	MBPP (@1)
完整 MoCE	23.55
去掉 Clustering	21.72
去掉 Token-level Routing	20.62

说明两个阶段都很重要：
- 去掉 Clustering：缺少全局序列信息，无法有效划分专家组。
- 去掉 Token-level Routing：只依赖粗粒度序列信息，缺少对不同 Token 的细粒度专家选择。
另外，作者还比较了 Top-1、Top-2 和 Soft Merging，发现多个 Expert 协同处理通常优于只选择单个 Expert。

### Expert Group Scaling：验证组内专家数量的扩展性

固定 4 个 Cluster，逐渐增加每个 Group 内的 Expert 数量：

实验表明，在保持 Cluster 数量不变的情况下，增加每个 Group 内的 Expert 数量仍然能够改善性能。

## 补充：论文的局限性

作者主要使用 Adapter-based 模型验证 MoCE，尚未直接将其应用于完整 FFN 的指令微调；K-means 聚类也无法完全解决 MoE 的可解释性问题。此外，跨语言和更多专业领域的适用性仍有待进一步研究。

从 MoE 记忆机制的角度看，这篇文章值得关注的地方是：它不再只研究单个 Token 应该由哪个 Expert 处理，而是先根据整个序列的知识需求建立 Expert Group，使不同任务的知识能够在不同专家组中形成相对独立的组织结构。 这为研究不同 Expert Group 之间的知识重叠、知识共享，以及序列级路由对知识存储和访问的影响提供了一个新的切入点。