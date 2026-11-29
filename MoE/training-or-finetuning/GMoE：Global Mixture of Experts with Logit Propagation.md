文章链接：https://aclanthology.org/2026.acl-long.2065/

## 问题

传统 MoE 虽然通过 Router 动态选择少量 Expert 参与计算，但其参数利用效率仍然存在问题。

主要有两个方面：
1. 层内冗余（Intra-layer Redundancy）：同一层的不同 Expert 可能学习到相似的功能，导致 Expert 数量增加，但实际计算多样性没有相应提高。
2. 层间冗余（Inter-layer Redundancy）：不同 Transformer 层的 FFN 可能学习到重复的功能，但传统 MoE 为每层维护独立的 Expert，无法直接复用这些参数。
更重要的是，这两种冗余会相互作用。

由于每层 Router 独立决策，相似的 Token 可能在不同层反复选择相似的 Expert，导致大量 Token 集中在少数跨层路由路径上。

这就是作者提出的 Path Collapse（路径坍缩）。

例如，假设有 \(L\) 层、每层 \(N\) 个 Expert，理论上存在：

\[
N^L
\]

种路由路径，但实际使用的路径可能高度集中。

这意味着模型虽然增加了大量 Expert 参数，却没有充分利用这些参数形成多样化的计算路径。

因此，本文需要解决两个问题：
1. 如何共享不同层的 Expert，减少重复参数，同时保留每层特有的计算能力？
2. 如何建立跨层路由联系，减少路由路径集中，提高 Expert 组合的多样性？

## 总结

提出 GMoE（Global Mixture of Experts），一种重新组织 MoE Expert 和 Router 的架构。

其核心是：
- Global Experts：所有 Transformer 层共享一组 Global Experts，减少层间参数冗余。
- Local Expert：每层保留一个独立且始终激活的 Local Expert，负责层特有的计算。
- Global Router：使用跨层共享的 GRU 维护路由隐藏状态，同时保留每层独立的 Routing Head。
- Logit Propagation：将上一层的 Routing Logits 投影后传递给下一层，使当前层的路由决策能够参考之前的 Expert 选择。
每个 Token 在每层选择一个 Top-1 Global Expert，同时执行当前层的 Local Expert。

最终，GMoE 将传统 MoE 的：

\[
L\times N
\]

套独立 Expert，改为：

\[
L\times E_{\text{local}}+E_{\text{global}}
\]

套 Expert。

其中 \(E_{\text{local}}=1\) 是本文的默认设计。

实验表明，GMoE 能够显著减少模型参数量和显存占用，同时保持有竞争力的语言建模和下游任务表现。进一步增加 Global Experts 数量的 GMoE-Max，在多个实验设置下取得了更好的结果。

## 思路

作者的设计可以分为三个递进步骤。

第一步：通过 Global Experts 解决层间参数冗余。

作者发现，不同层的 Expert 可能学习到重复的计算功能。

因此，与其让每一层都维护一套独立的 Expert，不如让所有层共享一组 Global Experts。

这样可以让不同层共同使用和训练相同的 Expert 参数。

但这会产生一个问题：

不同 Transformer 层承担的功能并不完全相同，如果所有层都只使用共享 Expert，可能会削弱层与层之间的功能差异。

因此引入 Local Expert。
- Global Expert：提供跨层共享的计算能力。
- Local Expert：提供当前层特有的计算能力。
每层始终执行 Local Expert，再通过 Top-1 路由选择一个 Global Expert。

这样既能共享参数，又能保留层特异性。

第二步：利用 Expert 索引一致性建立跨层路由联系。

Global Experts 的共享带来了一个额外优势：

不同层的 Expert 索引现在具有相同含义。

例如，第1层选择 E1 和第2层选择 E1，实际上调用的是同一个 Expert 参数。

这使作者能够将上一层的 Routing Logits 直接传递到下一层。

传统 MoE 每层的 Expert 独立，Expert 索引没有直接对应关系，因此难以采用这种方式。

第三步：引入 Global Router 和 Logit Propagation，解决 Path Collapse。

传统 Router：

\[
\ell^{(l)}=W_{\text{route}}^{(l)}x^{(l)}
\]

每层主要根据当前隐藏表示独立决策。

GMoE 则同时利用当前层信息和上一层的路由信息：

\[
h^{(l)}
=
\operatorname{GRU}(x^{(l)},h^{(l-1)})
\]

\[
\ell^{(l)}
=
W_{\text{route}}^{(l)}
\left[
h^{(l)};
\operatorname{sg}
\left(
W_\ell\operatorname{LN}(\ell^{(l-1)})
\right)
\right]
\]

其中：
- GRU 隐藏状态传递历史信息。
- 上一层 Logits 显式提供 Expert 选择偏好。
- 当前层独立 Routing Head 根据两者产生新的路由决策。
- Stop Gradient 阻断显式 Logit 传播路径上的反向梯度。
这样，每层 Router 就不再完全独立，而是能够结合前面层的路由情况，逐步调整当前层的 Expert 选择。

作者希望通过这种方式，让不同层的 Expert 形成更丰富的组合，缓解 Path Collapse。

## 使用方法和技巧

### 1. Global Experts + Local Expert：跨层参数共享

传统 MoE：

\[
N_{\text{total}}=L\times E_{\text{per-layer}}
\]

GMoE：

\[
N_{\text{total}}
=
L\times E_{\text{local}}+E_{\text{global}}
\]

其中：
- \(E_{\text{local}}\)：每层独立的 Local Expert 数量。
- \(E_{\text{global}}\)：全模型共享的 Global Expert 数量。
例如，100 层模型，每层一个 Local Expert，全局共享 1000 个 Global Experts：

\[
N_{\text{total}}=100+1000=1100
\]

而传统 MoE 如果每层有 1000 个独立 Expert，则需要 100,000 个 Expert。

这种设计改变了 Expert 数量随网络深度增长的方式。

### 2. GRU：跨层传递路由隐藏状态

\[
h^{(l)}
=
\operatorname{GRU}(x^{(l)},h^{(l-1)})
\]

通过 Reset Gate 和 Update Gate 控制历史信息的保留与更新。

让 Router 不再只依赖当前层的隐藏表示，而是能够积累跨层路由上下文。

### 3. Logit Propagation：显式传递路由偏好

\[
\widetilde\ell^{(l-1)}
=
W_\ell\operatorname{LN}(\ell^{(l-1)})
\]

将上一层的 Routing Logits 归一化、投影，再与当前 GRU 隐藏状态拼接。

这样当前层可以参考上一层对 Global Experts 的选择偏好，而不是完全独立地进行路由。

### 4. Stop Gradient：稳定跨层路由训练

\[
\operatorname{sg}(\widetilde\ell^{(l-1)})
\]

前向传播保留 Logits 数值，反向传播阻断显式 Logit Propagation 路径。

作者发现，这样比完整传播 Logits 梯度具有更好的训练稳定性。

### 5. Path Collapse：衡量跨层路由多样性

作者记录每个 Token 在多个 MoE 层选择的 Top-1 Expert，形成路由路径：

\[
r_t=(e_t^{(l_1)},e_t^{(l_2)},\ldots,e_t^{(l_M)})
\]

然后使用以下指标分析路径多样性：
- Unique Paths：实际出现的不同路由路径数量。
- Path Entropy：路由路径分布的熵。
- Effective Number of Paths：

\[
N_{\text{eff,path}}=2^{H_{\text{path}}}
\]

- Top-1 Mass：最常见路径所占的 Token 比例。
- Top-10 Mass：最常见的十条路径所占的 Token 比例。

实验结果：

|指标|	Switch|	GShard|	GMoE|
|---|---|---|---|
|Unique Paths|	25,587|	17,641|	81,561|
|Effective Paths|	286.0|	110.7|	1,217.7|
|Top-1 Mass|	25.65%|	45.55%|	11.15%|
|Top-10 Mass|	49.50%|	53.05%|	43.16%|

GMoE 的有效路由路径数量明显增加，最常见路径的流量集中程度也明显下降。

### 6. Path Specialization：验证路由多样性是否具有语义意义

作者进一步考虑：

路由路径数量增加，是否只是随机路由造成的？

如果同一条路由路径确实具有功能意义，那么被分配到相同路径的 Token，应该具有相似的语义表示。

因此，作者将路由路径作为聚类标签，使用三种指标衡量：
指标	衡量内容
kNN Purity	同一路径附近的 Token 是否具有相同路径标签
Inter/Intra Ratio	不同路径之间的距离是否大于同一路径内部距离
Calinski-Harabasz Index	路径聚类的类间差异与类内差异

实验中，GMoE 的：
- kNN Purity：0.9971。
- Inter/Intra Ratio：5.2146。
- CHI：2565.7。
均表现出较强的路径聚类效果。

这说明 GMoE 不仅增加了路由路径数量，还使不同路径对应的 Token 表示具有更明显的区分度。