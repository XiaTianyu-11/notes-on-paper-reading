文章链接：[https://aclanthology.org/2026.acl-long.1675/](https://aclanthology.org/2026.acl-long.1675/)

## 问题

传统 MoE 将 Router 与 Expert 分离，Router 通过独立参数计算路由分数，无法直接感知各个 Expert 的实际能力，容易造成 Token 与 Expert 不匹配。

此前的 AoE 尝试让 Expert 根据自身激活强度自主决定是否处理当前 Token，解决 Router 与 Expert 能力脱节的问题。但它需要对所有 Expert 进行低秩投影计算，存在额外的计算和内存开销，而且低秩分解存在计算与内存之间的效率困境。

此外，AoE 中未被选中的 Expert 虽然只计算了部分激活，但这些计算结果没有参与最终输出，造成额外计算浪费。

## 总结

提出 Union-of-Experts（UoE），一种取消独立外部 Router 的 MoE 架构。

核心思想是从每个 Expert 中选取少量神经元作为 Routing Neurons，通过它们的激活强度代替外部 Router 完成 Expert 选择。同时，将所有 Expert 的 Routing Neurons 拼接成 Virtual Shared Expert，使其既承担路由功能，又参与所有 Token 的共享计算。

这样既实现了 Expert 自主路由，又减少了路由计算开销，并提高了神经元的计算利用率。

作者从头预训练了最高 3B 参数的 UoE 模型，在相近推理开销下取得了优于传统 MoE 和 AoE 的性能。

## 思路

作者首先发现，语言模型训练过程中，少量神经元就能够自然形成代表整个 Expert 激活情况的能力。因此，不需要完整计算每个 Expert，也不需要额外训练一个 Router，只需要利用少量神经元就能实现 Expert 自主路由。

由此提出两个设计：

\- **Routing Neurons：让 Expert 自己决定路由。**

1. 在每个 Expert 中预先指定前 \(N_s\) 个神经元作为 Routing Neurons，将原始权重拆分为 Routing Neurons 对应的参数和剩余参数。
2. 对输入 Token，只计算 Routing Neurons 的 GLU 激活：

\[
a_i(x)=\operatorname{SiLU}(x\widetilde W_g^i)
\odot(x\widetilde W_p^i)
\]

3. 计算激活向量的 L2 范数，作为当前 Token 与 Expert 的匹配程度：

\[
g_i=\|a_i(x)\|_2
\]

4. 对所有 Expert 的激活强度进行 Top-K 选择和 Softmax，得到路由权重。

这样就不需要独立的 Router 参数矩阵，路由决策直接由 Expert 内部神经元完成，同时也不需要对原始 Expert 权重进行低秩分解。

\- **Virtual Shared Expert：让 Routing Neurons 同时承担共享专家功能。**

作者进一步发现，所有 Expert 的 Routing Neurons 都需要参与路由计算，即使对应的 Expert 没有被选中，这些神经元也已经产生了激活。

因此，作者将所有 Expert 的 Routing Neurons 拼接，构造一个虚拟的 Shared Expert：

\[
N_s=\operatorname{round}(D/N)
\]

\[
W_*^s=
[\widetilde W_*^1,\widetilde W_*^2,\ldots,
\widetilde W_*^N]
\]

其中 \(D\) 是 Expert 的中间层维度，\(N\) 是 Expert 数量，使所有 Routing Neurons 的总数量约等于一个标准 Shared Expert 的宽度。

这些神经元的激活具有两种用途：

1. 按 Expert 分组计算 L2 Norm，产生路由权重。
2. 将全部 Routing Neurons 拼接，经过输出投影，产生 Virtual Shared Expert 的共享输出。

最终模型输出为：

\[
FFN(x)=E_s^{virt}(x)+
\sum_{i\in TopK(G(x))}
G(x)[i]E_i(x)
\]

其中被选中的 Expert 仍然执行完整 FFN 计算，而 Virtual Shared Expert 负责利用所有 Expert 的 Routing Neurons 产生共享输出。

## 使用方法和技巧

### Routing Neurons：少量神经元实现 Expert 自主路由

直接选取每个 Expert 前 \(N_s\) 个神经元，不需要额外训练路由网络，也不需要低秩分解。

使用 GLU 激活的 L2 Norm 衡量当前 Token 与 Expert 的匹配程度：

\[
g_i=
\left\|
\operatorname{SiLU}(x\widetilde W_g^i)
\odot(x\widetilde W_p^i)
\right\|_2
\]

再通过 Top-K + Softmax 得到路由权重。

### Virtual Shared Expert：跨 Expert 参数拼接

将所有 Expert 的 Routing Neurons 参数沿中间层维度拼接，形成一个虚拟的共享专家。

其核心不是增加一套独立的共享专家参数，而是复用原本分散在各个 Expert 中的神经元。

因此，Routing Neurons 同时承担路由判断和共享计算两种功能，未被选中 Expert 的 Routing Neurons 也能参与最终输出。

### Expert Activation Intensity：利用激活强度判断输入与 Expert 的匹配程度

不再通过独立 Router 的线性投影计算路由分数，而是直接利用 Expert 内部 GLU 激活的 L2 Norm 衡量匹配程度。

这一设计将路由决策与 Expert 的实际计算能力联系起来。

### Neuron-level Parameter Reuse：神经元参数复用

通过将 Routing Neurons 同时用于 Expert 路由和 Virtual Shared Expert，实现同一组参数在不同计算路径中的复用，减少额外参数需求，并提高计算利用率。