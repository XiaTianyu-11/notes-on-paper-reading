文章链接：[https://openreview.net/forum?id=ThlRUXqFZ0](https://openreview.net/forum?id=ThlRUXqFZ0)

## 问题

现有 LLM 预训练数据检测（Membership Inference）方法主要通过模型对文本 Token 的预测概率判断其是否属于训练数据，例如 PPL、Min-K%、Min-K%++ 和 DC-PDD 等。

但这些方法主要依赖局部 Token 的静态概率统计，存在两个问题：

1. **天然词频干扰：** 高频 Token 通常容易预测，低频 Token 通常难以预测。即使模型没有见过某段文本，其中的罕见 Token 也可能具有较低概率。因此，Token 概率高低不一定代表模型是否记忆了该文本。
2. **忽略全局序列动态：** 自回归模型逐个预测 Token，模型对不同 Token 的置信度会随着上下文变化。现有方法主要统计部分 Token 的概率或聚合结果，没有充分利用整个序列生成过程中概率的变化规律。

因此，作者希望从 Local Token Perspective 转向 Global Sequence Perspective，通过分析整个序列的概率波动，识别模型记忆训练数据时留下的特殊统计特征。

## 总结

提出 AECA，一种面向 LLM 预训练数据检测的 Gray-box 方法。它不再只统计部分 Token 的预测概率，而是将模型的 Token 概率与 Token 在参考语料中的天然稀有度结合，构造 Entropic Potential，再通过一维卷积提取相邻 Token 之间的波动信号。

作者进一步发现，模型记忆训练文本时，普通 NLL 的波动会因为模型对文本具有较高置信度而趋于塌缩，但经过天然信息量校准后的 Entropic Difference 波动仍然保留。

因此，AECA 通过比较两种波动之间的差异（Volatility Divergence），判断模型是否记忆了目标文本。

## 思路

作者首先发现，单纯观察 Token 概率无法区分模型记忆与正常泛化：模型对常见词的高置信度可能来自自然语言规律，而不一定来自训练记忆。

因此，作者引入外部参考语料，估计每个 Token 的天然稀有程度，再与目标模型的预测概率结合，构造新的统计信号。

具体分为三个阶段：

1. **构造 Entropic Potential：**

利用参考语料 \(D_{ref}\) 统计 Token 的出现频率，并通过 Laplace Smoothing 计算其天然概率：

\[
P_{ref}(x_t)=
\frac{C(x_t;D_{ref})+\alpha}
{N+\alpha|V|}
\]

进一步计算 Inherent Self-Information：

\[
I_{self}(x_t)=-\log P_{ref}(x_t)
\]

它表示 Token 本身的天然稀有程度。

然后将其与目标模型对该 Token 的条件预测概率结合：

\[
\boxed{
\Phi(t)=p_\theta(x_t|x_{<t})I_{self}(x_t)
}
\]

其中，模型对一个天然稀有 Token 仍然具有很高置信度时，\(\Phi(t)\) 会比较大。这可能意味着模型并非仅依靠语言规律进行泛化，而是记忆了相关内容。

2. **Entropic Difference Response：提取全局波动**

作者认为，静态的 Entropic Potential 仍然不足以体现整个序列的动态变化，因此引入一维卷积，使用固定卷积核：

\[
k=[1,-1]
\]

计算相邻 Token 的 Entropic Potential 差值：

\[
\boxed{
S[t]=\Phi(t)-\Phi(t+1)
}
\]

得到 Entropic Difference Spectrum。

这一操作本质上是一阶离散差分，可以看作高通滤波器：抑制平滑、缓慢变化的低频信号，保留相邻 Token 之间的剧烈波动。

3. **Volatility Divergence：利用两种波动的差异进行检测**

作者进一步发现，单独观察 Entropic Difference Spectrum 的波动仍然可能受到普通文本难度的影响，因此同时计算原始 NLL 序列：

\[
L_t=-\log p_\theta(x_t|x_{<t})
\]

然后构造最终检测分数：

\[
\boxed{
S_{AECA}(x)=\sigma(S_x)-\lambda\sigma(L_x)
}
\]

其中：
- \(\sigma(S_x)\)：Entropic Difference Spectrum 的标准差，反映校准后的序列波动。
- \(\sigma(L_x)\)：原始 NLL 序列的标准差，反映普通预测难度的波动。
- \(\lambda\)：波动差异的调节系数。

核心机制是：

- **Memorization State：** 模型对记忆文本中的 Token 普遍具有较高置信度，因此 NLL 波动趋于塌缩；但由于不同 Token 的天然稀有度不同，Entropic Difference 波动仍然保留。
- **Generalization State：** 模型主要依靠自然语言规律预测，罕见 Token 通常更难预测，因此 NLL 波动与校准后的序列波动仍然具有一定耦合关系。

因此，成员样本更容易出现 Entropic Difference 波动保留、NLL 波动塌缩的现象。

最终通过阈值判断：

\[
S_{AECA}(x)\geq\tau
\Rightarrow x\in D
\]

实验使用 WikiMIA 和 MIMIR 两个数据集，结果表明 AECA 整体优于现有 Baseline，尤其在长文本和改写文本检测中具有优势。

## 使用方法和技巧

### Inherent Self-Information：Token 天然稀有度校准

利用外部参考语料统计 Token 频率，计算：

\[
I_{self}(x_t)=-\log P_{ref}(x_t)
\]

避免将天然高频词带来的高预测概率错误地理解为模型记忆。

### Entropic Potential：结合模型置信度与 Token 稀有度

\[
\Phi(t)=p_\theta(x_t|x_{<t})I_{self}(x_t)
\]

同时考虑模型对 Token 的预测置信度和 Token 本身的天然稀有程度。重点捕捉模型对罕见 Token 异常自信的现象。

### Entropic Difference Response：一维差分卷积

使用固定卷积核：

\[
k=[1,-1]
\]

计算：

\[
S[t]=\Phi(t)-\Phi(t+1)
\]

将静态 Token 特征转化为相邻 Token 之间的变化信号。其本质是一阶离散梯度，具有高通滤波特性，可以抑制平滑变化并提取剧烈波动。

**### Volatility Divergence：两种波动的差异分析**

计算：

\[
S_{AECA}(x)=\sigma(S_x)-\lambda\sigma(L_x)
\]

其中，第一项提取校准后的序列波动，第二项扣除普通预测难度造成的波动。

这是 AECA 最核心的检测机制。它不是简单判断模型对文本是否具有较高置信度，而是判断模型的普通预测波动与校准后的序列波动是否出现异常分离。

**### Ablation Study：验证各模块的实际贡献**

通过逐步增加模块验证设计有效性：

- NLL Volatility：只使用原始 NLL 波动。
- Calibration & Divergence：加入天然信息量校准和波动差异分析。
- Convolution：进一步加入 Entropic Difference 卷积，构成完整 AECA。

平均 AUC 分别为：

\[
0.606\rightarrow0.615\rightarrow0.619
\]

说明天然信息量校准和波动差异分析贡献较大，卷积能够进一步提取相邻 Token 的变化特征。

### Hyperparameter Sensitivity：参数敏感性分析

- \(\lambda\)：控制 NLL 波动的惩罚程度，实验中最优值大致在 5～6，主实验采用 5。
- \(\alpha\)：Laplace Smoothing 系数，主实验采用 1，实验表明在 0.01～3 范围内性能基本稳定。
- \(D_{ref}\)：参考语料采用 C4 或 Case-law，实验表明不需要完全匹配目标文本领域，也能获得较好的检测效果。
