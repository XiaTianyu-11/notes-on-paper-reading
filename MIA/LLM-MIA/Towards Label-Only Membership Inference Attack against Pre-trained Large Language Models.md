文章链接：Towards Label-Only Membership Inference Attack against Pre-trained Large Language Models

## 问题

现有针对 LLM 的成员推断攻击（MIA）主要依赖模型输出的完整 logits，通过计算样本的 PPL（困惑度）判断其是否属于训练集。但实际商业 LLM API 通常只返回生成的文本，不提供完整 logits，因此传统攻击难以应用。

已有 Label-only MIA 通常利用成员与非成员之间的鲁棒性差异：对输入进行扰动，观察模型输出变化，从而判断样本是否被模型记忆。但这类方法主要针对分类模型和微调模型，在大规模预训练 LLM 上效果很差。

主要存在两个问题：
1. 成员与非成员的鲁棒性差异太小： 预训练 LLM 使用大规模语料，每条样本通常只被训练一次或少数几次，因此模型对训练集和测试集具有较强的泛化能力。成员与非成员距离决策边界的差异很小，难以通过输入扰动区分。
2. Token-level 扰动粒度太粗： 现有方法主要通过替换、交换或翻译 Token 来构造扰动。但对于生成式 LLM，即使只改变一个 Token，也可能改变下一个 Token 的预测结果，因此这种扰动难以准确捕获成员与非成员之间微小的鲁棒性差异。

与此同时，攻击者虽然无法获取目标模型的 logits，但仍然可以观察模型生成的 Token。如何从这些生成结果中提取模型对原始文本的概率信息，进而计算 PPL，成为本文要解决的核心问题。

## 总结

提出 PETAL（Per-Token Semantic Similarity），一种针对预训练 LLM 的 Label-only 成员推断攻击方法。

核心思想是：利用模型生成 Token 与真实 Token 之间的语义相似度，近似模型对真实 Token 的输出概率，再计算近似 PPL 判断样本是否属于训练集。

具体而言，先利用一个可访问 logits 的开源代理模型（Surrogate Model），学习 Token 语义相似度与真实输出概率之间的映射关系；然后在目标模型上只获取生成 Token，通过语义相似度和预先学习的映射关系估计目标模型的输出概率。

最后根据成员样本通常具有更低 PPL 的特点，判断样本是否属于训练集。

实验在 WikiMIA、MIMIR 等数据集，以及多种开源预训练模型、微调模型和商业闭源模型上进行。结果表明，PETAL 显著优于已有 Label-only 攻击，在多个场景下能够达到 Logits-based 攻击的水平。

## 思路

作者首先分析已有 Label-only MIA 为什么在预训练 LLM 上失效，发现问题在于成员与非成员之间的鲁棒性差异太小，而 Token-level 扰动又无法精细捕获这种差异。

因此，作者不再通过扰动输入观察模型的鲁棒性，而是直接利用模型生成行为中包含的概率信息。

具体分为三个步骤：

1. 只使用每次查询生成的第一个 Token 提取成员信息

作者发现，在自回归生成过程中，只有一次查询生成的第一个 Token 能够直接反映模型对原始前缀的预测偏好。

如果继续将生成的 Token 作为后续输入，模型就会基于自己生成的内容继续预测，产生误差累积，导致生成结果逐渐偏离原始文本，削弱成员与非成员之间的区分信号。

因此，对于待检测文本：
\[
x=(t_1,t_2,\ldots,t_n)
\]

作者对每个位置分别输入原始前缀：
\[
(t_1,\ldots,t_{i-1})
\]

获取模型生成的第一个 Token：
\[
\hat t_i\sim f_\theta(\cdot\mid t_1,\ldots,t_{i-1})
\]

这样，每次生成都只依赖原始文本前缀，不会受到之前生成错误的影响。

2. 利用 Token 语义相似度近似输出概率

作者提出一个观察：给定相同的前缀，如果模型生成的 Token 与真实 Token 在语义上越接近，通常意味着模型分配给真实 Token 的概率也越高。

例如：

原始文本：
We all love Donald Duck.

输入前缀：
We all

假设模型生成：
like

虽然生成结果不是原始 Token love，但 like 与 love 在语义上比较接近。这说明模型可能也给真实 Token love 分配了较高概率。

因此，作者利用生成 Token 与真实 Token 的语义相似度，构建输出概率的近似估计。

3. 利用代理模型建立映射关系，再计算近似 PPL

由于攻击者无法访问目标模型的真实概率，作者引入一个能够访问 logits 的开源代理模型。

先在代理模型上收集大量 Token 的语义相似度和真实输出概率，利用一元线性回归学习两者的映射关系。

再将该映射关系迁移到目标模型上，估计每个真实 Token 的输出概率。

最后计算近似 PPL：

\[
\widetilde{PPL}(x)
=
\exp\left(
-\frac{1}{n}
\sum_{i=1}^{n}
\log\widetilde p(t_i\mid t_{<i})
\right)
\]

由于成员样本通常具有更低的 PPL，因此通过阈值判断成员身份。

## 使用方法和技巧

### Token-level Semantic Similarity：Token 级语义相似度

使用独立的 Sentence Transformer（默认采用 all-MiniLM-L6-v2），分别将真实 Token 和生成 Token 编码为语义向量，再计算余弦相似度：

\[
s_i=
\operatorname{CosSim}
\left(
E(t_i),E(\hat t_i)
\right)
\]

其中：
- \(t_i\)：原始文本中的真实 Token。
- \(\hat t_i\)：模型生成的第一个 Token。
- \(E\)：Sentence Transformer 的编码函数。

相似度越高，表示两个 Token 在语义空间中越接近。

### Surrogate Model：代理模型

利用代理模型获取语义相似度与真实输出概率的对应关系。

对每个 Token，收集：

\[
(s_i,\log p_S(t_i\mid t_{<i}))
\]

其中 \(p_S\) 是代理模型对真实 Token 的实际输出概率。

然后进行一元线性回归：

\[
\boxed{
\log p_S(t_i\mid t_{<i})
\approx \beta s_i+\alpha
}
\]

得到斜率 \(\beta\) 和截距 \(\alpha\)。

主实验使用 GPT-2 XL 作为代理模型。

### Probability Approximation：输出概率近似

将代理模型得到的回归参数迁移到目标模型。

对目标模型的每个真实 Token，先获取其对应的生成 Token，再计算语义相似度 \(s_i\)。

利用回归关系估计目标模型对真实 Token 的对数概率：

\[
\boxed{
\log\widetilde p_T(t_i\mid t_{<i})
=
\beta s_i+\alpha
}
\]

其中 \(p_T\) 表示目标模型的真实概率，\(\widetilde p_T\) 表示估计概率。

### Approximate Perplexity：近似困惑度

将所有 Token 的近似对数概率求平均，再取负指数：

\[
\boxed{
\widetilde{PPL}(x)
=
\exp\left(
-\frac{1}{n}
\sum_{i=1}^{n}
(\beta s_i+\alpha)
\right)
}
\]

最后使用 PPL 作为成员推断分数：
- PPL 越低：越可能属于 Member。
- PPL 越高：越可能属于 Non-member。

### First Generated Token：只使用第一个生成 Token

对于每个原始 Token，都单独输入其前面的真实 Token 作为前缀，并只获取第一个生成结果。

不使用一次连续生成得到的后续 Token 进行估计，避免自回归生成过程中的误差累积。