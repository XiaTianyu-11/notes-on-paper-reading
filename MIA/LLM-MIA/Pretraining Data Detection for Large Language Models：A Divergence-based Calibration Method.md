文章链接：https://aclanthology.org/2024.emnlp-main.300/

## 问题

LLM 的预训练语料通常不公开，因此无法直接判断某段文本是否被用于模型预训练。这使得研究者难以验证模型是否使用了未经授权的版权文本、私人信息，以及模型在下游任务上的表现究竟来自泛化能力还是对测试数据的提前记忆。

现有的黑盒预训练数据检测方法主要利用模型对文本中各 token 的预测概率判断成员身份。其中，Min-K% Prob 假设非训练文本通常包含一些低概率 token，而训练文本中的 token 通常具有较高概率。

但这种方法存在一个问题：模型对 token 的预测概率不仅受到是否记忆过该文本的影响，还受到 token 本身出现频率的影响。

例如：
- 非训练文本中的常见词，即使模型没有见过整段文本，也可能因为词频较高而获得较高预测概率，导致被误判为成员。
- 训练文本中的低频词，即使模型见过，也可能因为本身较为罕见而获得较低预测概率，导致被误判为非成员。
因此，原始 token 概率混淆了模型对文本的记忆与 token 本身的普遍出现频率。

作者希望解决的问题是：如何排除 token 背景词频对模型预测概率的干扰，使其更准确地反映模型对预训练文本的记忆？

## 总结

提出 DC-PDD（Divergence-based Calibration for Pretraining Data Detection），一种基于分布差异校准的 LLM 预训练数据成员推断方法。

核心思想是：利用公开参考语料估计 token 的背景出现频率，将其与目标 LLM 对相应 token 的预测概率进行交叉熵计算，得到校准后的 token 分数，再汇总为文本级检测分数。

相比已有方法：
- 不需要额外训练影子模型或参考模型。
- 不需要访问目标模型整个词表的 next-token 概率分布，只需要获取待检测文本中各 token 的预测概率。
- 通过上界截断和首次出现筛选，减少极端低频 token 和文本内部重复 token 对检测结果的干扰。
此外，作者构建了中文预训练数据检测 benchmark——PatentMIA，用于验证方法在中文环境下的有效性。

实验表明，DC-PDD 在 BookMIA 和 PatentMIA 上明显优于 Min-K% Prob 等方法，在 WikiMIA 上也具有竞争力，但并非所有模型上都优于 Min-K%++ Prob。

## 思路

作者首先发现，Min-K% Prob 直接使用模型对 token 的原始预测概率，无法区分 token 本身的普遍出现频率与模型对训练文本的记忆。

因此，作者引入 Divergence from Randomness（DFR，偏离随机性）思想：一个 token 如果本身在语料中很少出现，但模型仍然能够以较高概率预测它，那么这种预测表现可能包含更有价值的成员信息。

但目标模型的真实预训练语料通常无法获取，因此作者使用公开参考语料估计 token 的背景频率，并通过以下步骤实现校准。

1. Token Probability Distribution：获取模型预测概率

将待检测文本输入目标 LLM，利用自回归模型的 teacher forcing 机制，获取每个真实 token 在前序上下文条件下的预测概率：
\[
p(x_i;M)=p(x_i\mid x_{<i};M)
\]

2. Token Frequency Distribution：估计背景词频

由于无法直接获取目标模型的真实预训练语料 \(D\)，作者使用公开参考语料 \(D'\) 估计 token 的出现频率：
\[
p(x_i;D')=
\frac{\operatorname{count}(x_i)+1}
{N'+|V|}
\]

其中使用 Laplace Smoothing，避免 token 在参考语料中没有出现时产生零概率。

3. Score Calculation：计算校准分数

将模型预测概率与参考语料的 token 频率结合，计算每个 token 的交叉熵贡献：
\[
\boxed{
\alpha_i=-p(x_i;M)\log p(x_i;D')
}
\]

其中：
- 模型预测概率越高，说明模型越确信该 token。
- 背景词频越低，说明该 token 越罕见，其信息量越大。
因此，模型对低频 token 仍然具有较高预测概率时，会得到较高的校准分数。

4. 改进一：LUP（Limiting the Upper bound）

作者发现，极低频 token 可能产生非常大的校准分数，导致少数 token 主导整段文本的检测结果。

因此设置超参数 \(a\)，限制每个 token 分数的上界：
\[
\alpha_i=\min(\alpha_i,a)
\]

避免极端高分 token 对最终结果产生过大的影响。

5. 改进二：SFO（Selecting the First Occurrence）

作者发现，同一个 token 在文本中重复出现时，后续出现位置的预测概率通常更高，因为模型已经在前文中见过这个 token。

这种概率提升不一定来自预训练阶段的记忆。

因此，作者只保留每个 token 在待检测文本中首次出现时对应的校准分数，并计算平均值：
\[
\boxed{
\beta=
\frac{1}{|FOS(x)|}
\sum_{x_j\in FOS(x)}\alpha_j
}
\]

其中 \(FOS(x)\) 表示文本中所有 token 首次出现的位置集合。

6. Binary Decision：判断成员身份

最后根据阈值 \(\tau\) 判断：
\[
Decision(x,M)=
\begin{cases}
1,&\beta\geq\tau\\
0,&\beta<\tau
\end{cases}
\]

分数越高，越倾向于认为文本属于目标模型的预训练语料。

## 使用方法和技巧

### Token Frequency Distribution：利用参考语料统计背景词频

目标模型的真实预训练语料通常不可访问，因此需要使用公开参考语料近似估计 token 的背景频率。

作者使用：
- 英文：约 15GB 的 C4 子集。
- 中文：约 15GB 的 ChineseWebText 子集。

先使用目标模型对应的 tokenizer 对参考语料进行分词，再统计每个 token 的出现次数，形成词频表。

这一步可以离线完成，后续检测文本时直接查询词频即可，不需要重复遍历整个参考语料。

### Cross-Entropy Calibration：利用交叉熵校准 token 概率

核心公式：

\[
\alpha_i=-p(x_i;M)\log p(x_i;D')
\]

将模型预测概率与 token 背景频率结合，降低常见词高预测概率对成员推断的干扰。

### LUP：限制极端高分 token

\[
\alpha_i=\min(\alpha_i,a)
\]

通过上界截断，防止极少数低频 token 产生过大的校准分数，进而主导文本级检测结果。

### SFO：只保留首次出现的 token

通过 \(FOS(x)\) 筛选文本中每个 token 的首次出现位置，避免重复 token 因为前文已经出现过而获得更高预测概率。

最后对保留的 token 分数求平均，得到文本级检测分数。