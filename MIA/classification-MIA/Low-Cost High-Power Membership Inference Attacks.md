文章链接：https://arxiv.org/abs/2312.03262v3

## 问题

现有 MIA 方法主要存在两个问题：

1. 计算成本高： LiRA 等强攻击依赖大量 Reference Models，通过训练包含目标样本（IN）和不包含目标样本（OUT）的参考模型，估计目标样本在两种情况下的输出分布。但 Online MIA 需要针对每个待检测样本重新训练 IN/OUT models，计算开销很大；而 Reference Models 数量不足时，LiRA 的分布估计又容易不稳定。

2. 攻击能力和鲁棒性不足： 不同 MIA 方法在不同实验环境下表现不一致。例如，部分方法整体 AUC 较高，但在极低 FPR 下识别能力较弱；部分方法容易受到数据分布偏移、OOD non-member、Reference Model 数量及模型架构差异的影响。

作者认为，现有方法没有充分利用两类信息：一类是 Reference Models 提供的样本难度信息，另一类是 Population Data 提供的样本间相对差异。

因此，作者希望设计一种新的统计检验方法，在减少 Reference Model 训练成本的同时，充分利用 Population Samples，提高 MIA 在不同 FPR 区间下的攻击能力和鲁棒性。


## 总结

提出 RMIA（Robust Membership Inference Attack），一种基于 Pairwise Likelihood Ratio Test 的成员推理攻击方法。

其核心思想是：不再只判断目标样本 \(x\) 是否具有较高的 membership probability，而是将 \(x\) 与从总体数据分布 \(\Pi\) 中抽取的其他样本 \(z\) 逐一比较，判断目标模型对 \(x\) 的异常拟合程度是否高于 \(z\)。

RMIA 首先利用 Bayes Rule，将难以直接计算的模型似然比转换为：

\[
LR_\theta(x,z)=
\frac{P(x|\theta)/P(x)}
{P(z|\theta)/P(z)}
\]

其中：
- \(P(x|\theta)\)：目标模型对样本 \(x\) 的预测概率。
- \(P(x)\)：Reference Models 对 \(x\) 的总体预测概率，用于校准样本本身的难度。
- \(P(z|\theta)/P(z)\)：样本 \(z\) 在目标模型上的相对拟合程度。
随后，RMIA 统计有多少比例的 \(z\) 被 \(x\) 击败，将这个比例作为最终 membership score。

为了降低计算成本，作者进一步设计 Offline RMIA：只使用预训练的 OUT Reference Models，并通过线性近似估计缺失的 IN 部分，从而不需要针对每个待检测样本重新训练 IN models。

实验表明，RMIA 在 Reference Models 很少、OOD non-member、数据分布偏移以及模型架构不匹配等场景下，整体表现优于多种已有攻击。在只有一个 Reference Model 时，仍能取得较强的攻击能力；在大量模型条件下，Offline RMIA 的表现也能接近 Online 攻击。


## 思路

作者首先从 MIA 的假设检验问题出发，重新分析现有方法为什么会损失攻击能力。

1. 将传统的 Null Hypothesis 拆分为多个具体的比较场景
传统 MIA 判断：
\[
H_{\text{in}}:x\in S
\]
\[
H_{\text{out}}:x\notin S
\]
作者认为，直接把所有 non-member 情况看成一个整体过于粗糙。
如果 \(x\) 没有参与训练，那么可以假设原本属于 \(x\) 的训练位置被另一个随机样本 \(z\sim\Pi\) 替代。
因此，可以构造多个具体的比较场景：
\[
x\text{ vs. }z_1
\]
\[
x\text{ vs. }z_2
\]
\[
\cdots
\]
每个 \(z\) 都代表一种可能的 non-member 情况。
这样，原本单一的 Null Hypothesis 就被拆成多个 Pairwise Hypothesis Test。作者通过组合这些检验，获得更加精细的 membership 判断。

2. 利用 Bayes Rule 将难以计算的模型似然比转换为样本概率比
首先定义：
\[
LR_\theta(x,z)
=
\frac{P(\theta|x)}
{P(\theta|z)}
\]
其中 \(P(\theta|x)\) 表示训练数据包含 \(x\) 时，训练算法生成当前模型 \(\theta\) 的概率。
直接计算模型生成概率比较困难，因此利用 Bayes Rule：
\[
P(\theta|x)
=
\frac{P(x|\theta)P(\theta)}{P(x)}
\]
代入并约去公共项：
\[
\boxed{
LR_\theta(x,z)=
\frac{P(x|\theta)/P(x)}
{P(z|\theta)/P(z)}
}
\]
这里的关键是引入 \(P(x)\) 和 \(P(z)\)，对不同样本本身的难度进行校准。
例如，某个样本在所有模型上都很容易分类，那么即使目标模型对它的预测概率很高，也不一定说明它是 member。
相反，如果一个困难样本在目标模型上的预测概率明显高于普通模型的表现，那么它可能具有更强的 membership signal。

3. 通过 Population Calibration 构造最终 Membership Score
定义：
\[
\boxed{
Score_{\text{MIA}}(x;\theta)
=
P_{z\sim\Pi}
[LR_\theta(x,z)\geq\gamma]
}
\]
即统计有多少比例的 population samples \(z\)，其相对拟合程度低于目标样本 \(x\)。
其中：
- \(\gamma\)：Pairwise LR Test 的阈值，控制 \(x\) 必须比 \(z\) 强多少才算获胜。
- \(\beta\)：最终 membership 判定阈值，控制需要多少比例的 \(z\) 被 \(x\) 击败。
最终：
\[
Score_{\text{MIA}}(x;\theta)\geq\beta
\Rightarrow MEMBER
\]
特别地，当 \(\gamma=1\) 时：
\[
Score(x)=P_z[R(x)\geq R(z)]
\]
其中：
\[
R(u)=\frac{P(u|\theta)}{P(u)}
\]
此时 Score 相当于 \(R(x)\) 在 Population 中的分位数。对于来自相同总体分布的 non-member，预期有：
\[
FPR\approx1-\beta
\]
因此可以通过调整 \(\beta\) 控制预期 FPR。

4. 通过 Bayes 估计降低 Reference Models 的需求
理论上：
\[
P(x)=
\sum_{\theta'}P(x|\theta')P(\theta')
\]
即需要利用不同 Reference Models 对 \(x\) 的预测概率估计总体 baseline。
作者设计了两种实现：
- Online RMIA： 对每个待检测样本 \(x\)，分别训练包含 \(x\) 的 IN models 和不包含 \(x\) 的 OUT models，通过两类模型共同估计 \(P(x)\)。估计更加直接，但需要为每个 query 重新训练模型，成本较高。

- Offline RMIA： 只使用提前训练好的 OUT models，计算：
\[
P_{\text{OUT}}(x)
\]
然后利用线性关系近似缺失的 IN 部分：
\[
P_{\text{IN}}(x)
=
aP_{\text{OUT}}(x)+b
\]
结合 \(a+b=1\)，得到：
\[
\boxed{
P(x)\approx
\frac{(1+a)P_{\text{OUT}}(x)+(1-a)}{2}
}
\]
其中 \(a\) 是通过已有模型进行经验校准的参数，论文实验使用 \(a=0.3\)。
这样就不需要为每个新的 \(x\) 专门训练 IN models，能够显著降低攻击成本。

5. 解释现有攻击为什么会损失信息
作者进一步将现有攻击理解为 RMIA 的简化版本：
- Attack-P：主要利用目标模型的预测概率，忽略样本之间的难度差异，相当于没有充分利用 \(P(x)/P(z)\) 的校准信息。
- Attack-R：利用 Reference Models 对样本进行校准，但没有充分利用 \(z\) 提供的相对比较信息。
- LiRA：通过 IN/OUT 模型建立目标样本的似然分布。作者从 Bayes 视角指出，LiRA 可以被理解为 RMIA 的一种 average-case、缺少 population calibration 的形式。它将多个可能的比较场景聚合，损失了逐个 pairwise test 所保留的信息。
因此，RMIA 的核心优势是同时利用 Reference Models 和 Population Samples，而不是只依赖其中一种信息。


## 使用方法和技巧

### 1. Pairwise Likelihood Ratio：样本间似然比

核心计算公式：

\[
LR_\theta(x,z)=
\frac{P(x|\theta)/P(x)}
{P(z|\theta)/P(z)}
\]

其中：
- \(LR\geq\gamma\)：认为 \(x\) 相对于 \(z\) 更具有 membership 证据。
- \(LR<\gamma\)：认为 \(z\) 没有被 \(x\) 击败。
对于分类模型：
\[
P(x|\theta)=f_\theta(x_{\text{features}})_{x_{\text{label}}}
\]

即目标模型对真实类别的 Softmax 概率。

注意，\(P(x)\) 是 Bayes Rule 中的归一化项，不等于数据分布的概率密度 \(\pi(x)\)。

### 2. Population Calibration：总体分位数校准

通过随机抽取多个 \(z\sim\Pi\)，计算：

\[
Score(x)=
\frac{1}{N}
\sum_{i=1}^{N}
\mathbf 1[LR_\theta(x,z_i)\geq\gamma]
\]

Score 越高，说明 \(x\) 的异常拟合程度超过了越多普通样本。

实际实验中，作者默认使用目标模型的所有 non-member 样本作为 \(z\) 的候选集合，并排除当前查询样本 \(x\)。

### 3. Offline / Online RMIA：不同计算预算下的实现
- Online：同时使用 IN 和 OUT models，直接估计 \(P(x)\)，计算成本较高。
- Offline：只使用 OUT models，通过线性近似估计 IN 部分，避免针对每个 query 训练新的模型。

实验中，RMIA 仅使用一个 Reference Model 时，在 CIFAR-10 上的 AUC 达到 68.64%，高于 Attack-R 的 63.65% 和 LiRA Offline 的 53.20%。

### 4. Routing-free Multi-query Enhancement：多次查询增强

作者进一步利用图像增强提高攻击能力。

对同一个查询样本进行多种简单变换，例如：
- Mirror：镜像变换。
- Shift：平移变换。

分别执行 Pairwise LR Test，并采用多数投票判断 \(x\) 是否击败 \(z\)。

论文使用 18 个增强查询，报告 RMIA 在零 FPR 下的 TPR 相比 LiRA 提高约 4 倍，AUC 提高约 4.6 个百分点。

这种方法通过增加模型推理次数提高攻击能力，不需要重新训练 Reference Models。