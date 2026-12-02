文章链接：https://ieeexplore.ieee.org/document/9833649/

论文：Membership Inference Attacks From First Principles（IEEE S&P 2022）

## 问题
传统 Membership Inference Attack（MIA）通过观察模型对某个样本的预测结果，判断该样本是否参与了模型训练。

此前的 MIA 主要使用 Accuracy、AUC 等平均性能指标评价攻击效果。但这些指标存在一个问题：它们衡量的是攻击对整体样本的平均判断能力，无法反映攻击者能否以极高置信度识别出少量成员样本。

例如，一个攻击即使整体 Accuracy 达到 60%，也可能无法在极低误报率下可靠地识别任何成员。而在隐私攻击中，即使只能准确识别少量用户，也可能构成严重的隐私泄漏。

因此，作者认为传统 MIA 的评价方式存在不足，需要重新考虑攻击目标。

此外，还存在两个技术问题：
1. 样本难度差异： 不同样本对模型而言难度不同。某些样本即使没有参与训练，模型也能很好地预测；另一些样本只有参与训练后，模型才能正确预测。因此，不能简单使用统一的 loss 阈值判断成员身份。
2. 成员与非成员分布的估计： 即使针对每个样本分别建立成员和非成员的判断标准，如何准确估计这两种情况下模型输出的概率分布，尤其是分布尾部，仍然是一个问题。
总结
提出 LiRA（Likelihood Ratio Attack），一种基于似然比的成员推断攻击方法。

其核心思想是：不再使用统一的 loss 阈值判断成员身份，而是针对每个待检测样本，利用 Shadow Models 分别估计模型训练过该样本（IN）和未训练过该样本（OUT）时的输出分布，再通过似然比判断目标模型更符合哪一种情况。

同时，作者提出使用低误报率下的真正例率（TPR at low FPR）评价 MIA，并通过 Logit Scaling、Gaussian Distribution Fitting 和 Multiple Queries 等技术提高攻击效果。

实验表明，LiRA 在低 FPR 区域显著优于此前的 MIA 方法。作者还发现，模型对部分异常分布（OOD）样本存在更强的记忆，这些样本也更容易受到成员推断攻击。

## 思路
作者首先重新审视 MIA 的攻击目标。

传统攻击主要关注：
\[
\text{Accuracy},\quad \text{AUC}
\]

但作者认为，隐私攻击不应该只关注平均情况下能识别多少样本，而应该关注：
\[
\boxed{\text{在极低 FPR 下，能够可靠识别多少成员？}}
\]

因此，将攻击目标调整为固定低 FPR 下最大化 TPR。

接下来，作者从统计假设检验的角度建立攻击方法。

1. 从全局判断转向逐样本判断
传统 LOSS Attack 主要根据模型对目标样本的 loss 判断成员身份：
\[
A(x,y)=\ell(f(x),y)
\]
如果 loss 足够低，就认为该样本可能参与过训练。
但这种方法存在一个问题：不同样本本身的难度不同。
例如：
- 样本 A：即使没有参与训练，模型也能正确预测，因此 IN 和 OUT 的 loss 都很低。
- 样本 B：只有参与训练后，模型才能很好地预测，因此 IN 和 OUT 的 loss 差异很大。
因此，相同的 loss 对不同样本具有不同的成员推断意义。
作者由此引入 Per-example Calibration，针对每个样本分别建立 IN 和 OUT 的参考分布，而不是使用统一阈值。

2. 使用 Shadow Models 估计 IN/OUT 分布
对于待检测样本：
\[
(x,y)
\]
训练多个 Shadow Models，并控制该样本是否出现在各个 Shadow Model 的训练集中。
分成两组：
- IN Models：训练集包含该样本。
- OUT Models：训练集不包含该样本。
分别记录模型对该样本的预测结果，得到：
\[
Q_{\mathrm{in}}(x,y)
\]
和：
\[
Q_{\mathrm{out}}(x,y)
\]
其中，二者表示模型在 IN 和 OUT 两种训练条件下，对该样本产生的输出分布。
这样就可以为每个样本建立独立的成员和非成员参考标准。

3. 使用 Likelihood Ratio 判断成员身份
如果目标模型对样本的输出为 \(s\)，那么分别计算：
\[
P(s\mid IN)
\]
和：
\[
P(s\mid OUT).
\]
构造似然比：
\[
\boxed{
LR(x,y)=
\frac{P(s\mid IN)}
{P(s\mid OUT)}
}
\]
判断逻辑：
- \(LR\) 越大：目标模型的表现越符合训练过该样本的情况。
- \(LR\) 越小：目标模型的表现越符合没有训练过该样本的情况。
这里的关键不是单纯看 loss 是否足够低，而是看目标模型的表现相对于该样本自身的 IN/OUT 参考分布处于什么位置。

4. 使用 Gaussian Distribution 估计分布
理论上，可以直接使用 Shadow Models 的输出构造 IN/OUT 分布，但实际样本数量有限，很难准确估计完整分布。
因此，作者采用 Gaussian Distribution 进行参数化估计：
\[
Q_{\mathrm{in}}(x,y)
\approx
\mathcal N(\mu_{\mathrm{in}},\sigma_{\mathrm{in}}^2)
\]
\[
Q_{\mathrm{out}}(x,y)
\approx
\mathcal N(\mu_{\mathrm{out}},\sigma_{\mathrm{out}}^2).
\]
再利用 Gaussian PDF 计算似然比。
不过，作者发现原始 Confidence 和 Cross-Entropy Loss 的分布并不适合直接进行 Gaussian 拟合。
于是引入 Logit Scaling：
\[
\boxed{
\phi(p)=\log\frac{p}{1-p}
}
\]
其中：
\[
p=f(x)_y.
\]
将模型对真实标签的预测置信度转换到 Logit 空间，使其分布更接近 Gaussian，从而提高参数估计和似然比计算的效果。
需要注意：这里变换的是模型置信度 \(p\)，最终拟合的是变换后统计量的 IN/OUT 分布，而不是直接拟合原始 CE Loss。

5. 提出 Online LiRA 和 Offline LiRA
作者进一步考虑攻击者的实际能力。
- Online LiRA： 同时估计 IN 和 OUT 两种分布，计算完整的似然比。
- Offline LiRA： 只估计 OUT 分布，将目标模型的表现与未训练过该样本时的参考分布进行比较。

Offline LiRA 不需要为每个样本构建完整的 IN 分布，因此可以降低 Shadow Models 的训练成本。
实验表明，Offline LiRA 虽然略弱于 Online LiRA，但仍然能够取得较好的攻击效果。

## 使用方法和技巧
### Low-FPR Evaluation：低误报率评价
使用 ROC 曲线评价攻击效果：

\[
TPR=\frac{TP}{TP+FN}
\]

\[
FPR=\frac{FP}{FP+TN}
\]

其中：
- TPR：实际成员中被正确识别为成员的比例。
- FPR：实际非成员中被错误识别为成员的比例。

重点观察：

\[
TPR@FPR=0.1\%
\]

以及：

\[
TPR@FPR=0.001\%.
\]

建议同时绘制对数坐标下的完整 ROC 曲线，而不是只报告 AUC。

### Per-example Calibration：逐样本分布校准
这是 LiRA 最重要的设计。

对于每个待检测样本，分别建立：

\[
Q_{\mathrm{in}}(x,y)
\]

和：

\[
Q_{\mathrm{out}}(x,y).
\]

需要注意论文中的符号区别：
- \(Q_{\mathrm{in/out}}\)：模型参数的 IN/OUT 分布。
- \(\widetilde Q_{\mathrm{in/out}}\)：目标样本对应的统计量（最初定义为 loss）的 IN/OUT 分布。

不再使用统一的 loss 阈值，而是根据每个样本自身的参考分布判断成员身份。

### Gaussian Likelihood Ratio：高斯似然比估计
利用 Shadow Models 收集每个样本的 IN/OUT 预测结果，估计：

\[
\mu_{\mathrm{in}},\quad
\sigma_{\mathrm{in}}^2
\]

\[
\mu_{\mathrm{out}},\quad
\sigma_{\mathrm{out}}^2.
\]

然后计算：

\[
\boxed{
LR=
\frac{
\mathcal N(s;\mu_{\mathrm{in}},\sigma_{\mathrm{in}}^2)
}{
\mathcal N(s;\mu_{\mathrm{out}},\sigma_{\mathrm{out}}^2)
}
}
\]

其中 \(s\) 是经过 Logit Scaling 的模型置信度。

这里使用高斯分布而不是直接使用经验分布，有两个好处：
1. 减少估计分布所需的 Shadow Models 数量。
2. 可以估计经验样本范围之外的分布尾部，从而更好地支持极低 FPR 下的攻击。

### Logit Scaling：置信度变换
原始模型置信度：

\[
p=f(x)_y
\]

取值范围：

\[
p\in[0,1].
\]

直接对 \(p\) 或 CE Loss：

\[
\ell=-\log p
\]

进行 Gaussian 拟合效果较差。

因此使用：

\[
\phi(p)=\log\frac{p}{1-p}.
\]

论文还给出了一个数值上更稳定的等价形式：

\[
\phi_{\mathrm{stable}}(p)
=
\log f(x)_y-
\log\sum_{y'\neq y}f(x)_{y'}.
\]

当 \(p\) 非常接近 1 时，第二种形式更加稳定，因为它不需要直接计算 \(1-p\)。

如果可以访问模型 Softmax 之前的输出 \(z(x)\)，还可以使用 Hinge：

\[
\ell_{\mathrm{Hinge}}(x,y)
=
z(x)_y-\max_{y'\neq y}z(x)_{y'}.
\]

它与 Logit Scaling 的统计效果接近，而且计算更简单。

### Online LiRA 与 Offline LiRA
- Online LiRA
针对每个目标样本，分别训练 IN 和 OUT Shadow Models：
\[
D_{\mathrm{IN}}=D_{\mathrm{attack}}\cup\{(x,y)\}
\]
\[
D_{\mathrm{OUT}}=D_{\mathrm{attack}}\setminus\{(x,y)\}.
\]
分别估计两种分布，再计算完整似然比。

- Offline LiRA
提前训练 Shadow Models，只估计 OUT 分布。
假设：
\[
Z\sim\mathcal N(\mu_{\mathrm{out}},\sigma_{\mathrm{out}}^2)
\]
则计算：
\[
\boxed{
\Lambda=1-\Pr[Z>\phi(f(x)_y)]
}
\]
即计算目标模型的置信度在 OUT 分布下有多异常。
目标模型的置信度越高于 OUT 模型通常产生的置信度，越倾向于判断为成员。

### Multiple Queries：利用数据增强进行多次查询
对于目标样本 \(x\)，生成多个增强版本：

\[
x_1,x_2,\ldots,x_m.
\]

分别查询 Target Model 和 Shadow Models，获得一个多维统计向量：

\[
\mathbf{s}(x)=
[\phi(f(x_1)_y),\ldots,\phi(f(x_m)_y)].
\]

然后拟合多维 Gaussian：

\[
Q_{\mathrm{in/out}}
\approx
\mathcal N(\boldsymbol\mu_{\mathrm{in/out}},
\sigma_{\mathrm{in/out}}^2I).
\]

最后计算多维似然比。

技巧： 优先使用模型训练时可能采用的数据增强，而不是任意添加随机扰动。

实验发现，CIFAR-10 中只使用两次查询，就获得了大部分收益；从18次增加到162次几乎没有额外收益。

### Global Variance：Shadow Models 数量不足时共享方差
当 Shadow Models 数量较少时，逐样本估计方差容易不准确。

作者提出：
- 每个样本仍然单独估计 IN/OUT 均值。
- 所有样本共享 IN/OUT 方差估计。

即：

\[
\mu_{\mathrm{in/out}}(x)
\]

仍然逐样本计算，而：

\[
\sigma_{\mathrm{in/out}}^2
\]

使用全局估计。

实验发现，当 Shadow Models 少于约64个时，这种方法效果更好；数量充足后，逐样本方差估计更有优势。

### Memorization Analysis：利用 IN/OUT 分布差异研究模型记忆
作者通过比较：

\[
Q_{\mathrm{in}}(x,y)
\]

和：
\[
Q_{\mathrm{out}}(x,y)
\]

研究不同样本的记忆程度。

对于样本，定义一个简单的 Privacy Score：

\[
\boxed{
d(x,y)=
\frac{|\mu_{\mathrm{in}}-\mu_{\mathrm{out}}|}
{\sigma_{\mathrm{in}}+\sigma_{\mathrm{out}}}
}
\]

分数越高，说明模型是否训练过该样本越容易被区分，样本的隐私泄漏风险越高。

实验发现：
- 正常分布的 CIFAR-10 样本，Privacy Score 通常较低。
- 来自 CINIC-10 的分布外样本，分数更高。
- 随机错误标注的 CIFAR-10 样本，分数最高。
这说明异常样本更容易被模型个体化记忆，因此更容易受到 MIA 攻击。