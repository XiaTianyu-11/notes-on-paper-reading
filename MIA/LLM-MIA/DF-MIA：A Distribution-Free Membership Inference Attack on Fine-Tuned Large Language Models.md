文章链接：https://ojs.aaai.org/index.php/AAAI/article/view/32012

## 问题

传统的 LLM MIA 主要通过模型对待测样本的 loss 或 token 概率判断其是否属于训练集。但在 Fine-tuning 场景下，直接使用传统 MIA 存在两个问题：

1. **预训练记忆干扰：** LLM 通常采用 Pre-training + Fine-tuning 的训练范式。一个样本即使没有参与当前的 Fine-tuning，也可能已经出现在 Pre-training 数据集中，因此 Target Model 仍然可能对它产生较低的 loss，导致其被错误判定为 Fine-tuning Member（FP）。因此，需要区分模型在预训练阶段和微调阶段分别获得的记忆。
2. **Reference Model 的数据分布难以获取：** LiRA 等 Reference-based MIA 通常需要利用与 Target Model 微调数据分布相似的数据训练 Reference Model，以消除样本自身难度的影响。但实际场景下，攻击者往往无法获得目标微调数据的完整分布，难以构造高质量的 Reference Model。

因此，本文希望在不依赖目标微调数据分布的情况下，构造一个能够有效校准样本难度的 Reference Model，同时尽可能区分预训练记忆和微调记忆。

## 总结

提出 DF-MIA（Distribution-Free Membership Inference Attack），一种专门针对 Fine-tuned LLM 的 Reference-based MIA 框架。

其核心思想是：直接利用待测样本集合构造 Reference Dataset，从与 Target Model 相同的 Base Model 出发进行微调，得到 Reference Model。为了避免待测集合中的 Member 污染 Reference Model，提出两个阶段：

1. **Weight-based Data Augmentation：** 利用已有 Primary Attack 估计每个样本属于 Nonmember 的可能性，通过 Softmax 将其转换为权重，并按照权重复制样本，使 Reference Dataset 更倾向于包含 Nonmember。
2. **Perturbation on High-weight Data：** 对高权重样本进行扰动，降低其中可能混入的 FN Member 对 Reference Model 的直接影响，进一步提高 Member 与 Nonmember 的区分能力。

最后，比较 Target Model 和 Reference Model 对原始待测样本的 loss 差异，完成 Membership Inference。

## 思路

作者首先从传统 Loss Attack 和 Reference-based MIA 的问题出发，发现 Fine-tuning MIA 不能简单沿用 Pre-training MIA 的思路。

因为一个样本即使没有参与 Fine-tuning，也可能已经被 Pre-training 阶段记忆。因此，作者提出使用 Target Model 对应的 Base Model 作为 Reference Model 的初始化模型：

\[
\zeta \xrightarrow{\text{Target Fine-tuning}}\theta
\]

\[
\zeta \xrightarrow{\text{Reference Fine-tuning}}\psi
\]

其中，\(\zeta\) 是共同的 Base Model，\(\theta\) 是 Target Model，\(\psi\) 是最终构造的 Reference Model。

这样可以尽量控制两者共有的预训练知识，重点比较微调阶段对样本造成的影响。

接下来，作者发现 Reference Model 的训练数据可以直接从待测样本集合中构造，不需要额外寻找与 Target Training Set 同分布的公开数据。

但待测样本集合同时包含 Member 和 Nonmember，如果直接全部用于 Reference Fine-tuning，就可能让 Reference Model 也记住 Member，削弱原本的 Membership Signal。

因此提出两个阶段：

- **Stage 1：Weight-based Data Augmentation**

  首先使用一个已有的 Primary Attack 对所有待测样本进行评分。

  例如：

  \[
  p(x)=L(\theta,x)
  \]

  或者：

  \[
  p(x)=L(\theta,x)-d(x)
  \]

  其中，\(p(x)\) 越大，表示样本越可能是 Nonmember。

  然后对所有样本的评分进行 Softmax，得到对应权重：

  \[
  w(x_i)=[softmax(P)]_i
  \]

  根据权重复制样本，构造原始 Reference Dataset：

  \[
  D_{raw}=\bigcup_{i=1}^{n}Aug(w(x_i),x_i,m)
  \]

  其中，\(m\) 是预设的 Reference Dataset 规模，每个样本的复制次数为：

  \[
  m\times w(x_i)
  \]

  这样，Primary Attack 越认为某个样本是 Nonmember，它在 Reference Dataset 中的占比就越高。

  最终希望 Reference Model 能够充分学习 Nonmember，从而降低其对应的 Reference Loss。

- **Stage 2：Perturbation on High-weight Data**

  Stage 1 仍然存在一个问题：Primary Attack 可能将真正的 Member 错误地判断为 Nonmember，即 FN。

  这些 FN 会获得较高权重，并被大量复制到 Reference Dataset 中，导致 Reference Model 也直接学习了这些 Member。

  于是作者利用一个观察：真正的 Nonmember 和 FN Member 的区别在于，前者没有经过 Target Fine-tuning，而后者已经经过了 Fine-tuning。

  因此，对高权重样本进行 Perturbation，不再让 Reference Model 直接学习这些高权重样本的原始文本，而是学习它们的扰动邻居。

  例如：

  原始文本：

  British scientists said on Wednesday ...

  扰动后：

  American scientists said on Monday ...

  或者：

  British researchers said on Wednesday ...

  作者认为，邻居样本的 Fine-tuning 对容易学习的 Nonmember 仍然具有一定泛化效果，但对于难以学习的样本以及 FN Member，邻居训练对原始样本 loss 的降低作用较弱。

  因此，这种方式可以减少 FN Member 对 Reference Model 的直接影响，同时保留容易学习的 Nonmember 信号。

  最终对高权重数据中 Top-\(r\%\) 的样本进行扰动，得到 Reference Dataset \(N\)。

完成两个阶段后，从 Base Model 出发进行微调：

\[
\psi=\Omega(\zeta,N)
\]

得到最终 Reference Model。

最后，对原始待测样本计算：

\[
s(x)=L(\theta,x)-L(\psi,x)
\]

如果：

\[
s(x)<\gamma
\]

则判定为 Member，否则判定为 Nonmember。

其本质是：Target Model 更应该记住真正的 Fine-tuning Member，而 Reference Model 则通过定向学习 Nonmember，形成一个用于校准的对照模型。

## 使用方法和技巧

### 1. Base Model Initialization：使用相同的预训练模型初始化

Target Model 和 Reference Model 都从同一个 Base Model 出发。

这样可以尽量控制预训练阶段已经获得的知识，减少 Pre-training Membership 对 Fine-tuning MIA 的干扰。

### 2. Primary Attack：利用已有 MIA 产生样本权重

使用已有 MIA 作为初级攻击，计算每个样本的 Nonmember 置信度。

作者测试了 Loss Attack、Neighbour Attack、LiRA-Base、LiRA-Candidate 和 Min-k% 等方法。

DF-MIA 不要求固定使用某一种 Primary Attack，可以将其作为一个通用的权重生成模块。

### 3. Weight-based Replication：按照样本权重进行复制

利用 Softmax 将 Primary Attack 的评分转换成权重，再按照权重分配样本复制次数：

\[
n_i=m\times w(x_i)
\]

通过增加高权重样本在 Reference Dataset 中的比例，放大 Nonmember 信号。

### 4. High-weight Data Perturbation：对高权重样本进行扰动

对 Top-\(r\%\) 高权重数据进行扰动，降低 FN Member 被 Reference Model 直接学习的影响。

需要注意，扰动并不是重新定义待测样本的 Membership 标签，而是用于构造 Reference Dataset。最终仍然判断原始样本是否为 Member。

### 5. Reference-based Loss Calibration：使用两个模型的 Loss 差异进行判断

最终利用：

\[
s(x)=L(\theta,x)-L(\psi,x)
\]

进行成员推断。

- Member：Target Loss 较低，Reference Loss 相对较高，因此分数较小。
- Nonmember：Reference Model 通过定向训练将其 loss 降低，因此分数较大。

### 6. Hyperparameter Selection：超参数选择

作者在 GPT-Neo-1.3B 和 AGNews 上进行超参数实验，最终选择：

- Reference Dataset Volume：\(m=30000\)
- Perturbation Rate：\(r=50\%\)

同时发现，待测文本长度增加时，攻击性能通常也会提升。

### 7. Ablation Study：验证两个阶段的作用

在 GPT-Neo-1.3B + AGNews 设置下：

| 方法 | AUC | TPR@1%FPR |
|---|---:|---:|
| Primary Attack | 0.754 | 2.1% |
| 去掉 Data Augmentation | 0.803 | 2.7% |
| 去掉 Perturbation | 0.844 | 9.6% |
| 完整 DF-MIA | **0.879** | **9.8%** |

说明 Weight-based Data Augmentation 是主要性能来源，Perturbation 则进一步改善了整体区分能力。

### 8. Experimental Results：主要实验结果

作者使用三个数据集：

- WikiText-103
- AGNews
- XSum

以及三个模型：

- GPT-Neo-1.3B
- OPT-2.7B
- LLaMA-3-8B

与 Loss Attack、Neighbour Attack、Min-k%、LiRA-Base 和 LiRA-Candidate 比较。

DF-MIA 在全部九种模型与数据集组合中均取得最高 AUC，AUC 范围为 0.810–0.929。

此外，作者使用 DP-SGD 测试攻击鲁棒性，发现差分隐私可以降低攻击效果，但在不同隐私预算下，DF-MIA 仍然优于对应的 Primary Attack。