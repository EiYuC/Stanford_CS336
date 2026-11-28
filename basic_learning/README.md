# 从一个小网络理解 CS336 Lecture 2

这个目录先补上讲义默认你已经理解的训练流程：**输入 → 前向计算 → loss → 反向传播 → 更新参数**。[MLP/deep_network.py](MLP/deep_network.py) 是带详细中文注释的参考答案，可以先运行一次，再按第 4 节分段手敲。

已经完成 MLP 后，接着学习 [Transformer 基础练习](Transformer/README.md)：从单头因果注意力开始，逐步组装 Transformer Block，最后训练一个小型字符语言模型。

## 运行

在仓库根目录 `/Users/cao/Stanford_CS336` 的终端运行：

```bash
conda activate cs336-basic
python basic_learning/MLP/deep_network.py
```

已经创建 Conda 环境 `cs336-basic`，安装 Python 3.12、PyTorch 2.11.0 和 NumPy。脚本本身只需要 PyTorch，在 CPU 上运行，不下载数据。NumPy 留作后续基础练习使用。

VS Code 中通过 `Python: Select Interpreter` 选择：

```text
/Users/cao/miniconda3/envs/cs336-basic/bin/python
```

也可以不激活环境，直接指定运行环境：

```bash
conda run -n cs336-basic python basic_learning/MLP/deep_network.py
```

以后换电脑时，可用 [environment.yml](environment.yml) 重建环境；当前电脑已经配置完成，不需要重复创建：

```bash
conda env create -f basic_learning/environment.yml
```

## 这属于什么学习？FFN 和 MoE 在哪里？

这几个术语描述的是不同方面：

| 方面 | 本例是什么 | 含义 |
| --- | --- | --- |
| 学习方式 | 监督学习 | 每个输入都有真实答案，用预测与答案的差异指导训练 |
| 任务类型 | 回归 | 预测连续数值，而不是类别 |
| 模型结构 | 多层感知机（MLP），属于前馈神经网络（FFN） | 输入经过 Linear 和激活函数逐层变成输出 |
| 参数优化 | 小批量 SGD | 根据一个 batch 的梯度更新参数 |

FFN 是 Feed-Forward Network，指前馈网络。本例的 `Linear → ReLU → Linear → ReLU → Linear` 就是一种 FFN。这里“前馈”描述网络中信息从输入到输出的连接结构；训练时仍然需要反向传播。

在 Transformer 语境里，FFN 通常特指每个 Transformer 层中的一个子模块：对每个 token 的表示分别做相同的非线性变换。常见的简单结构是 `Linear → 激活函数 → Linear`，先升维再降回原维度；也有带门控等变体。本例练习了其中的基本算子，还没有加入 token、Attention 和完整 Transformer。

MoE 是 Mixture of Experts（混合专家）。在常见的稀疏 MoE Transformer 中，它可以替换普通的稠密 FFN：有多个专家网络，路由器根据 token 的表示选择少数专家，计算后按权重组合结果。本例所有样本经过同一组层，没有专家选择，所以没有 MoE。FFN、MoE 都参与前向计算，并通过反向传播训练；它们不是每个网络都必须依次执行的训练阶段。

## 1. 训练到底在做什么？

你给模型一些练习题，每题包含输入 `x` 和答案 `y`。模型内部有一批可以调整的数字，叫**参数**。刚开始参数是随机的，预测通常不准；训练就是反复调整参数，让预测更接近答案。

先看脚本里的 `one_parameter_demo()`。它只有一个参数 `w`：

```text
输入 x = 2，真实答案 y = 4，初始参数 w = 1

前向：prediction = x * w = 2
误差：loss = (prediction - y)² = 4
反向：梯度 d loss / d w = 2 * (x*w - y) * x = -8
更新：w = w - 0.1 * 梯度 = 1.8

重新前向：prediction = 3.6，loss = 0.16
```

这就完成了一次训练步骤。`0.1` 是**学习率**，控制更新的步幅。

**梯度**描述：在当前参数附近，参数发生很小变化时，loss 会如何变化。这里梯度为负，说明稍微增大 `w` 会让 loss 下降；所以沿梯度的反方向更新。多层网络有很多参数，`loss.backward()` 会用链式法则自动计算每个参数的梯度。

## 2. Tensor、样本、batch 和 shape

**Tensor（张量）**是装数字的容器。可以先理解为：标量是一个数，向量是一排数，矩阵是一张表；PyTorch 也支持更多维度。

本例一个样本有两个输入特征。例如：

```python
x = torch.tensor([
    [1.0, 0.0],   # 第 1 个样本
    [-1.5, 1.0],  # 第 2 个样本
    [0.0, -1.0],  # 第 3 个样本
])
```

`x.shape` 是 `[3, 2]`：3 个样本，每个样本 2 个数。这一小组样本叫一个 **batch**。训练时我们每次随机挑 64 个样本，所以输入的形状是 `[64, 2]`。

数据生成规则是 `y = x1² + 0.5*x2 - 1`。模型拿到输入和对应的答案，通过调整参数去逼近这个规则；这叫**回归**，也就是预测连续数值。

`y` 和预测都保留为 `[64, 1]`。不要随意把 `y` 改成 `[64]`：PyTorch 的广播规则会让两个形状计算出一个 `[64, 64]` 的误差矩阵，偏离每题与自己答案比较的原意。

## 3. Linear 和 ReLU 是什么？

`nn.Linear(2, 16)` 把每个样本的 2 个输入，变成 16 个输出。每个输出都是输入的加权求和再加一个偏置：

```text
第 j 个输出 = x1 * W[j, 0] + x2 * W[j, 1] + b[j]
```

其中 `W` 是权重，`b` 是偏置，两者都是通过训练调整的参数。对整个 batch：

```text
z = x @ W.T + b

x:   [64, 2]
W:   [16, 2]     ← PyTorch Linear 的权重按 [输出维度, 输入维度] 存储
W.T: [2, 16]     ← .T 是矩阵转置
b:   [16]        ← 自动给 batch 中每个样本加上同一组偏置
z:   [64, 16]
```

`@` 表示矩阵乘法。带偏置时严格说这是仿射变换，PyTorch 把这个模块命名为 `Linear`。

**ReLU** 把每个负数变成 0，非负数保持原样。例如 `[-2, 0, 3] → [0, 0, 3]`。它提供非线性：如果只堆叠 Linear，无论堆多少层，整体仍可以合并为一个仿射变换，无法表达本例中平方这样的非线性关系。

网络是：

```text
输入             隐藏层 1           隐藏层 2         输出层
[B, 2] ──────→ [B, 16] ─────────→ [B, 16] ──────→ [B, 1]
        Linear + ReLU      Linear + ReLU       Linear
```

隐藏层的 16 个数字是模型算出的中间表示，也叫 **activation（激活值）**。最后一层没有 ReLU，因为真实答案可能为负数。

三层 Linear 一共包含 `(2×16+16) + (16×16+16) + (16×1+1) = 337` 个可训练参数。ReLU 没有参数。

## 4. 分段手敲的顺序

建议自己新建一个练习文件，例如 `basic_learning/my_deep_network.py`。参考文件保持可运行，每次只手敲一小段，再运行检查。注释可以用自己的话写，重点是能解释每一行代码。

1. **单参数训练**：先敲 imports 和 `one_parameter_demo()`，在文件末尾调用 `one_parameter_demo()`。运行后应得到 `w=1.80`、更新后的 `loss=0.16`。先用手算核对这两个数字。
2. **一层网络**：加入 `Block`，理解 `__init__()` 创建层、`forward()` 定义计算。可以在交互式 Python 中执行 `Block(2, 16)(torch.ones(4, 2)).shape`，结果应为 `[4, 16]`。
3. **完整网络**：加入 `DeepNetwork`。沿着注释核对 `[B, 2] → [B, 16] → [B, 16] → [B, 1]`，不要急着训练。
4. **数据和评估**：加入 `make_data()` 和 `evaluate()`。确认 `x` 是输入、`y` 是答案，以及评估时为什么不更新参数。
5. **训练循环**：加入文件开头的四个常量，再敲 `train()`，重点理解 ①～⑥。这里的循环才让前面创建的网络真正开始学习。
6. **完整运行**：把文件末尾改成参考文件中的 `if __name__ == "__main__":` 及两个函数调用，运行自己的练习文件，比较 loss 是否整体下降。

脚本的注释直接标出了数据形状和单参数梯度，因此没有在 `forward()` 中加入打印、开关或用于诊断的额外逻辑。

`nn.Module` 是 PyTorch 模型的基类。把 Linear 等模块放在它的属性中，PyTorch 就能收集内部参数，供 `model.parameters()` 使用。`super().__init__()` 负责初始化这些模块管理功能。

`model(x)` 会通过 PyTorch 的调用机制运行 `forward(x)`。前向计算时，PyTorch 自动记录与可训练参数有关的运算，形成**计算图**；反向传播沿这张图计算梯度。输入数据本身通常不需要 `requires_grad=True`，参数需要。

## 5. 训练循环最重要的六行

```python
x, y = ...                         # 取一个 batch
optimizer.zero_grad(set_to_none=True)  # 清除旧梯度
predictions = model(x)             # 前向：生成预测
loss = loss_fn(predictions, y)     # 比较预测与答案
loss.backward()                   # 反向：计算梯度，写入参数的 .grad
optimizer.step()                  # 更新：读取梯度并修改参数
```

本例使用 `MSELoss`，也就是**均方误差**：把每题的预测与答案相减、平方，再取平均。例如预测 `[2, 4]`，答案 `[1, 6]`，MSE 为 `(1² + (-2)²) / 2 = 2.5`。loss 最终是一个标量，用它衡量这一批题的整体误差。

把下面几个动作分清楚：

| 动作 | 会发生什么？ |
| --- | --- |
| `model(x)` | 用当前参数计算预测；不更新参数 |
| `loss.backward()` | 计算梯度并累加到 `.grad`；不更新参数 |
| `optimizer.step()` | 根据梯度更新参数 |
| `optimizer.zero_grad(set_to_none=True)` | 把旧梯度清为 `None`，不重置参数 |
| `model.train()` / `model.eval()` | 改变 Dropout、BatchNorm 等模块的行为；本例没有这些模块 |
| `torch.no_grad()` | 关闭区域内的梯度记录，适合评估和推理 |

`model.eval()` 本身不会关闭梯度，所以评估时通常与 `torch.no_grad()` 一起使用。`model.train()` 本身也不会开始训练。

单参数示例已在注释中写出：反向前 `.grad=None`，反向后梯度为 `-8` 但 `w` 仍是 `1`，执行 `step()` 后 `w` 才变成 `1.8`。需要观察中间值时，可以在编辑器中设置断点，查看变量。

## 6. 怎么判断有没有学到？

脚本每 200 步输出一次训练 MSE 和验证 MSE。训练集提供调整参数的练习题；验证集提供未用于更新参数的检查题。希望两者整体都下降，验证误差越小，说明在这批新数据上预测越接近答案。每步 batch 不同，loss 不必每次都下降。

当前环境使用默认设置实际运行的一部分输出如下，其他版本的数值可能略有差异：

```text
训练前的验证 MSE：2.174274
step 200 | 训练 MSE=0.034231 | 验证 MSE=0.037715
step 800 | 训练 MSE=0.009090 | 验证 MSE=0.014722
```

**step** 是处理一个 batch 并更新一次参数。**epoch** 是完整遍历一遍训练数据。本例按 step 随机抽样，没有按 epoch 遍历。

最后会对三个新输入打印预测值与真实值。训练目标是逼近规则，预测不一定完全等于答案。

跑通后可以一次只做一个实验：

1. 把 `NUM_STEPS` 从 800 改成 10，观察训练不足时的误差。
2. 把 `LEARNING_RATE` 从 0.03 改成 0.001，观察相同步数下学习进度。
3. 把 `Block.forward()` 中的 `torch.relu(z)` 改成 `z`，观察去掉非线性后能否学好平方规则。

## 7. 与讲义和后续 LLM 训练的对应

参考 [CS336 Lecture 2](https://cs336.stanford.edu/lectures/?trace=lecture_02) 和本地 [lecture_02.py](../lectures-main/lecture_02.py) 的 `deep_network()`、`gradients_basics()`、`optimizer()`、`train_loop()`。

| 讲义里的内容 | 本例如何帮助理解 |
| --- | --- |
| `Block` 中的矩阵乘法和 ReLU | 使用 `nn.Linear + ReLU`，包含权重和偏置 |
| `nn.Parameter` | 单参数示例显式创建；`nn.Linear` 内部也用它保存参数 |
| 多层 `DeepNetwork` | 两个隐藏层加一个输出层，注释中逐层标明形状 |
| `loss.backward()` | 用单参数的手算例子区分梯度计算和参数更新 |
| 自定义 AdaGrad | 先用公式简单的 SGD，理解梯度与更新的关系后再学 AdaGrad/AdamW |
| `train_loop()` | 每个样本一个预测值，与自己的答案逐一比较 |

讲义 `Block` 直接把权重存成 `[输入维度, 输出维度]`，用 `x @ weight`；本例的 `nn.Linear` 存成 `[输出维度, 输入维度]`，所以对应 `x @ weight.T + bias`。两种写法的存储约定不同，计算思路相同。

LLM 训练也沿用这个循环，只是输入换成 token，模型换成 Transformer，输出变成对下一个 token 的打分，loss 通常换成交叉熵。掌握这个例子后，再依次学习 Embedding、交叉熵、Attention 和语言模型训练，会更容易理解讲义里的计算量和内存分析。
