# 从 MLP 到一个小型 Transformer

这份练习沿用你已经学会的训练循环，逐步把模型换成 Transformer。每个文件都有中文注释和形状说明，建议依次手敲，理解一个文件后再进入下一个。

本例是**使用单头因果注意力的 decoder-only 字符语言模型**：根据前文预测下一个字符。训练答案从原文右移一位得到，这叫自监督学习，不需要人为逐条标注答案。

## 运行与手敲顺序

在仓库根目录运行，使用已有 Conda 环境，不需要安装新依赖：

```fish
conda activate cs336-basic
python basic_learning/Transformer/attention.py
python basic_learning/Transformer/transformer.py
python basic_learning/Transformer/train_lm.py
```

1. 先手敲 [attention.py](attention.py)。它只需要随机输入，完成“Q/K/V → 分数 → 遮罩 → 权重 → 加权求和”。运行后输出 `(2, 4, 16)`，并通过因果性检查。
2. 再手敲 [transformer.py](transformer.py)。按 `FeedForward → TransformerBlock → TinyTransformer` 的顺序，逐步加入 MLP、LayerNorm、残差和 Embedding。运行后，输入形状为 `(2, 4)`，输出为 `(2, 4, 10)`。
3. 最后手敲 [train_lm.py](train_lm.py)。先看 `get_batch()` 理解输入和答案如何对应，再看 `train()`，最后看 `generate()`。

手敲时可以新建一个自己的练习目录，保留上述三个文件名和同目录关系；这样文件之间的 `from attention import ...` 和 `from transformer import ...` 可以直接使用。运行文件时，Python 会把该文件所在目录加入模块搜索路径。上面的命令采用直接运行文件的方式。

训练脚本使用 CPU、小模型和内置短文本，只打印第 1、100、200、300 步的 loss，以及一段生成文本。不要在 `forward()` 中添加大量打印；形状已经写在对应代码旁边。

在当前 `cs336-basic` 环境中，默认设置的实际输出为：

```text
step   1 | 训练 loss=3.1927
step 100 | 训练 loss=0.5425
step 200 | 训练 loss=0.1452
step 300 | 训练 loss=0.1479
```

每步使用不同的随机片段，因此 loss 不必逐步下降；不同运行环境中的具体数值也可能略有差异。

## 先认识这三个维度

| 符号 | 含义 | 训练脚本的值 |
| --- | --- | --- |
| B | batch size，一次处理多少条序列 | 16 |
| T | sequence length，每条序列多少个位置 | 24 |
| D | d_model，每个位置用多少个数表示 | 32 |
| V | vocab size，字符词表大小 | 由内置文本计算 |

MLP 中的输入通常是 `[B, D]`；这里多了一个序列维度，变成 `[B, T, D]`。`nn.Linear` 仍然只变换最后一维，不会因为输入多了一维，就自动让不同位置交换信息。

## 整个模型在做什么？

```text
字符编号 [B, T]
    ↓ 字符 Embedding + 位置 Embedding
向量表示 [B, T, D]
    ↓ Transformer Block × 2
    │  x = x + Attention(LayerNorm(x))
    │  x = x + FFN(LayerNorm(x))
    ↓ 最后的 LayerNorm
    ↓ Linear(D, V)
各位置对下一个字符的打分 [B, T, V]
```

- **Embedding**：用编号查出可训练向量，不是把编号当作连续数值做回归。
- **位置 Embedding**：提供位置编号的信息。本例使用可学习的位置表，暂时不实现 RoPE。
- **Attention**：每个位置按关注权重，从允许访问的其他位置取出信息。
- **FFN**：你已经写过的 MLP；分别变换每个位置的特征。
- **残差**：`x + 子层输出`，保留直接传递原始表示和梯度的路径。
- **LayerNorm**：对每个位置内部的 D 个特征归一化；自身也有可训练的缩放和偏移。
- **输出层**：把每个位置的 D 维表示变成词表里 V 个字符的分数。

这是一个教学用的简化结构：使用单头注意力、ReLU、可学习的位置 Embedding 和 pre-norm。没有加入多头拆分、Dropout、KV cache、MoE 或现代 LLM 的其他变体。先把基础结构跑通，再逐个扩展。

## 注意力最重要的几行

```python
q, k, v = self.query(x), self.key(x), self.value(x)
scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_model)
scores = scores.masked_fill(~mask, float("-inf"))
weights = torch.softmax(scores, dim=-1)
context = weights @ v
```

`scores` 和 `weights` 都是 `[B, T, T]`。行 i 表示正在更新哪个位置，列 j 表示它在看哪个位置。Softmax 沿最后一维计算，所以一行的关注权重之和为 1。

未来位置的分数被设为负无穷，Softmax 后权重为 0。主对角线允许访问：第 i 个位置看过输入字符 i 后，负责预测字符 i+1。因此，“能看到自己”并不等于“能看到答案”。

`attention.py` 的检查会改变输入序列的最后一个位置，并确认前面位置的输出没有变化。这验证的是因果约束，而不只是张量形状是否正确。

## 为什么所有位置可以同时训练？

假设一段原文是 `hello`，训练对可以写成：

```text
输入 x：h e l l
答案 y：e l l o
```

四个位置同时计算预测和 loss，但它们能访问的输入不同：

| 负责预测的位置 | 能看到的输入 | 正确答案 |
| --- | --- | --- |
| 0 | h | e |
| 1 | h e | l |
| 2 | h e l | l |
| 3 | h e l l | o |

因果遮罩保证第 0 个位置无法访问输入里的 `e`。LayerNorm 和 FFN 都只处理各位置自己的特征，因此也不会从其他位置绕过遮罩泄漏答案。

训练时可以把所有位置并行计算；生成时，未知的下一个字符需要先生成出来，才能继续作为后面的输入。

## 交叉熵与 MLP 回归的区别

MLP 例子预测一个连续数值，使用 MSE。现在每个位置都在词表里选一个正确字符，所以使用交叉熵。

`logits[b, t, :]` 是 V 个候选字符的原始分数；`y[b, t]` 是正确字符的编号。交叉熵会根据这些分数计算正确字符的负对数概率，然后对各位置取平均。正确字符的概率越高，对应的 loss 越小。

```python
loss = loss_fn(logits.reshape(-1, vocab_size), y.reshape(-1))
```

`reshape` 把 `[B, T, V]` 变成 `[B*T, V]`，把答案变成 `[B*T]`，相当于一次计算 B*T 道分类题。这里不要提前对 logits 做 Softmax；`CrossEntropyLoss` 内部已经处理。

Attention 中的 Softmax 用来计算“关注哪些位置”，生成时的 Softmax 用来计算“下一个字符的概率”，它们作用的维度和用途不同。

## 和你之前的 MLP 相同的部分

```python
optimizer.zero_grad(set_to_none=True)
logits = model(x)
loss = loss_fn(logits.reshape(-1, vocab_size), y.reshape(-1))
loss.backward()
optimizer.step()
```

训练循环没有改变，只是数据形状、模型和 loss 改了。`backward()` 会自动求出 Embedding、Q/K/V、FFN、LayerNorm 和输出层等参数的梯度。无需为 Attention 另外写一套优化流程。

本例将优化器换成内置 AdamW，以便小语言模型更容易训练。它同样读取 `.grad` 更新参数，算法细节可以之后单独学习。

## 跑通以后观察什么？

先看训练 loss 是否整体下降，再看生成文本是否开始复现训练中的短语。当前语料很小而且重复，没有独立的验证集；输出流畅或训练 loss 降低，都不足以证明模型能泛化到新文本。这份练习只用于理解结构和训练闭环。

每次只改一个地方：

1. 将 `NUM_STEPS` 改成 10，对比训练不足时的输出。
2. 将 `NUM_LAYERS` 改成 1，确认即使只有一个 Block 也能完成训练。
3. 理解因果检查后，在自己的副本里移除遮罩，观察检查为什么失败；这样训练会泄漏未来输入，不能作为正确的语言模型训练。

下一步再扩展多头注意力：把 Q/K/V 的 D 维分成 H 个头，每头维度为 D/H，各自计算注意力后拼接。本例先把单头的计算、位置关系和梯度流程弄清楚。
