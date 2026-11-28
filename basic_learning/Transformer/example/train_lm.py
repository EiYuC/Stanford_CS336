"""第 3 步：用熟悉的训练循环，训练一个字符级 Transformer 语言模型。

在仓库根目录运行：
    conda activate cs336-basic
    python basic_learning/Transformer/train_lm.py

仅依赖 PyTorch，在 CPU 上运行，不下载模型或数据。
"""

import torch
from torch import nn

from basic_learning.Transformer.example.transformer import TinyTransformer


SEED = 42
BATCH_SIZE = 16
SEQ_LEN = 24          # 每个训练样本包含 24 个字符，最大上下文长度也是 24
D_MODEL = 32          # 用 32 个数字表示每个位置
NUM_LAYERS = 2        # 堆叠两个 Transformer Block
NUM_STEPS = 300
LEARNING_RATE = 0.003

# 很小的教学语料，故意重复，便于快速观察 loss 下降。
# 模型学会复述这些句子，并不能证明它学会了通用英语或有良好的泛化能力。
TEXT = (
    "hello pytorch.\n"
    "hello transformer.\n"
    "i like learning.\n"
    "i like writing code.\n"
    "we learn attention.\n"
    "we train a tiny model.\n"
) * 30


def get_batch(data):
    """从一长串字符编号中，随机截取多个长度为 SEQ_LEN 的片段。"""
    # y 比 x 向右移动一个位置：每个输入位置的答案是“下一个字符”。
    # 例如原文是 hello：x 对应 hell，y 对应 ello。
    # 第一个位置预测 e，第二个预测 l，以此类推。
    # randint 的上界不包含在结果里，保证 y 的末尾不会超出 data。
    starts = torch.randint(0, len(data) - SEQ_LEN, (BATCH_SIZE,))
    x = torch.stack([data[start:start + SEQ_LEN] for start in starts])
    y = torch.stack([data[start + 1:start + SEQ_LEN + 1] for start in starts])
    return x, y  # 都是 [B, T]，dtype=torch.long


def generate(model, prompt, char_to_id, id_to_char, num_new_chars=80):
    """每次预测并采样一个新字符，再把它接到输入后面，继续预测。"""
    token_ids = torch.tensor([[char_to_id[char] for char in prompt]], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        for _ in range(num_new_chars):
            # 序列越来越长时，只保留最近的上下文供这次前向使用。
            context = token_ids[:, -model.max_seq_len:]
            logits = model(context)  # [1, 当前上下文长度, vocab_size]

            # 最后一个位置的输出用于预测紧接着整个上下文的下一个字符。
            next_logits = logits[:, -1, :]              # [1, vocab_size]
            probabilities = torch.softmax(next_logits, dim=-1) 
            # multinomial 根据概率抽取一个字符编号，而不是始终取最大值。
            next_id = torch.multinomial(probabilities, num_samples=1)  # [1, 1]
            token_ids = torch.cat([token_ids, next_id], dim=1)

    return "".join(id_to_char[index] for index in token_ids[0].tolist())


def train():
    torch.manual_seed(SEED)

    # 本例直接把每个不同字符当作一个 token，不需要先实现 BPE 分词器。
    # sorted(set(TEXT)) 去重并排序，建立固定的字符词表。
    chars = sorted(set(TEXT))
    char_to_id = {char: index for index, char in enumerate(chars)}
    id_to_char = {index: char for index, char in enumerate(chars)}
    vocab_size = len(chars)
    data = torch.tensor([char_to_id[char] for char in TEXT], dtype=torch.long)

    model = TinyTransformer(vocab_size, SEQ_LEN, D_MODEL, NUM_LAYERS)
    # MLP 回归用 MSE；这里从词表中选正确字符，是分类任务，改用交叉熵。
    loss_fn = nn.CrossEntropyLoss()
    # AdamW 也读取 .grad 更新参数，但会自适应调整各参数的更新步幅，
    # 并使用权重衰减。此处先使用内置实现，训练循环的顺序与 SGD 相同。
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    for step in range(1, NUM_STEPS + 1):
        model.train()
        x, y = get_batch(data)
        optimizer.zero_grad(set_to_none=True)

        logits = model(x)  # 前向：[B, T] → [B, T, vocab_size]

        # 每个位置都预测下一个字符，因此一次有 B*T 个分类问题。
        # reshape 把 batch 和序列维度合并；不会打乱位置与答案的对应。
        # 分数：[B, T, V] → [B*T, V]；答案：[B, T] → [B*T]。
        # y 中保存正确字符的整数编号，不是 one-hot 向量。
        # 不要先对 logits 做 softmax；CrossEntropyLoss 内部会处理。
        loss = loss_fn(logits.reshape(-1, vocab_size), y.reshape(-1))

        # 虽然一次把所有位置的答案交给 loss，因果遮罩确保每个位置
        # 生成预测时只能看自己和前文，不能偷看后面输入的字符。
        loss.backward()   # 反向：计算 Attention、FFN、Embedding 等参数的梯度
        optimizer.step()  # 更新：下一轮前向将使用更新后的参数

        # 仅记录少量进度；这里是本次 batch 在参数更新前的训练 loss。
        if step == 1 or step % 100 == 0:
            print(f"step {step:3d} | 训练 loss={loss.item():.4f}")

    print("\n生成示例：\n" + generate(model, "hello ", char_to_id, id_to_char))


if __name__ == "__main__":
    train()
