"""第 2 步：把 Attention、MLP、残差和归一化组合成 Transformer。

在仓库根目录运行：
    python basic_learning/Transformer/transformer.py

这一版使用单头注意力、可学习的位置 Embedding 和 pre-norm 结构。
没有使用 nn.Transformer 或 nn.MultiheadAttention，以便逐行理解。
"""

import torch
from torch import nn

# 运行本文件时，Python 会在同目录找到 attention.py。
from basic_learning.Transformer.example.attention import CausalSelfAttention


class FeedForward(nn.Module):
    """你已经写过的 MLP，现在作为 Transformer 的 FFN 子模块。"""

    def __init__(self, d_model):
        super().__init__()
        # 先把特征维度扩为 4 倍，再变回原来的维度。
        # 4 是本例选择的倍率，不是必须的；激活函数继续使用熟悉的 ReLU。
        self.linear1 = nn.Linear(d_model, 4 * d_model)
        self.linear2 = nn.Linear(4 * d_model, d_model)

    def forward(self, x):
        # FFN 对每个位置分别做相同的变换，不混合不同位置的信息。
        # 位置之间的信息交互由 Attention 完成。
        hidden = torch.relu(self.linear1(x))  # [B, T, D] → [B, T, 4D]
        return self.linear2(hidden)           # [B, T, 4D] → [B, T, D]


class TransformerBlock(nn.Module):
    """一个 Block = Attention 子层 + FFN 子层，各有归一化和残差。"""

    def __init__(self, d_model):
        super().__init__()
        # LayerNorm(D) 对每个位置的 D 个特征做归一化，稳定数值尺度。
        # 它还包含可训练的缩放和偏移参数，不会跨 batch 或序列位置归一化。
        self.attention_norm = nn.LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model)

    def forward(self, x):
        # 残差连接：保留原来的 x，再加上子层算出的更新量。
        # 这样除了经过子层的路径，还存在传递原始表示和梯度的直接路径。
        # 每个子层先归一化再计算，因此这种排列叫 pre-norm。
        # 子层输入输出都是 [B, T, D]，所以可以逐元素相加。
        x = x + self.attention(self.attention_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class TinyTransformer(nn.Module):
    """一个用于预测下一个字符的小型 decoder-only 语言模型。"""

    def __init__(self, vocab_size, max_seq_len, d_model=32, num_layers=2):
        super().__init__()
        self.max_seq_len = max_seq_len

        # token_ids 是整数编号，不能把编号大小当成字符之间的关系。
        # Embedding 相当于可训练的查找表：[词表大小, D]。
        # 每个编号取出一行向量；这张表也会通过反向传播更新。
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # Attention 本身没有内置位置顺序；这里加上可学习的位置表示，
        # 明确提供“第几个位置”的信息。它不是 CS336 中的 RoPE 实现。
        self.position_embedding = nn.Embedding(max_seq_len, d_model)

        # ModuleList 会注册里面的子模块，确保参数能被优化器找到。
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model) for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        # 每个位置都输出词表中各字符的分数，因此最后一维是 vocab_size。
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, token_ids):
        # token_ids: [B, T]，dtype=torch.long，每个数是一个字符的编号。
        batch_size, seq_len = token_ids.shape
        if seq_len > self.max_seq_len:
            raise ValueError("输入序列过长，超过了位置 Embedding 支持的长度。")

        positions = torch.arange(seq_len, device=token_ids.device)  # [T]
        token_vectors = self.token_embedding(token_ids)           # [B, T, D]
        position_vectors = self.position_embedding(positions)    # [T, D]
        # 广播：给 batch 中每条序列加上同一组位置向量。
        x = token_vectors + position_vectors                     # [B, T, D]

        for block in self.blocks:
            x = block(x)  # 每个 Block 都保持 [B, T, D]

        x = self.final_norm(x)
        logits = self.lm_head(x)  # [B, T, vocab_size]
        # logits 是原始分数，还不是概率；训练的交叉熵直接接收这些分数。
        return logits


if __name__ == "__main__":
    torch.manual_seed(42)
    model = TinyTransformer(vocab_size=10, max_seq_len=8, d_model=16)
    token_ids = torch.randint(0, 10, (2, 4))
    with torch.no_grad():
        logits = model(token_ids)
    print(f"输入形状：{tuple(token_ids.shape)}；输出形状：{tuple(logits.shape)}")
