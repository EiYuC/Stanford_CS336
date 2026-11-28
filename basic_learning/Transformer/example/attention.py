"""第 1 步：手写单头因果自注意力。

在仓库根目录运行：
    conda activate cs336-basic
    python basic_learning/Transformer/attention.py

先只理解输入如何变成输出，不需要数据集和训练循环。
"""

import math

import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    """让每个位置根据自己和前文的信息，更新自己的表示。"""

    def __init__(self, d_model):
        super().__init__()
        # d_model 是每个位置的向量长度，例如用 16 个数表示一个字符。
        # Q、K、V 是从同一份输入算出的三种表示，因此叫“自注意力”。
        # 可以先把 Q 理解成“我在找什么”，K 是“我有什么特征”，
        # V 是“如果关注我，可以取走什么信息”。这只是帮助理解的比喻。
        # 三个 Linear 有各自的权重；本例省略 bias，减少额外细节。
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        # x.shape = [B, T, D]：B 条序列，每条 T 个位置，每个位置 D 个数。
        # nn.Linear 只变换最后一个维度，对所有样本、位置使用同一组权重。
        batch_size, seq_len, d_model = x.shape
        q = self.query(x)  # [B, T, D]
        k = self.key(x)    # [B, T, D]
        v = self.value(x)  # [B, T, D]

        # 最后两维做矩阵乘法，每个 batch 的序列分别计算，不互相混合。
        # k.transpose(-2, -1)：[B, T, D] → [B, D, T]。
        # scores[b, i, j] 表示第 i 个位置对第 j 个位置的关注分数。
        # 除以 sqrt(D) 是为了控制分数的尺度，避免 softmax 过于尖锐。
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_model)  # [B, T, T]

        # 语言模型预测下一个字符时，当前位置只能看自己和前面的位置。
        # tril() 保留下三角，包括主对角线。例如 T=3 时，允许的位置为：
        # [[True,  False, False],
        #  [True,  True,  False],
        #  [True,  True,  True ]]
        # 每一行是“谁在看”，每一列是“被看的位置”。
        mask = torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device).tril()
        # ~mask 取反；把禁止关注的未来位置设为负无穷。
        # softmax 后这些位置的权重就是 0。mask 会自动作用到所有 batch。
        scores = scores.masked_fill(~mask, float("-inf"))

        # 对每一行的最后一维做 softmax，得到对各个位置的关注权重。
        # 每行权重之和为 1；softmax 本身没有可训练参数。
        weights = torch.softmax(scores, dim=-1)  # [B, T, T]

        # 用关注权重对各位置的 V 加权求和，而不是直接对原始 x 求和。
        # [B, T, T] @ [B, T, D] → [B, T, D]。
        context = weights @ v
        return self.output(context)  # [B, T, D]，输入输出形状相同


if __name__ == "__main__":
    torch.manual_seed(42)
    attention = CausalSelfAttention(d_model=16)
    x = torch.randn(2, 4, 16)

    # 这里不训练，只验证：未来的输入不能影响过去的输出。
    with torch.no_grad():
        y = attention(x)
        changed_x = x.clone()
        changed_x[:, -1, :] += 10  # 只修改每条序列的最后一个位置
        changed_y = attention(changed_x)

    # : -1 表示取最后一个位置之前的所有位置。
    # assert_close 在两个张量足够接近时通过，否则报错。
    torch.testing.assert_close(y[:, :-1, :], changed_y[:, :-1, :])
    print(f"输出形状：{tuple(y.shape)}；因果性检查通过。")
