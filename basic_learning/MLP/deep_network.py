"""CS336 Lecture 2 入门：适合跟着手敲的有监督回归练习。

在仓库根目录运行：
    conda activate cs336-basic
    python basic_learning/deep_network.py

先手敲 one_parameter_demo，再手敲网络、数据和训练循环。
讲解放在注释中；终端只保留少量训练结果。全部在 CPU 上运行。
"""

# torch 提供张量运算和自动求导；nn 提供搭建神经网络的常用模块。
import torch
from torch import nn


# 先用默认值跑通，再一次只改一个值，观察训练结果。
SEED = 42
BATCH_SIZE = 64       # 一次用多少个样本计算 loss 和梯度
NUM_STEPS = 800      # 一共更新多少次参数
LEARNING_RATE = 0.03  # 每次沿梯度反方向走多远


def one_parameter_demo():
    """先只学一个参数 w：输入 x=2，希望模型预测出 y=4。"""
    # tensor 是装数字的容器。这里的 x、y、w 都是标量，即只有一个数。
    # x 是已知输入，y 是真实答案，只有 w 是我们希望通过训练调整的数。
    x = torch.tensor(2.0)
    y = torch.tensor(4.0)
    # Parameter 是可训练的张量，默认 requires_grad=True。
    # requires_grad=True 告诉 PyTorch：需要追踪相关运算，以便计算梯度。
    w = nn.Parameter(torch.tensor(1.0))
    # [w] 是交给优化器的参数列表；优化器只负责更新列表里的参数。
    optimizer = torch.optim.SGD([w], lr=0.1)

    # 训练顺序：清梯度 → 前向 → 算 loss → 反向 → 更新。
    # 这里是第一次计算，还没有旧梯度；保留这一行是为了熟悉标准流程。
    optimizer.zero_grad(set_to_none=True)
    prediction = x * w                   # 前向：目前预测 2，而答案是 4
    loss = (prediction - y).square()     # loss = (2 - 4)^2 = 4

    loss.backward()                     # 只算梯度，还没有修改 w
    # d loss / d w = 2 * (x*w - y) * x = 2 * (2-4) * 2 = -8
    # 此时 w.grad = -8，w 本身仍然为 1。
    # 梯度为负，表示在当前位置稍微增大 w，会让 loss 下降。

    optimizer.step()                    # SGD：w = w - 学习率 * w.grad
    # 更新后 w = 1 - 0.1 * (-8) = 1.8。
    # 上面的 prediction 和 loss 不会自动重算，必须重新做一次前向。
    with torch.no_grad():               # 仅观察结果，不需要构建计算图
        new_prediction = x * w
        new_loss = (new_prediction - y).square()
    # .item() 把只有一个元素的张量转成普通 Python 数字，方便显示。
    # 应得到 w=1.8，预测=3.6，新的 loss=0.16。
    print(f"单参数练习：w={w.item():.2f}，更新后的 loss={new_loss.item():.2f}")


class Block(nn.Module):
    """一层 Linear 加一次 ReLU，对应讲义里的 Block。"""

    def __init__(self, in_features, out_features):
        # 初始化 nn.Module，让 PyTorch 能管理子模块及其参数。
        super().__init__()
        # Linear 包含可训练的 weight 和 bias；ReLU 没有可训练参数。
        # in_features / out_features 是每个样本的输入 / 输出特征数，
        # 与一次放入多少样本（batch size）无关。
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        # 若 x 为 [B, 2]，Linear(2, 16) 的输出就是 [B, 16]。
        # weight 形状为 [16, 2]，转置后才能与 x 做矩阵乘法。
        z = self.linear(x)  # 等价于 x @ self.linear.weight.T + self.linear.bias
        # 激活函数让网络能表示非线性关系，例如后面数据里的平方项。
        h = torch.relu(z)  # 对每个数字取 max(0, z)，加入非线性
        return h


class DeepNetwork(nn.Module):
    """2 个输入特征 → 16 → 16 → 1 个预测值；共三层 Linear。"""

    def __init__(self):
        super().__init__()
        # 先创建层：此时只初始化参数，还没有输入数据，也没有开始训练。
        # 这是一个前馈网络（FFN），也叫多层感知机（MLP）。
        self.block1 = Block(2, 16)
        self.block2 = Block(16, 16)
        # 最后一层直接输出数字，允许预测负数，所以这里不接 ReLU。
        self.output_layer = nn.Linear(16, 1)

    def forward(self, x):
        # 定义数据如何经过各层。B 表示 batch 中的样本数。
        # h1、h2 是中间结果（激活值），不是需要直接训练的参数。
        h1 = self.block1(x)                 # [B, 2]  → [B, 16]
        h2 = self.block2(h1)                # [B, 16] → [B, 16]
        prediction = self.output_layer(h2)  # [B, 16] → [B, 1]
        return prediction


def make_data(num_samples):
    """造一些有答案的练习题，不下载数据集。"""
    # rand 先生成 [0, 1) 的随机数，再缩放到 [-2, 2)。
    x = torch.rand(num_samples, 2) * 4 - 2  # 每行两个数，范围 [-2, 2)
    # 真正的规则：y = x1^2 + 0.5*x2 - 1。
    # 模型只会拿到 (x, y)，不知道这条公式，要通过训练逼近它。
    # 用 0:1 而不是 0，保留列维度，让 y 和预测值都为 [样本数, 1]。
    # x[:, 0:1] 表示取所有行的第一列；.square() 表示逐元素平方。
    y = x[:, 0:1].square() + 0.5 * x[:, 1:2] - 1
    return x, y


def evaluate(model, x, y, loss_fn):
    # 验证只检查当前参数的效果，不调用 backward 或 optimizer.step。
    # eval() 不会关闭自动求导，所以还要使用下面的 no_grad()。
    model.eval()  # 切换到评估模式；对本例的 Linear/ReLU 没有数值影响
    with torch.no_grad():  # 评估不需要梯度，节省计算图的开销
        predictions = model(x)
        loss = loss_fn(predictions, y)
    return loss.item()


def train():
    # 固定随机种子，使相同环境下的初始化和采样结果便于复现。
    torch.manual_seed(SEED)
    train_x, train_y = make_data(512)
    # 验证数据不参与反向传播，用来检查对没训练过的输入能否预测。
    val_x, val_y = make_data(128)

    model = DeepNetwork()  # 默认参数和数据都在 CPU，使用 float32
    # model.parameters() 收集所有层的 weight 和 bias，共 337 个数字。
    # y 是数据提供的答案；prediction 是模型根据当前参数算出的结果。
    loss_fn = nn.MSELoss()  # mean((prediction - y)^2)，得到一个标量
    # SGD 不带动量：参数 = 参数 - 学习率 * 梯度，方便理解每一步。
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)

    initial_loss = evaluate(model, val_x, val_y, loss_fn)
    print(f"训练前的验证 MSE：{initial_loss:.6f}")

    for step in range(1, NUM_STEPS + 1):
        model.train()  # 切换到训练模式，这个调用本身不会更新参数

        # ① 取一个 batch：随机挑 BATCH_SIZE 个训练样本（允许重复）。
        # indices 为 [64]，取出的 x 为 [64, 2]，y 为 [64, 1]。
        indices = torch.randint(0, len(train_x), (BATCH_SIZE,))
        x, y = train_x[indices], train_y[indices]

        # ② 清除上一步的梯度，否则 backward() 会把新梯度累加上去。
        optimizer.zero_grad(set_to_none=True)

        # ③ 前向：model(x) 会调用 forward()，从输入算到预测。
        # PyTorch 会记录与参数有关的计算，组成之后反向传播需要的计算图。
        predictions = model(x)

        # ④ 算 loss：比较预测和真实答案。二者形状必须一致。
        # 先逐个样本求平方误差，再对整个 batch 取平均，得到一个标量。
        loss = loss_fn(predictions, y)

        # ⑤ 反向：沿计算图用链式法则求 loss 对所有可训练参数的梯度。
        # 结果保存在每个参数的 .grad 中；这一行不会修改参数的数值。
        loss.backward()

        # ⑥ 更新：optimizer 读取各参数的 .grad，修改参数的数值。
        # 对本例的 SGD，每个参数都执行：参数 = 参数 - 学习率 * 梯度。
        # 下一轮前向会使用这些新参数。
        optimizer.step()

        # 只保留少量训练进度输出；记录的是更新后在完整数据集上的 MSE。
        if step % 200 == 0:
            train_loss = evaluate(model, train_x, train_y, loss_fn)
            val_loss = evaluate(model, val_x, val_y, loss_fn)
            print(f"step {step:3d} | 训练 MSE={train_loss:.6f} | 验证 MSE={val_loss:.6f}")

    # 推理：训练结束后，使用学到的参数预测新的输入，不再更新参数。
    new_x = torch.tensor([[1.0, 0.0], [-1.5, 1.0], [0.0, -1.0]])
    model.eval()
    with torch.no_grad():
        predictions = model(new_x)
        true_y = new_x[:, 0:1].square() + 0.5 * new_x[:, 1:2] - 1
    for x, prediction, target in zip(new_x, predictions, true_y):
        print(f"输入={x.tolist()} | 预测={prediction.item(): .3f} | 真实值={target.item(): .3f}")


if __name__ == "__main__":
    # 直接运行本文件时从这里开始；import 本文件时不会自动训练。
    one_parameter_demo()
    train()
