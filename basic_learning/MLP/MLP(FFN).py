import torch
from torch import nn

class Block(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features,out_features)

    def forward(self, x):
        z = self.linear(x)  # 第一步经过linear层
        h = torch.relu(z)  # 第二步进行relu 操作
        return h

class DeepNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # 
        self.block1 = Block(2,16)
        self.block2 = Block(16,16)
        
        self.output_layer = nn.Linear(16,1)
    
    def forward(self, x):
        h1 = self.block1(x)  # nn.Module 中使用__call__调用机制，直接调用对象block1/block2，会调用其forward() 方法
        h2 = self.block2(h1)
        prediction = self.output_layer(h2)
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
    
def evaluate(model: DeepNetwork,x:torch.Tensor,y:torch.Tensor,loss_fn:nn.Module):
    model.eval()
    with torch.no_grad():
        predictions = model(x)
        loss = loss_fn(predictions,y)
    return loss.item()

SEED = 42
BATCH_SIZE = 64       # 一次用多少个样本计算 loss 和梯度
NUM_STEPS = 800      # 一共更新多少次参数
LEARNING_RATE = 0.03  # 每次沿梯度反方向走多远

def train():
    # 固定随机种子，使相同环境下的初始化和采样结果便于复现。
    torch.manual_seed(SEED)
    train_x, train_y = make_data(512)
    # 验证数据不参与反向传播，用来检查对没训练过的输入能否预测。
    val_x, val_y = make_data(128)
    
    model = DeepNetwork()
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(),lr = LEARNING_RATE)
    
    # init loss eval
    init_loss = evaluate(model, val_x,val_y,loss_fn)
    print("init_loss:", init_loss) #type: ignore
    
    for step in range(1, NUM_STEPS+1):
        # 训练模式
        model.train()

        # 返回形状为(BATCH_SIZE,)的tensor，其中的数字是 rand(0,len(train_x))
        indices = torch.randint(0, len(train_x),(BATCH_SIZE,))
        # x, y是长度为 BATCH_SIZE的 tensor
        x,y = train_x[indices], train_y[indices]
        
        optimizer.zero_grad(set_to_none=True)  # 梯度归零
        
        predictions = model.forward(x)  # forward
        
        loss = loss_fn(predictions,y)  # 计算loss
        
        loss.backward()  # backward
        
        optimizer.step()  # 由 gradient 更新参数
        
        if step%200 == 0:
            train_loss = evaluate(model,train_x,train_y,loss_fn)
            val_loss = evaluate(model,val_x,val_y,loss_fn)
            print("step: ",step, "train_loss: ",train_loss,"val_loss: ",val_loss) #type:ignore
            
    # 推理
    new_x = torch.tensor([[1.0,0.0],[-1.5,1.0],[0.0,-1.0]])
    model.eval()
    with torch.no_grad():
        predictions = model(new_x)
        true_y = new_x[:,0:1].square()+0.5*new_x[:,1:2]-1
    print("inference:")
    for x,prediction,target in zip(new_x,predictions,true_y):
        print("x:",x,"y:",prediction,"target:",target)
        
if __name__ == "__main__":
    # 直接运行本文件时从这里开始；import 本文件时不会自动训练。
    train()
    
    
        
    
    

        
        
        
            
    