from transformer import TinyTransformer

import torch 
from torch import nn

SEED = 42
BATCH_SIZE = 16
SEQ_LEN = 24          # 每个训练样本包含 24 个字符，最大上下文长度也是 24
D_MODEL = 32          # 用 32 个数字表示每个位置
NUM_LAYERS = 2        # 堆叠两个 Transformer Block
NUM_STEPS = 300
LEARNING_RATE = 0.003

# dataset
TEXT = (
    "hello pytorch.\n"
    "hello transformer.\n"
    "i like learning.\n"
    "i like writing code.\n"
    "we learn attention.\n"
    "we train a tiny model.\n"
) * 30

def get_batch(data):
    starts=torch.randint(0,len(data)-SEQ_LEN,(BATCH_SIZE,)) # [B]

    # 希望用x预测y，
    # y 比 x 领先1位
    # x[1]预测y[2], 
    # x[1]+x[2] 预测 y[2]
    x=torch.stack([data[start:start+SEQ_LEN] for start in starts])
    y=torch.stack([data[start+1:start+SEQ_LEN+1] for start in starts])
    return x,y # [B,T] 
    
# 推理
def generate(model:TinyTransformer,prompt,char_to_id,id_to_char,num_new_chars=80):
    # embedding the prompt
    token_ids = torch.tensor([[char_to_id[char] for char in prompt]], dtype=torch.long)  # [1,len(prompt)]
    model.eval()
    with torch.no_grad():
        for _ in range(num_new_chars):
            # 取token_id的每个batch，每个batch从末尾
            # 从每一行末尾取最多 max_seq_len 个 token。如果当前长度不足，就取整行
            context = token_ids[:,-model.max_seq_len:] # [:,-3:] 第一维全选，第二维选倒数3个数
            logits = model(context) # [B=1, T=当前context长度, D=vocab_size]
            
            next_logits = logits[:,-1,:] # 消去第二维，只选择第二维的最后一个，
                                         # [B=1, D=vocab_size]
            probabilities = torch.softmax(next_logits,dim=-1) # 对最后一维(D)做softmax
            
            next_id = torch.multinomial(probabilities,num_samples=1) # [1,1]，第二维从vocab中按概率选出了预测的下一个token
            token_ids=torch.cat([token_ids,next_id],dim=1) # 拼接生成的token到当前token_id的最后
            
            print("from ","".join(id_to_char[i] for i in context[0].tolist()),", we get ",id_to_char[token_ids[0,-1].item()])
    return "".join(id_to_char[id] for id in token_ids[0].tolist())
            
        

def train():
    torch.manual_seed(SEED)
    
    chars = sorted(set(TEXT))
    
    vocab_size = len(chars)
    
    char_to_id = {char:index for index, char in enumerate(chars)}
    id_to_char = {index:char for index,char in enumerate(chars)}
    data = torch.tensor([char_to_id[c] for c in TEXT],dtype=torch.long)
    
    model = TinyTransformer(vocab_size,SEQ_LEN,D_MODEL,NUM_LAYERS)
    
    loss_fn = nn.CrossEntropyLoss()
    
    optimizer = torch.optim.AdamW(model.parameters(),lr=LEARNING_RATE)
    
    for step in range(1,NUM_STEPS+1):
        model.train()
        
        x,y=get_batch(data)
        
        optimizer.zero_grad(set_to_none=True)
        
        # 写模型时定义 forward()，用模型时写 model(x)
        # prediction = model.forward(x)
        logits:torch.Tensor = model(x)
        
        loss = loss_fn(logits.reshape(-1,vocab_size),y.reshape(-1))
        
        loss.backward()  # 由loss计算梯度
        optimizer.step()  # 由梯度更新参数
        
        if step == 1 or step %100==0:
            print("step:", step," loss:",loss.item())
            
    print("\n生成示例：\n" + generate(model, "hello ", char_to_id, id_to_char))
    
if __name__=="__main__": 
    # 如果这个 Python 文件是被直接运行的，就调用 train() 函数；如果它是被其他文件导入的，就跳过这次调用。
    train()
            
    

        
        
        
        

        
        
    
    
    