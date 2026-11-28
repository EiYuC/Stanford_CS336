from attention import CausalSelfAttention

import torch
from torch import nn


class FeedForward(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.linear1 = nn.Linear(d_model, 3*d_model)
        self.linear2 = nn.Linear(3*d_model, d_model)

    def forward(self,x):
        # linear->activation(激活)->linear
        hiddien = torch.relu(self.linear1(x))
        return self.linear2(hiddien)


class TransformerBlock(nn.Module):  # Attention + FFN
    def __init__(self, d_model):
        super().__init__()
        self.attn_norm = nn.LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model)
        
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model)
        
    def forward(self, x):
        # 残差连接，在计算完attention/ffn之后，要加上原来的x
        # (prenorm):每个子层（attn/ffn）进入前，都进行LayerNorm归一化
        x = x+self.attention(self.attn_norm(x))
        x = x+self.ffn(self.ffn_norm(x))
        return x
    
    
class TinyTransformer(nn.Module):
    def __init__(self,vocab_size,max_seq_len,d_model = 32,num_layers = 2):
        super().__init__()
        self.max_seq_len = max_seq_len
        
        self.token_embedding = nn.Embedding(vocab_size,d_model)
        self.position_embedding = nn.Embedding(max_seq_len,d_model)
        
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model) for _ in range (num_layers)
        ])
        
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model,vocab_size)
        
    def forward(self,token_ids:torch.Tensor):
        batch_size, seq_len = token_ids.shape  # [B,T]
        if seq_len>self.max_seq_len:
            raise ValueError("input seq too long")
        
        positions = torch.arange(seq_len, device=token_ids.device) # 获取[1,2,...,seq_len] 这样的列表
        token_vectors = self.token_embedding(token_ids)  # [B,T,D]
        position_vectors = self.position_embedding(positions) # [T,D]
        
        
        x = token_vectors+position_vectors # [B,T,D]，
                                           # 每个 position[T,D]都会加到 
                                           # token_vectors的每个[T, D]上（共B个）
                                           
        for block in self.blocks:
            x = block(x)
        
        x = self.final_norm(x)
        logits = self.lm_head(x) # 原始分数
        return logits

if __name__ == "__main__":
    torch.manual_seed(42)
    model = TinyTransformer(vocab_size=10,max_seq_len=8,d_model=16)
    token_ids = torch.randint(0,10,(2,4))
    with torch.no_grad():
        logits = model(token_ids)
    print(f"输入形状：{tuple(token_ids.shape)}；输出形状：{tuple(logits.shape)}")
    print(logits)
        
        