import math

import torch
from torch import nn

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.query = nn.Linear(d_model,d_model,bias=False)
        self.key = nn.Linear(d_model,d_model,bias=False)
        self.value = nn.Linear(d_model,d_model,bias=False)
        self.output = nn.Linear(d_model,d_model,bias=False)
        
    def forward(self,x:torch.Tensor):
        batch_size, seq_len, d_model = x.shape
        Q = self.query(x)# [B, T, D]
        K:torch.Tensor = self.key(x)# [B, T, D]
        V = self.value(x)# [B, T, D]
        
        # QK matmul
        # [B, T, T]
        scores:torch.Tensor = (Q@K.transpose(1,2)/math.sqrt(d_model))
        
        # causal attention
        mask = torch.ones(seq_len,seq_len,dtype=torch.bool,device = x.device).tril()
        scores = scores.masked_fill(~mask,float("-inf"))
        
        # softmax to get weight
        # 对每一行的最后一维做 softmax，得到对各个位置的关注权重。
        weights = torch.softmax(scores,dim=-1)
        
        # [B, T, T] @ [B, T, D] → [B, T, D]。
        context = weights@V
        return self.output(context)  # output层 主要是给 multi-head用，此处冗余