# 基础知识

## MLP 输出层：从手写求和式到矩阵反向传播

> 约定：只考虑一个样本，输入和输出都写成**列向量**，下标从 0 开始。损失使用**平方和**，不取平均，也不乘 $1/2$。

### 1. 前向传播：一行权重算一个输出

设第 $L-1$ 层有 $n^{(L-1)}$ 个神经元，第 $L$ 层是输出层，有 $n^{(L)}$ 个神经元。

- $a_k^{(L-1)}$：上一层第 $k$ 个神经元的输出，也是本层的第 $k$ 个输入。
- $w_{jk}^{(L)}$：从输入 $k$ 到输出 $j$ 的权重，位于权重矩阵的**第 $j$ 行、第 $k$ 列**。
- $z_j^{(L)}$：加权求和再加偏置的结果；$a_j^{(L)}$：经过激活函数 $\sigma$ 后的预测值。
- $y_j$：第 $j$ 个输出对应的真实值。

对第 $j$ 个输出，手写的**前向传播（forward propagation）**公式是：

$$
z_j^{(L)}
=
\sum_{k=0}^{n^{(L-1)}-1} w_{jk}^{(L)}a_k^{(L-1)}+b_j^{(L)},
\qquad
a_j^{(L)}=\sigma(z_j^{(L)}).
$$

把所有输出排成一列，就是矩阵形式：

```math

\underbrace{
  \begin{bmatrix}
    z_0^{(L)} \\
    z_1^{(L)}
  \end{bmatrix}
}_{z^{(L)}}
=
\underbrace{
  \begin{bmatrix}
    w_{00}^{(L)} & w_{01}^{(L)} & w_{02}^{(L)} \\
    w_{10}^{(L)} & w_{11}^{(L)} & w_{12}^{(L)}
  \end{bmatrix}
}_{W^{(L)}}
\underbrace{
  \begin{bmatrix}
    a_0^{(L-1)} \\
    a_1^{(L-1)} \\
    a_2^{(L-1)}
  \end{bmatrix}
}_{a^{(L-1)}}
+
\underbrace{
  \begin{bmatrix}
    b_0^{(L)} \\
    b_1^{(L)}
  \end{bmatrix}
}_{b^{(L)}}.

```

$$
z^{(L)}=W^{(L)}a^{(L-1)}+b^{(L)},
\qquad
a^{(L)}=\sigma(z^{(L)}).
$$

其中 $\sigma$ 对向量中的每个元素分别作用。单样本的**平方和损失（sum of squared errors）**为：

$$
C_0=\sum_{j=0}^{n^{(L)}-1}\left(a_j^{(L)}-y_j\right)^2.
$$

### 2. 反向传播：对谁求导，决定要不要加和

#### ① 对一个权重求导：只看这一条边

固定 $j,k$，根据**链式法则（chain rule）**：

$$
\frac{\partial C_0}{\partial w_{jk}^{(L)}}
=
\frac{\partial C_0}{\partial a_j^{(L)}}
\cdot
\frac{\partial a_j^{(L)}}{\partial z_j^{(L)}}
\cdot
\frac{\partial z_j^{(L)}}{\partial w_{jk}^{(L)}}
=
2(a_j^{(L)}-y_j)\,\sigma'(z_j^{(L)})\,a_k^{(L-1)}.
$$

这里**没有求和号**：损失中只有第 $j$ 项含有 $a_j^{(L)}$；而 $z_j^{(L)}$ 的求和式中，只有第 $k$ 项含有 $w_{jk}^{(L)}$。

#### ② 对一个偏置求导：最后一个因子是 1

$$
\frac{\partial C_0}{\partial b_j^{(L)}}
=
\frac{\partial C_0}{\partial a_j^{(L)}}
\cdot
\frac{\partial a_j^{(L)}}{\partial z_j^{(L)}}
\cdot
\frac{\partial z_j^{(L)}}{\partial b_j^{(L)}}
=
2(a_j^{(L)}-y_j)\,\sigma'(z_j^{(L)}).
$$

它与权重梯度的区别是：偏置 $b_j^{(L)}$ 直接加在 $z_j^{(L)}$ 上，所以最后一个因子是 $1$，而不是输入 $a_k^{(L-1)}$。

#### ③ 对一个输入求导：把通往各输出的贡献相加

$$
\frac{\partial C_0}{\partial a_k^{(L-1)}}
=
\sum_{j=0}^{n^{(L)}-1}
\frac{\partial C_0}{\partial a_j^{(L)}}
\cdot
\frac{\partial a_j^{(L)}}{\partial z_j^{(L)}}
\cdot
\frac{\partial z_j^{(L)}}{\partial a_k^{(L-1)}}
=
\sum_{j=0}^{n^{(L)}-1}
2(a_j^{(L)}-y_j)\,\sigma'(z_j^{(L)})\,w_{jk}^{(L)}.
$$

这里**需要对 $j$ 求和**：固定的是输入 $k$，但它连向本层的每一个输出 $j$。

### 3. 数值例子：3 个输入，预测 2 个小时的用电量

输入依次是处理过的「室外温度、楼内人数、当前负载」；输出依次是第一个小时、第二个小时的预测用电量。取：

$$
a^{(L-1)}=
\begin{bmatrix}2\\1\\2\end{bmatrix},
\qquad
W^{(L)}=
\begin{bmatrix}
0.5&1&0\\
1&0&0.5
\end{bmatrix},
\qquad
b^{(L)}=
\begin{bmatrix}1\\1\end{bmatrix},
\qquad
y=
\begin{bmatrix}2\\6\end{bmatrix}.
$$

#### 第一步：算预测值和损失


$$
z^{(L)}
=
\begin{bmatrix}0.5&1&0\\1&0&0.5\end{bmatrix}
\begin{bmatrix}2\\1\\2\end{bmatrix}
+
\begin{bmatrix}1\\1\end{bmatrix}
=
\begin{bmatrix}3\\4\end{bmatrix}.
$$

取激活函数 $\sigma(z)=\operatorname{ReLU}(z)=\max(0,z)$。两个位置的 $z$ 都大于 0，所以预测值仍是 $3,4$，且两个位置的激活导数都是 $1$。

$$
C_0=(3-2)^2+(4-6)^2=5.
$$

#### 第二步：把两个输出各自的导数排成一列

三个梯度公式都用到了 $2(a_j^{(L)}-y_j)\sigma'(z_j^{(L)})$。它就是损失对 $z_j^{(L)}$ 的导数。把两个位置的结果排成列向量：

$$
\frac{\partial C_0}{\partial z^{(L)}}
=
\begin{bmatrix}
2(a_0^{(L)}-y_0)\,\sigma'(z_0^{(L)})\\
2(a_1^{(L)}-y_1)\,\sigma'(z_1^{(L)})
\end{bmatrix}
=
\begin{bmatrix}2(3-2)\cdot1\\2(4-6)\cdot1\end{bmatrix}
=
\begin{bmatrix}2\\-4\end{bmatrix}.
$$

#### 第三步：算权重、偏置、输入的梯度

**权重梯度：列向量乘输入的转置，得到与权重同形状的 $2\times3$ 矩阵。**

$$
\frac{\partial C_0}{\partial W^{(L)}}
=
\frac{\partial C_0}{\partial z^{(L)}}(a^{(L-1)})^\top
=
\begin{bmatrix}2\\-4\end{bmatrix}
\begin{bmatrix}2&1&2\end{bmatrix}
=
\begin{bmatrix}4&2&4\\-8&-4&-8\end{bmatrix}.
$$

这是**外积（outer product）**。例如第二行第一列对应 $w_{10}^{(L)}$：它的梯度是 $(-4)\times2=-8$，只用到输出 $1$ 的导数和输入 $0$ 的值。

**偏置梯度：直接保留这一列，不用乘输入。**

$$
\frac{\partial C_0}{\partial b^{(L)}}
=
\frac{\partial C_0}{\partial z^{(L)}}
=
\begin{bmatrix}2\\-4\end{bmatrix}.
$$

**输入梯度：用权重矩阵的转置左乘，得到与输入同形状的 $3\times1$ 向量。**

$$
\frac{\partial C_0}{\partial a^{(L-1)}}
=
(W^{(L)})^\top\frac{\partial C_0}{\partial z^{(L)}}
=
\begin{bmatrix}0.5&1\\1&0\\0&0.5\end{bmatrix}
\begin{bmatrix}2\\-4\end{bmatrix}
=
\begin{bmatrix}-3\\2\\-2\end{bmatrix}.
$$

以第一个输入为例：它通往两个输出的权重是 $0.5$ 和 $1$，原本放在 $W^{(L)}$ 的第一列。转置把这一列变成一行，矩阵乘法就能把两条路径的贡献加起来：

$$
\frac{\partial C_0}{\partial a_0^{(L-1)}}
=
\underbrace{0.5\times2}_{\text{经过第一个输出}}
+
\underbrace{1\times(-4)}_{\text{经过第二个输出}}
=-3.
$$

**记忆方法：前向时，一个输出汇总所有输入；反向时，一个输入汇总所有输出传回的梯度。单个权重只对应一条边，不需要汇总。**

# pytorch

### MLP

#### Model.train()/.eval()的区别

| 网络层                | 训练模式 `train()`                        | 评估模式 `eval()`      |
| --------------------- | ----------------------------------------- | ---------------------- |
| Linear、ReLU          | 正常计算                                  | 正常计算               |
| Dropout               | 随机将部分激活值置零                      | 关闭这种随机丢弃       |
| BatchNorm（默认配置） | 使用当前 batch 的统计量，并更新运行统计量 | 使用训练时积累的统计量 |



### CausalSelfAttention（single head）

#### QKV的组成

```text
x是经过embedding之后的token序列（共Batch个）的集合
x.shape = [B,T,D]
```

| 符号 | 含义                         | 例子 |
| ---- | ---------------------------- | ---- |
| `B`  | batch size，一次处理几条序列 | `2`  |
| `T`  | 每条序列包含多少个 token     | `5`  |
| `D`  | 每个 token 用多少个数字表示  | `4`  |

```text
序列 1：I like cats
序列 2：You like dogs

⬇️ tokenizer

token_ids = [[12,7,3,9,0],
						 [21,7,15,4,0],]
token_id.shape = [B,T] = [2,5]，共2条序列并行计算，每个序列有5个token

⬇️ embedding
x = [ # tensor x, 2 batches(B = 2)
			[ # batch1, 5 token(T = 5)
				[0.2, -0.1, 0.7, 0.4], # 1st token, dim4(D = 4)
				[0.5,  0.3, 0.1, 0.8],  
				[-0.2, 0.6, 0.4, 0.1], 
				[0.9,  0.2, 0.0, 0.3], 
				[0.1, -0.4, 0.5, 0.2]
			], 
		 	[ # batch 2
		 		[0.2, -0.1, 0.7, 0.4], 
				[0.5,  0.3, 0.1, 0.8],  
				[-0.2, 0.6, 0.4, 0.1], 
				[0.9,  0.2, 0.0, 0.3], 
				[0.1, -0.4, 0.5, 0.2]
			],
		]

```



# naive 训练/推理

## Attention

```text
输入：x (B,T,D), d_model = D

⬇️经过3个linear层（x@W_Q, x@W_k, x@W_V）(D, D)

Q,K,V (B,T,D)

⬇️Score = Q @ transpose(K)/ sqrt(d)

Score(B,T,T), V(B,T,D)

⬇️Score = mask(Score)，Score的右上半部分都为-inf

Score(B,T,T), V(B,T,D)

⬇️weights = softmax(Score)

Weights(B,T,T), V(B,T,D)

⬇️context = Weights@V

context(B,T,D)

⬇️Linear层（output），给multihead用
output(B,T,D)
```

## FFN

```text
输入：x(B,T,D)

x(B,T,D) = linear1(x)  # 线性层1
hidden(B,T,D) = relu(x)/gelu(x)/...  # 非线性激活
output(B,T,D) = linear2(x)  # 线性层2
```

## Transformer Block

```text
输入：x(B,T,D)

x(B,T,D) = LayerNorm(x)
x(B,T,D) = attention(x)
x(B,T,D) = LayerNorm(x)
output(B,T,D) = FFN(x)
```

## Transformer

```text
输入：x(B,T)
⬇️embedding
x(B,T,D) = token_vector(B,T,D)+position_vector(T,D)
⬇️transformer block 迭代多次
x(B,T,D)，携带上下文的向量，每个token位置对应的vector都包含了之前token的信息
⬇️LayerNorm
x(B,T,D)
⬇️logits = lm_head(x), lm_head是一个linear(D,V)
Logits(B,T,V)，未归一化的分数，每个token位置都是一个V维向量，是对每个v的打分
```

## Train

* 其中get_batch 的一对 x, y 错开1位
* 

```text
model = Transformer
loss_fn
optimizer

train_loop:
	input(dataset) = TEXT
	data = tokenize(TEXT)
	
	model.train()
	x,y(B,T) = getbatch(data) # 将data切分成 SEQ_LEN（T） 的长度
	
	optimizer.set_zero()
	
  logits(B,T,V) = model(x)
  
  loss_fn(logits(B*T,V), y(B,T))
  backward()
  optimizer.step()
```

## Inference

```text
inference(input):
	model.eval()
	token_id(B,?) = tokenize(input)
	infer_loop:
		context(B,T) = formalize(token_id) # token_id的每个batch，都取最后（最新）的 T 个vector，因为上下文是有限的
		
		logits(B,T,V) = model(context)
		
		next_logits(B,V) = logits[:,-1,:] # 只取最后1维
		probabilities(B,V) = softmax(next_logits)
		next_id(B) = multinormial(probability) 
		
		token_id.append(next_id) # 将新生成的token拼接到最后
```



# Lecture 2 PyTorch

## 计算量/计算速度(Float point operation)

问题1:

```text
Question: How long would it take to train a 70B parameter model on 15T tokens on 1024 H100s?
    total_flops = 6 * 70e9 * 15e12  
    h100_flop_per_sec = 1979e12 / 2
    mfu = 0.5
    flops_per_day = h100_flop_per_sec * mfu * 1024 * 60 * 60 * 24  
    days = total_flops / flops_per_day  
```

问题2:

```text
Question: What's the largest model that you can train on 8 H100s using AdamW?
    h100_bytes = 80e9  
    bytes_per_parameter = 2 + 2 + (4 + 4)  # parameters (2), gradients (2), optimizer state (4 + 4) 
    num_parameters = (h100_bytes * 8) / bytes_per_parameter  
    Caveat: activations are not accounted for (depends on batch size and sequence length), so this is an upper bound.
    注：此处只是粗略计算，具体需要看并行方案
```

#### FLOP（float-point operation）

* 用于衡量 computation cost
* 歧义：
  * FLOPs: floating-point operations (measure of computation done)
    * 衡量float 计算数量
  * FLOP/s（FLOPS）: floating-point operations per second (also written as FLOPS), which is used to measure the speed of hardware. 
    * 衡量速度

##### 矩阵计算中的flop计算

```text
x = torch.ones(B, D, device=cuda_if_available())
w = torch.randn(D, K, device=cuda_if_available())
y = x @ w

How many FLOPs is this matmul?
x: B*D
w: D*K
y: B*K
```

```text
每个 y[i][j] 都需要 D 次 x与w中元素的 乘法 + 加法，共 2*D 次 FLOPs
y共有 B*K 个元素，共需要：2*B*K*D 次 FLOPs
```

##### MFU (model FLOPs utilization)

* 定义：对于FLOPs的利用率
* MFU >= 0.5 已经很不错了

```python
# 总FLOPs
actual_num_flops = 2 * B * D * K  

# 测量这次矩阵乘法的时间
actual_time = benchmark(lambda: x @ w)  

# FLOPS（FLOP's），计算速度
actual_flop_per_sec = actual_num_flops / actual_time 

# promised FLOPS（声称的速度） 和操作的data type高度相关
promised_flop_per_sec = get_promised_flop_per_sec(x.dtype) 

# 实际的速度 达到了 声明速度 的多少
mfu = actual_flop_per_sec / promised_flop_per_sec if promised_flop_per_sec else None
```

## Mem/Compute-bound

假设一个算子（如 y = x@w），

该算子：共需要做 \(F\) 次浮点运算，读写显存共 \(Q\) 字节，GPU的峰值算力为 $P$ FLOPS，HBM bandwidth 为 $B$  bytes/s

|                 | 怎么算                   | 含义                                                     |
| :-------------- | ------------------------ | -------------------------------------------------------- |
| 计算时间        | \(T_\text{compute}=F/P\) | 峰值算力为 \(P\) FLOP/s，最快要算多久                    |
| 搬运时间        | \(T_\text{memory}=Q/B\)  | 显存带宽为 \(B\) byte/s，最快要搬多久                    |
| 硬件平衡点      | $P/B$                    | HBM 每送来 1 B data 所需的时间，计算单元有能力做多少运算 |
| kernel 计算强度 | $F/Q$                    | 需要和硬件平衡点比较                                     |

* 例子
  * H100 参数：稠密 BF16 Tensor Core 峰值算力 \(P=989.5\) TFLOP/s，显存带宽 \(B=3.35\) TB/s。代码里 `1979e12 / 2` 是从带结构化稀疏加速的标称值换算到稠密计算值。于是：

$$
P/B=989.5/3.35\approx295\ \text{FLOP/byte}
$$

​	 * **295 的直观含义**：在这个模型里，显存每送来 1 字节数据的时间，计算单元有能力做约 295 次浮点运算。如果每字节只对应 1 次运算，即便显存已经全速搬运，数据也不够喂满计算单元。

- \(F/Q<295\)：搬运时间更长，模型判断为**显存带宽受限（memory-bound）**。
- \(F/Q>295\)：计算时间更长，模型判断为**计算受限（compute-bound）**。

#### Roofline model

这就是**屋顶线模型（Roofline model）**：算子的性能上限是 \(\min(P,\;B\times F/Q)\)。算术强度低时，性能上限随强度上升，是一条斜线；达到平衡点后，上限变成水平的峰值算力线。注意，**这是理想上限，不是实测速度**；尤其是逐元素运算，并不能直接使用矩阵乘的 Tensor Core 峰值。

![image-20261125123240782](/Users/cao/AIInfra/Research/essay reading/image/image-20261125123240782.png)



#### 例子

##### Matrix_vector_mul

```python
n = 1024
x = torch.ones(n, dtypes = torch.bfloat16, device = cuda_if_available())
w = torch.ones(n,n, dtypes = torch.bfloat16, device = cuda_if_available())
y = x@w

FLOPs = (n+n-1)*n = n*(2n-1) 
bytes = 2*n+2*n*n+2*n = 2*(n*n + 2n) # *2 是因为 bfloat16 大小为 2Byte

arithmetic_intensity = FLOPs/bytes # 约等于 1

h100_accelerator_intensity = h100_flop_per_sec/h100_bytes_per_sec

# arithmetic_intensity = 1 < h100_accelerator_intensity = 293
# 为 Mem bound
```

```python
communication_time = bytes / h100_bytes_per_sec  
computation_time = flops / h100_flop_per_sec  
# Assume we can overlap communication and computation perfectly.
total_time = max(communication_time, computation_time) 
```

* inference 是 mem bound，因为是逐个生成token，进行的是vector_matrix_mul

##### Matmul

```python
n = 1024
x = torch.ones(n,n,dtypes = torch.bfloat16, device = cuda_if_available())
w = torch.ones(n,n,dtypes = torch.bfloat16, device = cuda_if_available())
y = x@w

flops = n*n*(n+n-1) = n*n*(2*n-1)
bytes = 2*(n*n*3)

arithmetic_intensity = flops/bytes  # 约等于 n/3
# 当n = 1024时，arithmetic_intensity = 341 > 293，为 compute bound
```

* training 是 compute bound，因为涉及到大量的矩阵乘法(matmul)



## 训练过程 FLOP 分析

#### 例子：一个简单的 two-layer linear network

```python
x = torch.ones(B,D, device = cuda_if_available())
w1 = torch.randn(D,D, device = cuda_if_available(), requires_grad=True) # weight for linear1
w2 = torch.randn(D,D, device = cuda_if_available(), requires_grad=True) # weight for linear2

h1 = einsum(x,w1,"Batch in, in out = B out")
h2 = einsum(h1,w2,"Batch in, in out = B out")

loss = h2.square().mean()  # 希望每个元素都趋近于0

h1.retain_grad()  # For debugging
h2.retain_grad()  # For debugging
loss.backward()
```

##### Forward

* 我们只关注h2

  ```text
  h2 = einsum(h1,w2,"B D_in, D_in D_out = B D_out")
  
  输出为 B*D，h2每个元素都经过 D次 "+","*"（2Flops）
  共 2*(B*D)*D 次运算
  ```

##### Backward

* 只关注h1@w2 -> h2的反向

  * 假设 h2_grad 已经算好了
  
  ```text
  h1_grad = einsum(h2.grad, w2, "batch out, in out -> batch in") # (B,in) * out
  																															 # 因为 每个 in 都会 连接到所有 out
  
  w2_grad = einsum(h2.grad, h1, "batch out, batch in -> in out") # (in,out) * B, 
  																															 # 因为共有B个序列，每个序列用一套 B
  
  共涉及到 2 个矩阵乘法
  
  FLOPs = 2*B*D*D + 2*B*D*D
  ```
  

##### 总：

* 对于MLP：

  * B 个 token 序列（B个batch），D 维度的 d_model

  ```text
  FLOPs (MLP) = FLOPs(Forward) + FLOPs(Backward)
  						= 6*B*D*D
  ```

* 对于transformer
  * 共x个

