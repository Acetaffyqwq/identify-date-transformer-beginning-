import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Mergehead(nn.Module):
    def __init__(self, outdim, head, head_dim=64):
        super().__init__()
        self.linear = nn.Linear(head * head_dim, outdim)

    def forward(self, X):
        # X: [batch, seq_len, head_dim, num_heads]
        batch, seq_len, head_dim, num_heads = X.shape
        X = X.reshape(batch, seq_len, -1)  # [batch, seq_len, num_heads * head_dim]
        return self.linear(X)


class MutiHeadAttention(nn.Module):
    def __init__(self, num_heads=8, masked=0, cdim=64):
        super().__init__()
        self.num_heads = num_heads
        self.dim = cdim
        self.wQ = nn.Linear(cdim, cdim * num_heads)
        self.wK = nn.Linear(cdim, cdim * num_heads)
        self.wV = nn.Linear(cdim, cdim * num_heads)
        self.merge = Mergehead(cdim, num_heads)
        self.mask = masked

    def forward(self, X, Y):
        Q = self.wQ(X)
        K = self.wK(Y)
        V = self.wV(Y)  # [n,len,64*head]
        Q = Q.view(Q.shape[0], Q.shape[1], self.num_heads, -1).transpose(1, 2)
        K = K.view(K.shape[0], K.shape[1], self.num_heads, -1).transpose(1, 2)
        V = V.view(V.shape[0], V.shape[1], self.num_heads, -1).transpose(1, 2)
        # [n,head,len,64]
        score = Q @ K.transpose(-1, -2)  # [n,head,len,len]
        score = score / torch.sqrt(
            torch.tensor(self.dim, dtype=torch.float32, device=score.device)
        )

        if self.mask:
            len = X.shape[1]
            mask = torch.tril(torch.ones(len, len, device=score.device))  # 下三角矩阵
            score = score.masked_fill(mask == 0, float("-inf"))

        score = torch.softmax(score, dim=-1)  # [n,head,len,len]

        Sval = score @ V  # [n,head,len,64]
        return self.merge(Sval.permute(0, 2, 1, 3))  # [n,len,head,64]


# 通过自注意力，提取出每个字符在上下文语境下的「内涵」
class SelfAttention(nn.Module):
    def __init__(self, masked=0, cdim=64):
        super().__init__()
        self.dim = cdim
        self.mask = masked
        self.mutihead = MutiHeadAttention(8, masked)

    def forward(self, X):
        return self.mutihead(X, X)


# 交叉注意力，在解码阶段，提取输入序列在输出语境下的「内涵」
class CrossAttention(nn.Module):
    def __init__(self, cdim=64):
        super().__init__()
        self.dim = cdim
        self.mutihead = MutiHeadAttention()

    def forward(self, in_val, outp):
        return self.mutihead(outp, in_val)


# 输出层 MLP
class OutMLP(nn.Module):
    def __init__(self, outdim, cdim=64):
        super().__init__()
        self.L1 = nn.Linear(cdim, 64)
        self.L2 = nn.Linear(64, outdim)

    def forward(self, X):
        X = self.L1(X)
        return self.L2(F.relu(X))


# 正弦位置编码
class PositionalEncoding(nn.Module):
    def __init__(self, dim, max_len=50):
        super().__init__()
        X = torch.arange(0, max_len).view(-1, 1) / torch.pow(
            10000, torch.arange(0, dim, 2) / dim
        )  # [max_len,dim/2]
        self.register_buffer("P", torch.zeros([max_len, dim]))
        self.P[..., 0::2] = torch.sin(X)
        self.P[..., 1::2] = torch.cos(X)

    def forward(self, x):
        return x + self.P[None, : x.shape[1], :]


class Model(nn.Module):
    def __init__(self, vocab_size, cdim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, cdim)
        self.encoder_self_attn1 = SelfAttention(masked=0, cdim=cdim)
        self.decoder_self_attn = SelfAttention(masked=1, cdim=cdim)
        self.cross_attn = CrossAttention(cdim=cdim)
        self.out_mlp = OutMLP(vocab_size, cdim=cdim)

        self.pos_encode = PositionalEncoding(dim=cdim)

    def forward(self, in_val, outp):
        in_val = self.pos_encode(self.embedding(in_val))
        outp = self.pos_encode(self.embedding(outp))
        in_val = self.encoder_self_attn1(in_val)
        outp = self.decoder_self_attn(outp)
        outp = self.cross_attn(in_val, outp)
        return self.out_mlp(outp)
