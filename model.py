import torch
import torch.nn as nn
import math


# 通过自注意力，提取出每个字符在上下文语境下的「内涵」
class SelfAttention(nn.Module):
    def __init__(self, masked=0, cdim=64):
        super().__init__()
        self.dim = cdim
        self.wQ = nn.Linear(cdim, cdim)
        self.wK = nn.Linear(cdim, cdim)
        self.wV = nn.Linear(cdim, cdim)
        self.mask = masked

    def forward(self, X):
        Q = self.wQ(X)
        K = self.wK(X)
        V = self.wV(X)  # [n,len,64]

        score = Q @ K.transpose(-1, -2)  # [n,len,len]
        score = score / torch.sqrt(torch.tensor(self.dim))

        if self.mask:
            len = X.shape[1]
            mask = torch.tril(torch.ones(len, len))  # 下三角矩阵
            score = score.masked_fill(mask == 0, float("-inf"))

        score = torch.softmax(score, dim=-1)  # [n,len,len]

        Sval = score @ V  # [n,len,64]
        return Sval


# 交叉注意力，在解码阶段，提取输入序列在输出语境下的「内涵」
class CrossAttention(nn.Module):
    def __init__(self, cdim=64):
        super().__init__()
        self.dim = cdim
        self.wQ = nn.Linear(cdim, cdim)
        self.wK = nn.Linear(cdim, cdim)
        self.wV = nn.Linear(cdim, cdim)

    def forward(self, in_val, outp):
        Q = self.wQ(outp)
        K = self.wK(in_val)
        V = self.wV(in_val)  # [n,len_in,64]
        score = Q @ K.transpose(-1, -2)  # [n,len_out,len_in]
        score = score / torch.sqrt(torch.tensor(self.dim))
        score = torch.softmax(score, dim=-1)  # [n,len_out,len_in]

        Sval = score @ V  # [n,len_out,64]
        return Sval


import torch.nn.functional as F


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
        self.P = torch.zeros([max_len, dim])
        self.P[..., 0::2] = torch.sin(X)
        self.P[..., 1::2] = torch.cos(X)

    def forward(self, x):
        return x + self.P[None, : x.shape[1], :]


class Model(nn.Module):
    def __init__(self, vocab_size, cdim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, cdim)
        # self.inpos_embedding = nn.Embedding(30, cdim)  # 绝对位置编码
        # self.outpos_embedding = nn.Embedding(20, cdim)
        self.encoder_self_attn1 = SelfAttention(masked=0, cdim=cdim)
        # self.encoder_self_attn2 = SelfAttention(masked=0, cdim=cdim)
        self.decoder_self_attn = SelfAttention(masked=1, cdim=cdim)
        self.cross_attn = CrossAttention(cdim=cdim)
        self.out_mlp = OutMLP(vocab_size, cdim=cdim)

        self.pos_encode = PositionalEncoding(dim=cdim)

    def forward(self, in_val, outp):
        in_val = self.pos_encode(self.embedding(in_val))
        outp = self.pos_encode(self.embedding(outp))
        # in_val = self.embedding(in_val) + self.inpos_embedding(
        #     torch.arange(in_val.shape[1], device=in_val.device)
        # )
        # outp = self.embedding(outp) + self.outpos_embedding(
        #     torch.arange(outp.shape[1], device=outp.device)
        # )
        in_val = self.encoder_self_attn1(in_val)
        # in_val = self.encoder_self_attn2(in_val)
        outp = self.decoder_self_attn(outp)
        outp = self.cross_attn(in_val, outp)
        return self.out_mlp(outp)
