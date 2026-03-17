"本文件用于图卷积自编码器的实现"

import numpy as np
import networkx as nx
import torch
import torch.nn as nn
import torch.optim as optim
import dgl
from dgl.nn.pytorch import GraphConv, GATConv
import torch.nn.functional as F


class GCA(nn.Module):
    def __init__(self, in_feats, hidden_size, out_feats):
        super(GCA, self).__init__()
        self.encoder = nn.Sequential(
            GraphConv(in_feats, hidden_size),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            GraphConv(hidden_size, out_feats),
            nn.Sigmoid()
        )

    def forward(self, g, x):

        h = self.encoder[0](g, x)
        h = self.encoder[1](h)

        x_recon = self.decoder[0](g, h)
        x_recon = self.decoder[1](x_recon)
        return x_recon

# 创建图数据
# def create_graph():
#
#     g = dgl.graph(( torch.tensor([0,1,2,3]), torch.tensor([1,2,3,0]) ))
#     #g = dgl.add_self_loop(g)
#
#     features = torch.tensor([[1, 2, 3, 4],
#                              [2, 3, 4, 1],
#                              [3, 4, 1, 2],
#                              [4, 1, 2, 3]], dtype=torch.float32)
#     return g, features

# # 初始化
# g, x = create_graph()
# g = g.to('cpu')
# x = x.to('cpu')
#
# model = GCA(in_feats=4, hidden_size=128, out_feats=4)
# optimizer = optim.Adam(model.parameters(), lr=0.01)
# criterion = nn.MSELoss()
#
# model.train()
#
# print(f"Graph has {g.number_of_nodes()} nodes and {g.number_of_edges()} edges")
#
#
# for epoch in range(200):
#     optimizer.zero_grad()
#     x_recon = model(g, x)
#     loss = criterion(x_recon, x)
#     loss.backward()
#     optimizer.step()
#     print(f'Epoch: {epoch:03d}, Loss: {loss.item():.4f}')

class CRD(torch.nn.Module):
    def __init__(self, in_feats, out_feats, p, num_heads=4):    # self.crd = CRD(in_feat, n_hid, drop_out)
        super(CRD, self).__init__()
        assert out_feats % num_heads == 0, \
            f"out_feats ({out_feats}) must be divisible by num_heads ({num_heads})"
        self.num_heads = num_heads
        # 使用GATConv替换GraphConv：多头图注意力，每头维度=out_feats//num_heads
        self.conv = GATConv(in_feats, out_feats // num_heads, num_heads=num_heads,
                            allow_zero_in_degree=True)
        self.p = p

    def reset_parameters(self):
        self.conv.reset_parameters()

    def forward(self, g, x):
        # GATConv输出形状: (N, num_heads, out_feats_per_head) → flatten → (N, out_feats)
        x = self.conv(g, x).flatten(1)
        x = F.relu(x)
        x = F.dropout(x, p=self.p, training=self.training)
        return x

class Decoder(nn.Module):
    def __init__(self,in_feats,out_feats):
        super(Decoder,self).__init__()
        self.deconv = GraphConv(in_feats,out_feats)
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.deconv.weight, gain=1.0)

    def forward(self,g,x):
        x = F.relu(self.deconv(g,x))
        return x
# class CLS(torch.nn.Module):
#     def __init__(self, in_feat, out_feat):       # self.cls = CLS(n_hid, n_out)
#         super(CLS, self).__init__()
#         self.conv = GraphConv(in_feat, out_feat)
#
#     def reset_parameters(self):
#         # self.conv.reset_parameters()
#         nn.init.xavier_uniform_(self.conv.weight, gain=1.0)
#
#     def forward(self, g, x):
#         x = self.conv(g, x)
#         x = F.softmax(x, dim=1)   # 分类
#         return x

class ImprovGCN(torch.nn.Module):
    def __init__(self, in_feat, n_hid, n_out, drop_out):
        super(ImprovGCN, self).__init__()
        self.crd = CRD(in_feat, n_hid, drop_out)
        self.cls = Decoder(n_hid, n_out)

    def reset_parameters(self):
        self.crd.reset_parameters()
        self.cls.reset_parameters()

    def forward(self, g, x):
        x = self.crd(g, x)
        x = self.cls(g, x)
        return x

    # def get_weights(self):
    #     return [w for n, w in self.named_parameters() if 'bias' not in n]


