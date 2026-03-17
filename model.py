import numpy as np
import dgl
import torch
import dgl.function as fn
import torch.nn as nn
import dgl.nn as dglnn
import torch.nn.functional as F
from layers import MPNN, self_attention_single_head
from scipy import spatial
import torch.nn.functional as F
from GCAs import ImprovGCN

n_hid = 256

# 构建一个2层的GNN模型
# class SAGE(nn.Module):
#     def __init__(self, in_feats, hid_feats, out_feats):
#         super().__init__()
#         # 实例化SAGEConve，in_feats是输入特征的维度，out_feats是输出特征的维度，aggregator_type是聚合函数的类型
#         self.conv1 = dglnn.SAGEConv(
#             in_feats=in_feats, out_feats=hid_feats, aggregator_type='lstm')
#         self.conv2 = dglnn.SAGEConv(
#             in_feats=hid_feats, out_feats=out_feats, aggregator_type='lstm')
#
#     def forward(self, graph, inputs):
#         # 输入是节点的特征
#         h = self.conv1(graph, inputs)
#         h = F.relu(h)
#         h = self.conv2(graph, h)
#         return h


class MLPPredictor(nn.Module):
    """
    MLP边预测器：将源节点和目标节点特征拼接后经双层MLP得到边得分。
    相比简单点积，MLP可以捕捉更丰富的非线性交互关系。
    结构：[h_src || h_dst] → Linear(2D, D) → ReLU → Linear(D, 1) → score
    """
    def __init__(self, in_features):
        super().__init__()
        self.W1 = nn.Linear(in_features * 2, in_features)
        self.W2 = nn.Linear(in_features, 1)

    def forward(self, graph, h, all_edges):
        with graph.local_scope():
            graph.ndata['h'] = h
            graph.apply_edges(
                lambda edges: {'score': self.W2(
                    F.relu(self.W1(torch.cat([edges.src['h'], edges.dst['h']], dim=1)))
                ).squeeze(1)}
            )
            return graph.edata['score']


# DotProductPredictor（原始实现，已替换为MLPPredictor）
# class DotProductPredictor(nn.Module):
#     def forward(self, graph, h, all_edges):
#         with graph.local_scope():
#             graph.ndata['h'] = h
#             graph.apply_edges(fn.u_dot_v('h', 'h', 'score'))
#             return graph.edata['score']


class Model(nn.Module):
    def __init__(self, feat_dim, hidden_features, out_features, e_dim, num_wkr, num_tsk, gru_layer, in_feat, out_feat): #手动添加 in_feat  out_feat两个维度
        self.feat_dim = feat_dim
        self.hidden_features = hidden_features
        self.out_features = out_features
        self.e_dim = e_dim
        self.gru_layer = gru_layer

        # 特征检测模块的输入输出维度  分别是： -- 128 128
        self.in_feat = in_feat
        self.out_feat = out_feat

        super(Model, self).__init__()

        # self.sage = SAGE(self.feat_dim, self.hidden_features, self.out_features)
        self.sage = MPNN(self.feat_dim, num_wkr, num_tsk, e_dim)  # 定义MPNN类 处理图数据
        # 可能为：self.feat.dim = features.shape[1]

        #self.gcae = ImprovGCN(self.feat_dim, n_hid, out_features,0.) #ImprovGCN: def __init__(self, in_feat, n_hid, n_out, drop_out):
        # 图卷积自编码器 GCAs
        self.gcae = ImprovGCN(self.in_feat, n_hid, out_feat,0.) #ImprovGCN: def __init__(self, in_feat, n_hid, n_out, drop_out):  128 256 1

        self.attention = self_attention_single_head(feat_dim, num_wkr, num_tsk)

        self.pred = MLPPredictor(self.feat_dim)

        self.bn = torch.nn.BatchNorm1d(num_features=self.feat_dim, eps=1e-5, momentum=0.1, affine=True)

        # 用TransformerEncoder替换双向GRU：
        # GRU对节点集合强加了虚假的顺序依赖（节点按ID排序，无时序意义），
        # TransformerEncoder是置换等变的，能对无序节点集合正确建模全局成对交互。
        # 配置：d_model=feat_dim, nhead=4 (feat_dim=128 可被4整除),
        #       num_layers=gru_layer（复用现有超参数）
        _enc_layer = nn.TransformerEncoderLayer(
            d_model=self.feat_dim, nhead=4,
            dim_feedforward=self.feat_dim * 4,
            dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(_enc_layer, num_layers=self.gru_layer)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, g, neg_g, x, all_edges):
        x = self.gcae(g, x)   # 特征矩阵更新（GATConv自编码器）
        h = self.sage(g, x)                                # graph and node features matrix
        h = self.bn(h)

        # self_attention_single_head输出与h同形状(N, feat_dim)，使用残差连接融合注意力增强特征
        h = h + self.attention(h)

        # TransformerEncoder: (N, feat_dim) → (1, N, feat_dim) → encoder → (N, feat_dim)
        # 置换等变：不依赖节点的排列顺序，正确建模无序节点集合的全局交互
        output = self.transformer(h.unsqueeze(0)).squeeze(0)

        return self.pred(g, output, all_edges), self.pred(neg_g, output, all_edges), output
