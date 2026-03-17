import numpy as np
import dgl
import torch
import dgl.function as fn
import torch.nn as nn
import dgl.nn as dglnn
import torch.nn.functional as F
from layers import MPNN, self_attention_single_head, middle_layer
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


class DotProductPredictor(nn.Module):
    def message_func(edges):
        return {'score': edges.src['h'] + edges.dst['h']}

    def forward(self, graph, h, w, all_edges):
    #def forward(self, graph, h, all_edges):
        # h是从5.1节的GNN模型中计算出的节点表示
        with graph.local_scope():
            graph.ndata['h'] = h
            graph.apply_edges(fn.u_dot_v('h', 'h', 'score'))
            # score = graph.edata['score']
            # for i in range(len(score)):
            #     u_id = all_edges[0][i]
            #     v_id = all_edges[1][i]
            #     score[i] = score[i] * (w[u_id][v_id] + w[v_id][u_id])
            # graph.edata['score'] = score
            return graph.edata['score']


# class SumProductPredictor(nn.Module):
#     def forward(self, graph, h):
#         # h是从5.1节的GNN模型中计算出的节点表示
#         with graph.local_scope():
#             graph.ndata['h'] = h
#             graph.apply_edges(fn.u_add_v('h', 'h', 'score'))
#             return torch.sum(graph.edata['score'], dim=1)
#
#
# class CosineSimilarity(nn.Module):
#     def forward(self, graph, h):
#         with graph.local_scope():
#             graph.ndata['h'] = h
#             graph.apply_edges(lambda edges: {'score': F.cosine_similarity(edges.src['h'], edges.dst['h'], dim=1)})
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

        self.attention = middle_layer(feat_dim, num_wkr, num_tsk)

        self.pred = DotProductPredictor()

        self.bn = torch.nn.BatchNorm1d(num_features=self.feat_dim, eps=1e-5, momentum=0.1, affine=True)
        # self.pred = SumProductPredictor()
        # self.pred = CosineSimilarity()

        self.gru = nn.GRU(self.feat_dim, self.feat_dim, self.gru_layer,bidirectional=True)  # input_size,hidden_size,num_layers #模拟工人长期偏好
        self.layer = nn.Linear(in_features=self.feat_dim*3, out_features=self.feat_dim)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, g, neg_g, x, all_edges):
        x = self.gcae(g, x)   # 特征矩阵更新
        h = self.sage(g, x)                                # graph and node features matrix
        h = self.bn(h)

        # h = self.dropout(h)
        # h = self.sage(g, h)
        # h = self.bn(h)
        # h = self.dropout(h)

        w = self.attention(h).squeeze(1)

        output, hn = self.gru(h)
        #h = torch.cat((h, output), dim = -1)              #注释掉

        return self.pred(g, output, w, all_edges), self.pred(neg_g, output, w, all_edges), output
        #return self.pred(g, output, all_edges), self.pred(neg_g, output, all_edges), output                              #去掉w 多头注意力
