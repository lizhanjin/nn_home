import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dgl.nn.pytorch import GraphConv
from GCAs import ImprovGCN
global mul
mul = 0

# 特征表示更新--异常检测阶段

# class GraphConvLayer(nn.Module):
#     def __init__(self, in_features, out_features):
#         super(GraphConvLayer, self).__init__()
#         self.in_features = in_features
#         self.out_features = out_features
#         self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
#         self.bias = nn.Parameter(torch.FloatTensor(out_features))
#         self.reset_parameters()
#
#     def reset_parameters(self):
#         nn.init.kaiming_uniform_(self.weight, a=nn.init.calculate_gain('relu'))
#         if self.bias is not None:
#             nn.init.zeros_(self.bias)
#
#     def forward(self, X, A):                        # X 代表节点特征矩阵       A 代表邻接矩阵
#         X = torch.mm(A, X)
#         return F.relu(torch.mm(X, self.weight.t()) + self.bias)
#
# class GCAE(nn.Module):
#     def __init__(self, num_features, hidden_size, output_size):
#         super(GCAE, self).__init__()
#         self.encoder = GraphConvLayer(num_features, hidden_size)
#         self.decoder = GraphConvLayer(hidden_size, output_size)
#
#     def forward(self, X, A):
#         encoded = self.encoder(X, A)
#         decoded = self.decoder(encoded, A)
#         return decoded



class MPNN(nn.Module):                                                                                                  # 继承   处理图数据
    def __init__(self, feat_dim, num_wkr, num_tsk, e_dim):
        super(MPNN, self).__init__()
        self.feat_dim = feat_dim
        self.e_dim = e_dim
        self.num_wkr = num_wkr
        self.num_tsk = num_tsk

        #self.gcae = GCAE()

        self.w1_wkr = nn.Parameter(                                              #可学习权重参数
            torch.Tensor(feat_dim + self.e_dim, feat_dim))  # 256,128
        self.b1_wkr = nn.Parameter(torch.Tensor(1, feat_dim))              #可学习偏置参数
        nn.init.xavier_uniform_(                                                 #xavier初始化方法
            self.w1_wkr, gain=nn.init.calculate_gain('relu'))
        nn.init.xavier_uniform_(
            self.b1_wkr, gain=nn.init.calculate_gain('relu'))

        self.w1_tsk = nn.Parameter(
            torch.Tensor(feat_dim + self.e_dim, feat_dim))  # 256,128
        self.b1_tsk = nn.Parameter(torch.Tensor(1, feat_dim))
        nn.init.xavier_uniform_(
            self.w1_tsk, gain=nn.init.calculate_gain('relu'))
        nn.init.xavier_uniform_(
            self.b1_tsk, gain=nn.init.calculate_gain('relu'))

        self.w2_wkr = nn.Parameter(torch.Tensor(feat_dim, feat_dim))  # 128,128
        self.b2_wkr = nn.Parameter(torch.Tensor(1, feat_dim))
        nn.init.xavier_uniform_(
            self.w2_wkr, gain=nn.init.calculate_gain('relu'))
        nn.init.xavier_uniform_(
            self.b2_wkr, gain=nn.init.calculate_gain('relu'))

        self.w2_tsk = nn.Parameter(torch.Tensor(feat_dim, feat_dim))  # 128,128
        self.b2_tsk = nn.Parameter(torch.Tensor(1, feat_dim))
        nn.init.xavier_uniform_(
            self.w2_tsk, gain=nn.init.calculate_gain('relu'))
        nn.init.xavier_uniform_(
            self.b2_tsk, gain=nn.init.calculate_gain('relu'))

        self.w3_wkr = nn.Parameter(torch.Tensor(feat_dim * 2, 1))  # 256,1
        self.b3_wkr = nn.Parameter(torch.Tensor(1, 1))
        nn.init.xavier_uniform_(
            self.w3_wkr, gain=nn.init.calculate_gain('relu'))
        nn.init.xavier_uniform_(
            self.b3_wkr, gain=nn.init.calculate_gain('relu'))

        self.w3_tsk = nn.Parameter(torch.Tensor(feat_dim * 2, 1))  # 256,1
        self.b3_tsk = nn.Parameter(torch.Tensor(1, 1))
        nn.init.xavier_uniform_(
            self.w3_tsk, gain=nn.init.calculate_gain('relu'))
        nn.init.xavier_uniform_(
            self.b3_tsk, gain=nn.init.calculate_gain('relu'))

        # self.e_wkr = nn.Parameter(torch.Tensor(num_rels, 1, self.e_dim))
        # nn.init.xavier_uniform_(
        #     self.e_wkr, gain=nn.init.calculate_gain('relu'))
        # self.e_tsk = nn.Parameter(torch.Tensor(num_rels, 1, self.e_dim))
        # nn.init.xavier_uniform_(
        #     self.e_tsk, gain=nn.init.calculate_gain('relu'))

    def forward(self, g, features):                                 #接收图对象g和节点特征矩阵features

        #features = ImprovGCN()          #修改

        g.ndata['h'] = features                                     #把特征存储到图对象g的ndata字典中，键为h


        def msg_func_wkr(edges):                                                                                         #消息传递机制  工人节点的消息函数
            h_j = edges.src['h']        #从源节点获取隐藏状态h_j
            e_ij = edges.data['t_feat'] #获取边特征
            msg = torch.sigmoid(
                (torch.matmul(torch.cat((h_j, e_ij), dim=1), self.w1_wkr)).unsqueeze(      #cat 拼接
                    1) + self.b1_wkr)
            global mul
            mul = mul + 1
            return {'msg': msg}

        def red_func_wkr(nodes):                                                                                        # 消息聚合
            M_j = nodes.mailbox['msg'].squeeze(2)
            h_i = nodes.data['h'].unsqueeze(1)

            alpha = F.softmax(                                                                                          # 加权聚合邻居特征
                (torch.matmul(torch.cat((M_j, h_i.repeat(1, M_j.shape[1], 1)), dim=2), self.w3_wkr).unsqueeze(
                    1) + self.b3_wkr).squeeze(1), dim=1)

            hi_new = torch.sigmoid(
                torch.matmul((torch.sum(M_j.mul(alpha), dim=1)) + 0.5 * h_i.squeeze(1), self.w2_wkr) + self.b2_wkr)
            global mul
            mul = mul + 2
            return {'h': hi_new}

        def msg_func_tsk(edges):                                                                                        #消息传递机制 任务
            h_j = edges.src['h']
            e_ij = edges.data['t_feat']
            msg = torch.sigmoid(
                (torch.matmul(torch.cat((h_j, e_ij), dim=1), self.w1_tsk)).unsqueeze(
                    1) + self.b1_tsk)
            global mul
            mul = mul + 1
            return {'msg': msg}

        def red_func_tsk(nodes):
            c = 0.6
            M_j = nodes.mailbox['msg'].squeeze(2)
            h_i = nodes.data['h'].unsqueeze(1)

            alpha = F.softmax(
                (torch.matmul(torch.cat((M_j, h_i.repeat(1, M_j.shape[1], 1)), dim=2), self.w3_tsk).unsqueeze(
                    1) + self.b3_tsk).squeeze(1), dim=1)

            hi_new = torch.sigmoid(
                torch.matmul(((1 - c) * torch.sum(M_j.mul(alpha), dim=1)) + c * h_i.squeeze(1),
                             self.w2_tsk) + self.b2_tsk)
            global mul
            mul = mul + 2

            return {'h': hi_new}

        g.pull(g.nodes()[range(self.num_wkr)], message_func=msg_func_wkr, reduce_func=red_func_wkr)                     #GNN拉取操作 g.pull应用消息传递和聚合到图的不同部分
        g.pull(g.nodes()[range(self.num_wkr, self.num_wkr + self.num_tsk)], message_func=msg_func_tsk,
               reduce_func=red_func_tsk)

        return g.ndata.pop('h')


class attention_single_head(nn.Module):
    def __init__(self, feat_dim, num_wkr, num_tsk):
        super(attention_single_head, self).__init__()
        self.feat_dim = feat_dim
        self.num_wkr = num_wkr
        self.num_tsk = num_tsk

        self.projection_q = nn.Linear(feat_dim, feat_dim)
        self.projection_k = nn.Linear(feat_dim, feat_dim)
        self.projection_v = nn.Linear(feat_dim, feat_dim)

        self.projection_q_tsk = nn.Linear(feat_dim, feat_dim)
        self.projection_k_tsk = nn.Linear(feat_dim, feat_dim)
        self.projection_v_tsk = nn.Linear(feat_dim, feat_dim)

    def forward(self, features):
        wkr_features = features[0:self.num_wkr]
        tsk_features = features[self.num_wkr: self.num_wkr + self.num_tsk]
        query = self.projection_q(features)
        key = self.projection_k(features)
        value = self.projection_v(features)
        weight_att = self.dot_product_attention(query, key, value)

        return weight_att

        # wkr_query = self.projection_q_wkr(wkr_features)
        # wkr_key = self.projection_k_wkr(wkr_features)
        # wkr_value = self.projection_v_wkr(wkr_features)
        # new_wkr_features = self.dot_product_attention(
        #     wkr_query, wkr_key, wkr_value)
        #
        # tsk_query = self.projection_q_tsk(tsk_features)
        # tsk_key = self.projection_k_tsk(tsk_features)
        # tsk_value = self.projection_v_tsk(tsk_features)
        # new_tsk_features = self.dot_product_attention(
        #     tsk_query, tsk_key, tsk_value)
        #
        # new_feature = torch.cat([new_wkr_features, new_tsk_features], dim=-2)
        #
        # return new_feature

    def dot_product_attention(self, query, key, value):
        d_k = query.size(-1)  # 获取query维度
        key_ = key.transpose(-2, -1)  # key矩阵转置
        scores = torch.matmul(query, key_) / math.sqrt(d_k)
        weights_att = F.softmax(scores, dim=-1)
        return weights_att


class self_attention_single_head(nn.Module):
    def __init__(self, feat_dim, num_wkr, num_tsk):
        super(self_attention_single_head, self).__init__()
        self.feat_dim = feat_dim
        self.num_wkr = num_wkr
        self.num_tsk = num_tsk

        self.projection_q_wkr = nn.Linear(feat_dim, feat_dim)
        self.projection_k_wkr = nn.Linear(feat_dim, feat_dim)
        self.projection_v_wkr = nn.Linear(feat_dim, feat_dim)

        self.projection_q_tsk = nn.Linear(feat_dim, feat_dim)
        self.projection_k_tsk = nn.Linear(feat_dim, feat_dim)
        self.projection_v_tsk = nn.Linear(feat_dim, feat_dim)

    def forward(self, features):
        wkr_features = features[0:self.num_wkr]
        tsk_features = features[self.num_wkr: self.num_wkr + self.num_tsk]

        wkr_query = self.projection_q_wkr(wkr_features)
        wkr_key = self.projection_k_wkr(wkr_features)
        wkr_value = self.projection_v_wkr(wkr_features)
        new_wkr_features = self.dot_product_attention(
            wkr_query, wkr_key, wkr_value)

        tsk_query = self.projection_q_tsk(tsk_features)
        tsk_key = self.projection_k_tsk(tsk_features)
        tsk_value = self.projection_v_tsk(tsk_features)
        new_tsk_features = self.dot_product_attention(
            tsk_query, tsk_key, tsk_value)

        new_feature = torch.cat([new_wkr_features, new_tsk_features], dim=-2)

        return new_feature

    def dot_product_attention(self, query, key, value):
        d_k = query.size(-1)  # 获取query维度
        key_ = key.transpose(-2, -1)  # [128,44]  # key矩阵转置
        scores = torch.matmul(query, key_) / math.sqrt(d_k)  # [44,44]
        weights_att = F.softmax(scores, dim=-1)  # [44,44]
        return torch.matmul(weights_att, value)


# middle_layer 已被 self_attention_single_head（加残差连接）取代，不再在主模型中使用。
# 保留此类以供参考。
class middle_layer(nn.Module):
    def __init__(self, feat_dim, num_wkr, num_tsk, num_heads=1):
        super(middle_layer, self).__init__()
        self.feat_dim = feat_dim
        self.num_wkr = num_wkr
        self.num_tsk = num_tsk
        self.num_nodes = num_wkr + num_tsk     #总结点数
        self.num_heads = num_heads             #注意力头数
        self.heads = nn.ModuleList()           #使用nn.ModuleList存储多个attention_single_head模块的列表
        for _ in range(num_heads):
            self.heads.append(attention_single_head(
                feat_dim, num_wkr, num_tsk))
        self.projection = nn.Linear(num_heads * (self.num_wkr + self.num_tsk), self.num_wkr + self.num_tsk)  #线性层 所有注意力头的输出后进行特征投影

    def forward(self, features):
        features = features.squeeze(1)    # 消除单维度大小为1的维度

        multiheads_output_list = []
        for head in self.heads:               # 遍历多头注意力机制 将结果添加到multiheads_output_list
            multiheads_output_list.append(head(features))
        outputs = torch.cat(multiheads_output_list, dim=-1)  #使用torch.cat(multiheads_output_list, dim=-1)将所有头的输出在最后一个维度上拼接 形成多维输出
        outputs = self.projection(outputs)           #线性层  特征投影

        return outputs.unsqueeze(1)    # 增加一个维度  保持与输入维度一致
