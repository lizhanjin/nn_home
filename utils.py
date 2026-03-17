import random

import torch
import dgl
import numpy as np

def construct_negative_graph(graph, k, device, dataset, num_wkr):                                                       # 构建负样本图 用于负采样 参数：
    src, dst = graph.edges()    #图对象graph k 表示每个正样本要生成的负样本数量  num_wkr 表示工作节点的数量   src 边的源节点 dst 目标节点
    neg_src = src.repeat_interleave(k)
    neg_dst = torch.zeros(len(src) * k)
    # neg_dst = torch.randint(0, graph.num_nodes(), (len(src) * k,))
    for i in range(len(src)):
        if src[i] < num_wkr:
            neg_dst[k * i:k * (i + 1)] = torch.randint(num_wkr, graph.num_nodes(), (k,))
        else:
            neg_dst[k * i:k * (i + 1)] = torch.randint(0, num_wkr, (k,))
    # neg_dst = list(torch.randint(0, graph.num_nodes(), (len(src) * k,))).to(device)
    neg_src, neg_dst = neg_src.to(device), torch.tensor(neg_dst,dtype=torch.int64).to(device)
    return dgl.graph((neg_src, neg_dst), num_nodes=graph.num_nodes())

def check_data(data):
    for i in range(len(data)):
        if np.isnan(data[i][0]):
            temp = random.random()
            for j in range(len(data[i])):
                data[i][j] = temp
    return data

def compute_loss(pos_score, neg_score):
    # 间隔损失
    n_edges = pos_score.shape[0]
    return (1 - pos_score.unsqueeze(1) + neg_score.view(n_edges, -1)).clamp(min=0).mean()

def compute_acc(pos_score, neg_score, k): # 计算AUC
    # 计算acc
    sum = 0
    for i in range(pos_score.shape[0]):
        for j in range(k):
            if pos_score[i] > neg_score[i * k + j]:
                sum = sum + 1
            elif pos_score[i] == neg_score[i * k + j]:
                sum = sum + 0.5
    return sum / neg_score.shape[0]

def compute_precision(pos_score, neg_score, L, mask, neg_sample):
    new_mask = gen_k_mask(mask,neg_sample)
    cat = torch.concatenate((pos_score[mask],neg_score[mask]),dim = 0)
    cat = cat.sort(0,True).values
    sum = 0
    cat = cat.reshape(-1).detach().cpu().numpy()
    pos_score = pos_score.reshape(-1).detach().cpu().numpy()
    for i in range(L):
        if cat[i] in pos_score:
            sum = sum + 1
    precision = sum / L
    return precision

def evaluate(model, graph, negative_graph, node_features, valid_mask, neg_sample, remove_idx, name, L, R):
    model.eval()
    with torch.no_grad():
        pos_score, neg_score, h = model(graph, negative_graph, node_features, graph.all_edges())
        new_valid_mask = gen_k_mask(valid_mask, neg_sample)
        loss = compute_loss(pos_score[valid_mask], neg_score[new_valid_mask])
        acc = compute_acc(pos_score[valid_mask], neg_score[new_valid_mask], neg_sample)
        # 这里注释过
        #precision = compute_precision(pos_score, neg_score, torch.sum(valid_mask), valid_mask, neg_sample)
        if name=='test':
            hit1 = Hit1(L, R, pos_score, valid_mask, h)
        else:
            hit1 = -1
    return loss,acc,0.5,hit1

def generate_mask(num,train_proportion):
    ntrain_mask = torch.zeros(num, dtype=torch.bool).bernoulli(train_proportion)
    print("train_mask:{}".format(torch.sum(ntrain_mask)))
    not_ntrain_mask = [not x for x in ntrain_mask]
    nvalid_mask = torch.zeros(num, dtype=torch.bool)
    ntest_mask = torch.zeros(num, dtype=torch.bool)
    pos_index = []
    for i in range(len(not_ntrain_mask)):
        if not_ntrain_mask[i] == True:
            pos_index.append(i)
    nvalid_mask[pos_index[:int(len(pos_index) / 2)]] = True
    ntest_mask[pos_index[int(len(pos_index)/2):]] = True
    print("valid_mask:{}".format(torch.sum(nvalid_mask)))
    print("test_mask:{}".format(torch.sum(ntest_mask)))
    # ntrain_mask, nvalid_mask = ntrain_mask.numpy(), nvalid_mask.numpy()
    # need_remove = []
    # for i in range(len(ntest_mask)):
    #     if ntest_mask[i] == True:
    #         need_remove.append(i)
    # ntrain_mask = np.delete(ntrain_mask, need_remove)
    # nvalid_mask = np.delete(nvalid_mask, need_remove)

    return ntrain_mask, nvalid_mask, ntest_mask

def rebuild(pos_score, neg_score, remove_idx):
    pos_score = pos_score.detach().numpy()
    neg_score = neg_score.detach().numpy()
    for i in range(len(remove_idx)):
        pos_score = np.insert(pos_score,remove_idx[i],-1)
        neg_score = np.insert(neg_score,remove_idx[i],-1)
    return torch.tensor(pos_score).reshape(-1,1), torch.tensor(neg_score).reshape(-1,1)

def gen_k_mask(mask, neg_sample):
    new_mask = torch.zeros(len(mask) * neg_sample, dtype=torch.bool)
    for i in range(len(mask)):
        if mask[i] == True:
            new_mask[i * neg_sample:i * neg_sample + neg_sample] = True
    return new_mask

def Hit1(L,R,pos_score,mask, h):
    L = list(L)
    myset = set(L)
    Rset = set(R)
    dic = {}
    num = 0
    for item in myset:
        dic[item] = R[num:L.count(item)+num]
        num = num + L.count(item)
    # index = torch.argsort(pos_score,0,descending=True)
    w_h = h[:len(myset)]
    t_h = h[len(myset):]
    shot = 0
    for i in range(len(myset)):
        sim = torch.Tensor(len(Rset))
        for j in range(len(Rset)):
            sim[j] = w_h[i]@t_h[j]
        sorted, indices = torch.sort(sim,descending=True)
        indices = indices[:len(dic[i])]
        for j in range(len(dic[i])):
            if dic[i][j] in indices:
                shot = shot + 1
    hit1 = shot / len(R)
    return hit1
