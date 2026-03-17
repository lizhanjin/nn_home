import os
import torch
import dgl
from dgl.data import CoraGraphDataset
from dgl.nn.pytorch import DeepWalk
from torch.optim import SparseAdam
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression


def deepwalk(g, dw_feat_dim, batch_size=64, num_epochs=5, lr=0.01, walk_length=40, walk_size=5, device='cpu'):
    model = DeepWalk(g, emb_dim=dw_feat_dim, walk_length=walk_length, window_size=walk_size, neg_weight=1, negative_size=1, fast_neg=True,
                     sparse=True) # g : homogeneous_graph
    model = model.to(device)
    dataloader = DataLoader(torch.arange(g.num_nodes()), batch_size=batch_size,
                            shuffle=True, collate_fn=model.sample)
    optimizer = SparseAdam(model.parameters(), lr=lr)
    num_epochs = num_epochs
    for epoch in range(num_epochs):
        for batch_walk in dataloader:
            batch_walk = batch_walk.to(device)
            loss = model(batch_walk)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    X = model.node_embed.weight.detach()  #detach 用于将张量从计算图中分离出来，使其不再参与反向传播的计算，即将其梯度信息置零
    return X
