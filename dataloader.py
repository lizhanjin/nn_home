import pandas as pd
import torch
from dgl.data import DGLDataset
import os, sys
from collections import Counter
from functools import reduce
from extract_features import Feature
import dgl
import numpy as np
import logging
from deepwalk import deepwalk
from utils import generate_mask, check_data
import os

logging.getLogger().setLevel(logging.INFO)

# 建立检测异常图节点的模块
def check_anomaly():
    pass
class Homogeneous(DGLDataset):
    """
    Parameters
    ----------
    url : str
        下载原始数据集的url。
    raw_dir : str
        指定下载数据的存储目录或已下载数据的存储目录。默认: ~/.dgl/
    save_dir : str
        处理完成的数据集的保存目录。默认：raw_dir指定的值
    force_reload : bool
        是否重新导入数据集。默认：False
    verbose : bool
        是否打印进度信息。
    reverse: bool
        是否添加反向边。默认：True
    transform: callable, optional
        A transform that takes in a :class:`~dgl.DGLGraph` object and returns
        a transformed version. The :class:`~dgl.DGLGraph` object will be
        transformed before every access.
    """

    def __init__(self,
                 deepwalk_,
                 feat_dim,
                 lr,
                 dataset,
                 e_dim,  # 边缘特征维度
                 walk_length, # deep walk 行走长度
                 window_size, # deep walk 窗口尺寸
                 batch_size,
                 n_epoch,
                 dw_feat_dim,
                 train_proportion,
                 mix_proportion,
                 device,
                 reverse=True,
                 raw_dir=None,
                 force_reload=False,
                 verbose=True,
                 transform=None,
                 ):

        self.reverse = reverse
        self.deepwalk_ = deepwalk_
        self.feat_dim = feat_dim
        self.lr = lr
        self.dataset = dataset
        self.e_dim = e_dim
        self.walk_length = walk_length
        self.window_size = window_size
        self.batch_size = batch_size
        self.n_epoch = n_epoch
        self.train_proportion = train_proportion
        self.dw_feat_dim = dw_feat_dim
        self.mix_proportion = mix_proportion
        self.device = device
        url = " "
        super(Homogeneous, self).__init__(dataset,
                                          url=url,
                                          raw_dir=raw_dir,
                                          force_reload=force_reload,
                                          verbose=verbose,
                                          transform=transform)

    def download(self):
        # 将原始数据下载到本地磁盘
        pass

    def process(self):
        # 将原始数据处理为图、标签和数据集划分的掩码
        logging.basicConfig(level=logging.INFO)
        logger = logging.getLogger(__name__)

        logger.info("Reading dataset {}...".format(self.dataset))
        source = Feature(pd.read_csv("./dataset/{}.csv".format(self.dataset)), feat_dim=self.feat_dim, e_dim=self.e_dim)
        logger.info("Generating features...")
        nodepair, workerfeats_a, workerfeats_t, taskfeats_a, taskfeats_t, workerfeats, taskfeats, edgefeats_a, edgefeats_t, self.num_tsk, self.num_wkr \
            = source.pair, source.workerFeature1, source.workerFeature2, source.taskFeature1, source.taskFeature2, \
            source.workerFeature, source.taskFeature, source.edgeFeature_answer, source.edgeFeature_time, len(
            source.taskSet), len(source.workerSet)   # num_tsk num_wkr 任务集 工人集
        L = nodepair[0]
        R = tuple([i + max(L) + 1 for i in list(nodepair[1])])
        homogeneous_graph = dgl.graph((L, R))
        print(homogeneous_graph)
        if self.reverse:
            homogeneous_graph = dgl.to_bidirected(homogeneous_graph)
        workerfeats_a = check_data(workerfeats_a)
        taskfeats_a = check_data(taskfeats_a)
        workerfeats_t = check_data(workerfeats_t)
        taskfeats_t = check_data(taskfeats_t)
        workerfeats = check_data(workerfeats)
        taskfeats = check_data(taskfeats)
        homogeneous_graph.ndata['a_feat'] = torch.Tensor(np.concatenate((workerfeats_a, taskfeats_a)))
        homogeneous_graph.ndata['t_feat'] = torch.Tensor(np.concatenate((workerfeats_t, taskfeats_t)))
        homogeneous_graph.ndata['feat'] = torch.Tensor(np.concatenate((workerfeats, taskfeats)))
        homogeneous_graph.edata['a_feat'] = torch.Tensor(edgefeats_a).repeat(2, 1)
        homogeneous_graph.edata['t_feat'] = torch.Tensor(edgefeats_t).repeat(2, 1)
        homogeneous_graph = homogeneous_graph.to(device=self.device)
        if self.deepwalk_:
            logger.info("DeepWalk running...")
            feats = deepwalk(homogeneous_graph, self.dw_feat_dim, self.batch_size, self.n_epoch, self.lr,
                             self.walk_length, self.window_size, self.device)
            homogeneous_graph.ndata['dw_feat'] = feats
            homogeneous_graph.ndata['mix_feat'] = (homogeneous_graph.ndata['a_feat'] + homogeneous_graph.ndata[
                't_feat']) * self.train_proportion + homogeneous_graph.ndata['dw_feat']
        print("For all nodes:")
        ntrain_mask, nvalid_mask, ntest_mask = generate_mask(self.num_wkr + self.num_tsk, self.train_proportion)
        print("For all edges:")
        etrain_mask, evalid_mask, etest_mask = generate_mask(len(edgefeats_a) * 2, self.train_proportion)

        homogeneous_graph.ndata['train_mask'] = ntrain_mask.to(self.device)
        homogeneous_graph.ndata['valid_mask'] = nvalid_mask.to(self.device)
        homogeneous_graph.ndata['test_mask'] = ntest_mask.to(self.device)

        homogeneous_graph.edata['train_mask'] = etrain_mask.to(self.device)
        homogeneous_graph.edata['valid_mask'] = evalid_mask.to(self.device)
        homogeneous_graph.edata['test_mask'] = etest_mask.to(self.device)
        self.L = L
        self.R = R

        if self.verbose:
            print(homogeneous_graph)
        self._g = homogeneous_graph

    def __getitem__(self, idx):
        # 通过idx得到与之对应的一个样本
        assert idx == 0, "这个数据集只有一个图"
        return self._g

    def __len__(self):
        # 数据样本的数量
        return 1

    def save(self):
        # 将处理后的数据保存至 `self.save_path`
        pass

    def load(self):
        # 从 `self.save_path` 导入处理后的数据
        pass

    def has_cache(self):
        # 检查在 `self.save_path` 中是否存有处理后的数据
        pass
