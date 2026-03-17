import pandas as pd
import numpy as np
from collections import Counter
from functools import reduce
from sklearn import preprocessing


class Feature():  # 特征提取类，提取数据集的特征作为图的输入;
    """
    Parameters
    ----------
    self.data: DataFrame
        整个数据集对象，包含所有数据
    self.workerSet: List
        工人集合，元素唯一，按数据集顺序排列
    self.taskSet: List
        任务集合，元素唯一，按数据集顺序排列
    self.workerList: List
        所有的工人，按数据集顺序排列
    self.taskList: List
        所有的任务，按数据集顺序排列

    self.pair: tuple
        worker-task节点对

    self.taskAvgTime: Dictionary
        任务平均花费的时间，{ key1:value1,key2:value2,... }

    self.workerFeature1: List
        工人的特征向量，标签投票结果
    self.workerFeature2: List
        工人的特征向量，时间投票结果
    self.taskFeature1: List
        任务的特征向量，标签投票结果
    self.taskFeature2: List
        任务的特征向量，时间投票结果
    self.taskFeature: List
        合并后的任务的特征向量
    self.workerFeature: List
        合并后的工人的特征向量

    self.edgeFeature_answer: List
        边特征向量，关系(worker-answer-task)
    self.edgeFeature_time: List
        边特征向量，关系(worker-time-task)

    self.feat_dim: int
        扩展向量的维度大小
    """

    def __init__(self, data, feat_dim, e_dim):
        self.data = data
        self.workerSet = self.filter_repeat_elements(list(self.data["workerid"]))
        self.taskSet = self.filter_repeat_elements(list(self.data["taskid"]))
        self.workerList = list(self.data["workerid"])
        self.taskList = list(self.data["taskid"])

        self.pair = ()

        self.taskAvgTime = {}

        self.workerFeature1 = []
        self.workerFeature2 = []
        self.taskFeature1 = []
        self.taskFeature2 = []
        self.workerFeature = []
        self.taskFeature = []

        self.edgeFeature_answer = []
        self.edgeFeature_time = []

        self.feat_dim = feat_dim
        self.e_dim = e_dim

        self.getNodePair()
        self.getEdgeFeature()
        self.get_mv_result()
        self.getFeatures()

    def getFeatures(self):
        # 根据投票结果等属性生成节点、边的特征向量
        min_max_scaler = preprocessing.MinMaxScaler()
        self.taskFeature = np.zeros((len(self.taskSet), self.feat_dim))
        self.workerFeature = np.zeros((len(self.workerSet), self.feat_dim))
        self.edgeFeature_time = np.zeros((len(self.data), self.feat_dim))
        self.edgeFeature_answer = np.zeros((len(self.data), self.feat_dim))
        tf1 = tf2 = np.zeros((len(self.taskSet), self.feat_dim))
        wf1 = wf2 = np.zeros((len(self.workerSet), self.feat_dim))

        for i in range(len(self.data)):
            self.edgeFeature_time[i, 0] = self.EdgeFeature['time'][i]
            self.edgeFeature_answer[i, 0] = self.EdgeFeature['answer'][i]
        for i in range(len(self.taskSet)):
            self.taskFeature[i, 0] = self.taskFeature1[i] + self.taskFeature2[i]
            tf1[i, 0] = self.taskFeature1[i]
            tf2[i, 0] = self.taskFeature2[i]
        for i in range(len(self.workerSet)):
            self.workerFeature[i, 0] = self.workerFeature1[i] + self.workerFeature2[i]
            wf1[i, 0] = self.workerFeature1[i]
            wf2[i, 0] = self.workerFeature2[i]

        self.taskFeature = min_max_scaler.fit_transform(self.taskFeature)
        self.workerFeature = min_max_scaler.fit_transform(self.workerFeature)
        self.edgeFeature_time = min_max_scaler.fit_transform(self.edgeFeature_time)
        self.edgeFeature_answer = min_max_scaler.fit_transform(self.edgeFeature_answer)

        self.workerFeature1 = wf1
        self.workerFeature2 = wf2
        self.taskFeature1 = tf1
        self.taskFeature2 = tf2
        self.workerFeature1 = min_max_scaler.fit_transform(self.workerFeature1)
        self.workerFeature2 = min_max_scaler.fit_transform(self.workerFeature2)
        self.taskFeature1 = min_max_scaler.fit_transform(self.taskFeature1)
        self.taskFeature2 = min_max_scaler.fit_transform(self.taskFeature2)

        for i in range(1, self.feat_dim):
            self.taskFeature[:, i] = self.taskFeature[:, 0]
            self.workerFeature[:, i] = self.workerFeature[:, 0]
            self.workerFeature1[:, i] = self.workerFeature1[:, 0]
            self.workerFeature2[:, i] = self.workerFeature2[:, 0]
            self.taskFeature1[:, i] = self.taskFeature1[:, 0]
            self.taskFeature2[:, i] = self.taskFeature2[:, 0]
        for i in range(1,self.e_dim):
            self.edgeFeature_time[:, i] = self.edgeFeature_time[:, 0]
            self.edgeFeature_answer[:, i] = self.edgeFeature_answer[:, 0]

    def filter_repeat_elements(self, L):
        # 过滤列表重复元素并保持原有顺序
        func = lambda L, i: L if i in L else L + [i]
        T = reduce(func, [[], ] + L)
        return T

    def getNodePair(self):
        # 获取节点对，包含worker-task节点对及worker-worker、task-task节点对
        pairL, pairR = [], []
        for i in range(len(self.workerList)):
            pairL.append(self.workerSet.index(self.workerList[i]))
            pairR.append(self.taskSet.index(self.taskList[i]))
        self.pair = (np.array(pairL), np.array(pairR))

    def getEdgeFeature(self):
        # 从数据集中获取边特征
        self.EdgeFeature = {"time": list(self.data["time"]),
                            "answer": list(self.data["workerlabel"])}

    # def getlabel(self):
    #     task_labels = [self.data[self.data['taskid'] == x].iloc[0]['goldlabel'] for x in self.taskSet]

    def get_mv_result(self):
        # 利用投票机制获取特征
        for i in range(len(self.taskSet)):
            _worker = self.data[self.data['taskid'] == self.taskSet[i]]
            self.taskAvgTime[self.taskSet[i]] = np.sum(_worker['time']) / len(_worker) #执行任务i所有工人所用的时间/工人数，得出完成任务i所需的平均时间
            self.taskFeature1.append(1 - np.sum(_worker['workerlabel'] == _worker['goldlabel']) / len(_worker))
            self.taskFeature2.append(np.sum(_worker['time']) / (np.sum(self.data['time']) / len(self.taskSet)))

        for i in range(len(self.workerSet)):
            _task = self.data[self.data['workerid'] == self.workerSet[i]]
            self.workerFeature1.append(np.sum(_task['workerlabel'] == _task['goldlabel']) / len(_task))
            self.workerFeature2.append(1 - np.sum(_task['time']) / np.sum([self.taskAvgTime[x] for x in _task['taskid']]))
