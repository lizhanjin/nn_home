# nn_home — 基于图神经网络的众包质量评估系统

## 项目概述

本项目是一个面向**众包（Crowdsourcing）场景**的工人-任务质量评估与链接预测系统。

在众包平台中，大量工人（Worker）被分配各种标注任务（Task），工人的答案质量参差不齐。本项目将整个众包过程建模为一个**二部图（Bipartite Graph）**，其中工人节点和任务节点通过"回答"关系相连，利用图神经网络对节点进行表示学习，最终实现：

- **链接预测（Link Prediction）**：预测工人与任务之间是否存在高质量的匹配关系
- **工人质量评估**：通过嵌入学习捕捉工人的答题准确率和作答时间等行为特征
- **Hit@1 指标评估**：衡量模型为工人推荐的第一个任务是否命中真实标注任务

---

## 架构优化记录

### 优化1：GraphConv → GATConv（图注意力网络）— `GCAs.py`

| | 原实现 | 优化后 |
|---|---|---|
| **模块** | `CRD`（ImprovGCN 编码器） | `CRD`（ImprovGCN 编码器） |
| **算子** | `GraphConv`（普通图卷积） | `GATConv`（图注意力网络，4头） |
| **聚合方式** | 对所有邻居均匀平均 | 通过注意力权重自适应加权聚合 |

**动机**：普通图卷积（GCN）对所有邻居赋予相同权重，无法区分"高质量工人-任务"关系与"低质量工人-任务"关系。图注意力网络（GAT）通过可学习的注意力系数为不同邻居赋予不同权重，在工人-任务二部图中能够更准确地识别重要邻居，提升节点表示质量。

```python
# 原实现
self.conv = GraphConv(in_feats, out_feats)

# 优化后：4头注意力，每头维度=out_feats//4，拼接后维度不变
self.conv = GATConv(in_feats, out_feats // num_heads, num_heads=num_heads,
                    allow_zero_in_degree=True)
# forward中: x = self.conv(g, x).flatten(1)  # (N, num_heads, D/h) → (N, D)
```

### 优化2：DotProductPredictor → MLPPredictor — `model.py`

| | 原实现 | 优化后 |
|---|---|---|
| **类名** | `DotProductPredictor` | `MLPPredictor` |
| **计算方式** | `h_src · h_dst`（标量点积） | `[h_src ∥ h_dst] → Linear → ReLU → Linear → score` |
| **可学习参数** | 0 | `Linear(2D, D)` + `Linear(D, 1)` |

**动机**：点积只能捕捉嵌入空间中的线性相似性，无法建模工人与任务之间的复杂非线性匹配关系。MLP 将源节点和目标节点特征**拼接**后通过两层全连接网络，可以学习更丰富的边级别交互特征，显著提升链接预测能力。

```python
# 原实现（无可学习参数）
graph.apply_edges(fn.u_dot_v('h', 'h', 'score'))

# 优化后（可学习 MLP）
graph.apply_edges(lambda edges: {'score': W2(
    F.relu(W1(torch.cat([edges.src['h'], edges.dst['h']], dim=1)))
).squeeze(1)})
```

### 优化3：修复注意力机制 — `model.py`

| | 原实现 | 优化后 |
|---|---|---|
| **注意力类** | `middle_layer`（包装 `attention_single_head`） | `self_attention_single_head` |
| **输出** | 注意力权重矩阵 `w`（N×N，从未被使用） | 值加权后的增强节点特征（N×feat_dim） |
| **与主干融合** | ❌ 权重 `w` 在预测器中被注释掉 | ✅ 残差连接：`h = h + attention(h)` |

**动机**：原代码中 `middle_layer` 计算了 Q·K^T 注意力权重矩阵 `w`，但后续代码中对 `w` 的使用全部被注释掉——注意力计算的结果从未参与模型预测，属于无效计算。`self_attention_single_head` 实现了完整的 Q·K·V 自注意力，对工人/任务子集分别计算并通过残差连接融入主干，使注意力机制真正发挥作用。

```python
# 原实现（w 从未被使用）
w = self.attention(h).squeeze(1)   # middle_layer → (N, N) 权重矩阵，废弃

# 优化后（残差自注意力）
h = h + self.attention(h)           # self_attention_single_head → (N, feat_dim)，真正用上
```

### 优化4：GRU → TransformerEncoder（全局节点交互）— `model.py`

#### 问题分析：GRU 在本项目中**不适用**

| 维度 | GRU（原实现） | 分析 |
|---|---|---|
| **输入** | 节点嵌入矩阵 `h`，形状 `(N, feat_dim)`，N = 工人数 + 任务数 | N 个节点按 ID 排序拼成"序列" |
| **序列假设** | 节点 i+1 的输出依赖节点 i 的隐状态 | 工人/任务节点间**无时序关系**，排序完全任意 |
| **方向性** | 双向（forward 正序 + backward 倒序） | 双向只是部分减弱了顺序偏差，但根本问题依然存在 |
| **特征混合** | 每个节点"看到"了序列中前/后节点的信息 | 影响来自**任意相邻节点**，不是真正的图邻居 |

**根本问题**：节点集合是一个**无序集合（unordered set）**，不是序列。将其当作序列输入 GRU，会引入以下错误归纳偏置：
- 工人 j 的表示受工人 j-1 影响，纯粹因为它们碰巧在排列顺序上相邻
- 这种依赖关系与众包图的实际结构毫无关联
- 批量大小实际为 1（整个节点集作为一条序列），计算低效

#### 解决方案：`nn.TransformerEncoder`

| | GRU（原实现） | TransformerEncoder（优化后） |
|---|---|---|
| **输入类型** | 序列（有序） | 集合（无序）✓ |
| **置换等变性** | ❌ 输出依赖排列顺序 | ✅ 任意置换节点，输出等变 |
| **交互建模** | 节点 i 只与邻近节点交互 | 所有节点对之间**直接**多头注意力 |
| **输出维度** | `feat_dim * 2`（双向拼接） | `feat_dim`（保持不变）|
| **参数量** | 约 3 × feat_dim² | 约 8 × feat_dim²（4头，ffn=4×feat_dim） |

```python
# 原实现（不适用于无序节点集合）
self.gru = nn.GRU(feat_dim, feat_dim, gru_layer, bidirectional=True)
# forward: output, hn = self.gru(h)   # h: (N, D) 被误当作序列

# 优化后（置换等变，正确处理无序集合）
_enc_layer = nn.TransformerEncoderLayer(
    d_model=feat_dim, nhead=4,           # 128 / 4 = 32 维/头
    dim_feedforward=feat_dim * 4,        # 512 维前馈网络
    dropout=0.1, batch_first=True)
self.transformer = nn.TransformerEncoder(_enc_layer, num_layers=gru_layer)
# forward: output = self.transformer(h.unsqueeze(0)).squeeze(0)
#          # (N, D) → (1, N, D) → encoder → (N, D)
```

**附带影响**：Transformer 输出维度为 `feat_dim`（而非 GRU 的 `feat_dim*2`），因此 `MLPPredictor` 的输入维度从 `feat_dim*2` 同步调整为 `feat_dim`，MLPPredictor 内部 `W1: (2D, D)` 结构不变（D = feat_dim）。

> **`--gru_layer` 超参数得以复用**：作为 Transformer 编码器的层数（`num_layers`），默认值 1 不需要修改。

---



```
nn_home/
├── train.py             # 训练入口，负责数据加载、模型训练与评估
├── model.py             # 整体模型定义（组合各子模块）
├── layers.py            # 核心神经网络层：MPNN、注意力机制
├── GCAs.py              # 图注意力自编码器（Graph Attention Autoencoder）
├── deepwalk.py          # DeepWalk 图嵌入模块
├── dataloader.py        # 数据集加载与图构建
├── extract_features.py  # 原始特征提取（工人、任务、边特征）
└── utils.py             # 工具函数（损失、精度计算、负采样等）
```

---

## 系统架构

整体流程如下：

```
CSV数据集
    │
    ▼
extract_features.py  ──→  工人节点特征、任务节点特征、边特征
    │
    ▼
dataloader.py         ──→  构建 DGL 同构图（Homogeneous Graph），划分训练/验证/测试集
    │
    ├── deepwalk.py   ──→  （可选）DeepWalk 生成结构性节点嵌入
    │
    ▼
model.py
    ├── GCAs.py       ──→  ImprovGCN 图注意力自编码器（GATConv），增强节点特征表示
    ├── layers.py
    │   ├── MPNN      ──→  消息传递神经网络，分别聚合工人/任务邻居信息
    │   └── self_attention_single_head  ──→  真值加权自注意力，残差融合节点特征
    ├── TransformerEncoder  ──→  全局节点交互（置换等变，替换双向GRU）
    └── MLPPredictor  ──→  MLP边预测器（拼接+双层线性层），用于链接预测打分
    │
    ▼
train.py              ──→  负采样 + Margin 损失训练，保存最优模型，输出指标
```

---

## 各模块详细说明

### 1. `extract_features.py` — 原始特征提取

**类 `Feature`**

从 CSV 数据集中读取众包数据，提取工人节点、任务节点和边的特征向量。

| 属性 | 含义 |
|---|---|
| `workerSet` | 去重后的工人集合（保持原始顺序） |
| `taskSet` | 去重后的任务集合（保持原始顺序） |
| `pair` | 工人-任务节点对 `(pairL, pairR)`，用于构建图边 |
| `workerFeature1` | 工人特征向量（标签投票维度）= 工人答题准确率 |
| `workerFeature2` | 工人特征向量（时间维度）= 作答时间性能 |
| `taskFeature1` | 任务特征（标签难度）= `1 - 正确率` |
| `taskFeature2` | 任务特征（时间难度）= 相对完成时间 |
| `workerFeature` | 合并后的工人特征向量（二者之和，归一化） |
| `taskFeature` | 合并后的任务特征向量（归一化） |
| `edgeFeature_answer` | 边特征：工人的具体作答标签 |
| `edgeFeature_time` | 边特征：工人完成任务所用时间 |

**CSV 数据集格式**（必需字段）：

| 字段 | 含义 |
|---|---|
| `workerid` | 工人唯一标识 |
| `taskid` | 任务唯一标识 |
| `workerlabel` | 工人给出的标签答案 |
| `goldlabel` | 任务的正确答案（ground truth） |
| `time` | 工人完成该任务所用时间 |

所有特征均通过 `MinMaxScaler` 归一化，并被扩展为 `feat_dim` 维向量（每维复制初始值），确保输入维度统一。

---

### 2. `dataloader.py` — 数据集加载与图构建

**类 `Homogeneous`**（继承自 `dgl.data.DGLDataset`）

负责将提取的特征组装成 DGL 图对象，并划分训练/验证/测试集掩码。

**关键过程**：
1. 调用 `Feature` 提取节点和边特征
2. 使用 `dgl.graph((L, R))` 构建有向图（L 为工人节点索引，R 为任务节点索引偏移后的结果）
3. 调用 `dgl.to_bidirected()` 添加反向边，使图变为无向图（`reverse=True`）
4. 将各类特征存入图的 `ndata`（节点数据）和 `edata`（边数据）
5. （可选）运行 `deepwalk` 生成结构性特征，与原始特征线性混合
6. 使用 `generate_mask` 划分边级别和节点级别的训练/验证/测试掩码

**图节点数据（`ndata`）**：

| 键 | 含义 |
|---|---|
| `a_feat` | 基于答案的节点特征（用于 GCN 输入） |
| `t_feat` | 基于时间的节点特征 |
| `feat` | 合并节点特征 |
| `dw_feat` | DeepWalk 生成的结构性特征（可选） |
| `mix_feat` | 混合特征 = `(a_feat + t_feat) * train_proportion + dw_feat` |
| `train_mask` / `valid_mask` / `test_mask` | 节点级划分掩码 |

**图边数据（`edata`）**：

| 键 | 含义 |
|---|---|
| `a_feat` | 边的答案特征 |
| `t_feat` | 边的时间特征（消息传递时使用） |
| `train_mask` / `valid_mask` / `test_mask` | 边级划分掩码 |

---

### 3. `deepwalk.py` — DeepWalk 图嵌入

使用 DGL 内置的 `DeepWalk` 模型，通过**随机游走 + Skip-gram** 学习节点的结构性嵌入表示。

**函数 `deepwalk(g, dw_feat_dim, ...)`**

| 参数 | 说明 |
|---|---|
| `g` | DGL 图对象 |
| `dw_feat_dim` | 嵌入向量维度（默认 128） |
| `walk_length` | 每次随机游走的步数（默认 50） |
| `window_size` | Skip-gram 的上下文窗口大小（默认 2） |
| `batch_size` | 每批处理的节点数（默认 64） |
| `num_epochs` | 训练轮数（默认 50） |
| `lr` | 学习率（默认 0.001） |

输出：`shape = (num_nodes, dw_feat_dim)` 的节点嵌入矩阵（已从计算图中 detach）。

---

### 4. `GCAs.py` — 图注意力自编码器

本模块实现了用于**节点特征增强**的图注意力自编码器，称为 `ImprovGCN`。

#### 子模块

**`CRD`（编码器，已升级为 GATConv）**
- 4头 `GATConv` + flatten + ReLU 激活 + Dropout
- 将输入特征从 `in_feat` 维变换到 `n_hid` 维（`128 → 256`）
- 每个注意力头输出 `n_hid // 4 = 64` 维，拼接后恢复 256 维
- 相比 `GraphConv`，`GATConv` 通过可学习注意力权重自适应聚合邻居，能区分重要邻居

**`Decoder`**
- 一层 `GraphConv` + ReLU 激活
- 将隐层特征从 `n_hid` 维还原到 `n_out` 维（`256 → 128`）

**`ImprovGCN`（完整自编码器）**
- 编码：`CRD(in_feat=128, n_hid=256, drop_out=0., num_heads=4)`
- 解码：`Decoder(n_hid=256, n_out=128)`
- 前向传播：`x → GATConv(4头) → flatten → ReLU → GraphConv → ReLU → x_new`

在整体模型中，`ImprovGCN` 充当**特征预处理模块**，在 MPNN 之前对节点特征进行图感知的非线性变换，提升特征的表达能力。

> 注：还有一个更早的简单版本 `GCA`（编码器+解码器各一层 `GraphConv`），已不在主流程中使用。

---

### 5. `layers.py` — 核心神经网络层

#### 5.1 `MPNN` — 消息传递神经网络

实现了区分**工人节点**和**任务节点**的异构消息传递机制。

**初始化参数**（可学习权重，均使用 Xavier 初始化）：

| 参数 | 形状 | 用途 |
|---|---|---|
| `w1_wkr` / `w1_tsk` | `(feat_dim + e_dim, feat_dim)` = `(256, 128)` | 消息生成线性变换 |
| `w2_wkr` / `w2_tsk` | `(feat_dim, feat_dim)` = `(128, 128)` | 节点更新线性变换 |
| `w3_wkr` / `w3_tsk` | `(feat_dim * 2, 1)` = `(256, 1)` | 注意力权重计算 |

**工人节点消息传递**（`msg_func_wkr` + `red_func_wkr`）：
1. **消息生成**：将源节点特征 `h_j` 与边特征 `e_ij` 拼接后经线性变换 + Sigmoid
2. **注意力聚合**：对邻居消息 `M_j` 与当前节点 `h_i` 拼接计算 Softmax 注意力权重 `alpha`
3. **节点更新**：`h_i_new = sigmoid( (sum(M_j * alpha) + 0.5 * h_i) @ w2 + b2 )`

**任务节点消息传递**（`msg_func_tsk` + `red_func_tsk`）：
- 与工人类似, 但引入超参数 `c=0.6` 控制邻居信息与自身信息的混合比例
- `h_i_new = sigmoid( ((1-c) * sum(M_j * alpha) + c * h_i) @ w2 + b2 )`

消息传递使用 `g.pull()` 分别应用于工人节点子集和任务节点子集。

#### 5.2 `self_attention_single_head` — 分离式自注意力（当前主模型使用）

对工人子集和任务子集分别计算完整的 Q·K·V 自注意力，然后 concat 结果，返回与输入同形状的**增强节点特征**。

在主模型 `Model.forward` 中以**残差连接**方式融合：`h = h + self.attention(h)`

#### 5.3 `middle_layer` — 多头注意力层（已废弃，不再使用）

> ⚠️ 此模块已被 `self_attention_single_head` + 残差连接替代，保留仅供参考。

原来基于 `attention_single_head` 构建，只计算 Q·K^T 注意力权重矩阵（N×N），不乘 Value，输出的权重矩阵 `w` 在后续预测器中被注释掉从未使用，导致注意力计算无效。

---

### 6. `model.py` — 整体模型

**`MLPPredictor`**：对图的每条边，将源节点和目标节点的隐藏状态**拼接**后经两层 MLP 得到边得分。相比点积，MLP 可捕捉更丰富的非线性交互。

**`Model`**（`nn.Module`）：

组合所有子模块的主模型。

```
输入: 图 g, 负采样图 neg_g, 节点特征矩阵 x

x → ImprovGCN(gcae)              # 图注意力特征增强(GATConv): x shape → (N, feat_dim)
  → MPNN(sage)                    # 消息传递: h shape → (N, feat_dim)
  → BatchNorm1d                   # 批归一化
  → self_attention_single_head    # 残差自注意力: h = h + attention(h), shape → (N, feat_dim)
  → TransformerEncoder            # 全局节点交互(置换等变): output shape → (N, feat_dim)
  → MLPPredictor                  # MLP边预测器，在正图和负图上分别计算边得分
  → 返回 (pos_score, neg_score, output)
```

**TransformerEncoder 配置**：`d_model=feat_dim=128`, `nhead=4`（每头32维），`dim_feedforward=512`（4×feat_dim），`num_layers=gru_layer`（默认1层），置换等变，不引入节点排列顺序偏差。

**MLPPredictor 配置**：输入维度 `feat_dim=128`（Transformer输出），结构为 `Linear(2D, D) → ReLU → Linear(D, 1)`，其中 `D = feat_dim = 128`。

---

### 7. `utils.py` — 工具函数

| 函数 | 说明 |
|---|---|
| `construct_negative_graph(graph, k, ...)` | 为每条正边生成 k 条负边（工人→随机任务，任务→随机工人） |
| `check_data(data)` | 检测 NaN 特征，用随机值替换 |
| `compute_loss(pos_score, neg_score)` | Margin Ranking Loss：`mean(max(0, 1 - pos + neg))` |
| `compute_acc(pos_score, neg_score, k)` | 计算 AUC-like 准确率 |
| `compute_precision(pos_score, neg_score, L, ...)` | 计算精确率 |
| `evaluate(model, graph, ...)` | 在验证/测试集上评估，返回 `(loss, acc, 0.5, hit1)` |
| `generate_mask(num, train_proportion)` | 伯努利采样划分训练/验证/测试掩码（6:2:2） |
| `gen_k_mask(mask, neg_sample)` | 将原始掩码扩展 k 倍用于负样本对齐 |
| `Hit1(L, R, pos_score, mask, h)` | 计算 Hit@1：工人嵌入与所有任务嵌入点积，取最高分任务是否命中真实标注 |
| `rebuild(pos_score, neg_score, remove_idx)` | 恢复被移除的测试边（已在主流程中注释） |

---

### 8. `train.py` — 训练入口

**主流程 `main(args)`**：

1. 根据参数加载数据集，构建图
2. 初始化 `Model`，Adam 优化器 + StepLR 学习率调度
3. **训练循环**（最多 `n_epoch` 轮）：
   - 构建负采样图
   - 前向传播，计算正/负分
   - 计算 Margin Loss，反向传播更新参数
   - 早停：若连续 5 轮 loss 变化 < 0.01 则终止
   - 每 `eval_cycle` 轮在验证集上评估，保存最优模型
4. **最终测试**：在测试集上计算 loss、accuracy、Hit@1
5. 保存模型和日志

**命令行参数**：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--use_cuda` | True | 是否使用 GPU |
| `--dw` | True | 是否启用 DeepWalk 特征 |
| `--dataset` | MG | 数据集名称（对应 `./dataset/<name>.csv`） |
| `--feat_dim` | 128 | 节点特征维度 |
| `--hidden_features` | 128 | MPNN 隐层维度 |
| `--out_features` | 1 | 模型输出维度 |
| `--e_dim` | 128 | 边特征维度 |
| `--lr` | 0.001 | 学习率 |
| `--n_epoch` | 200 | 训练轮数 |
| `--neg_sample` | 4 | 每条正边对应的负边数量 |
| `--train_proportion` | 0.6 | 训练集比例 |
| `--walk_length` | 50 | DeepWalk 游走长度 |
| `--window_size` | 2 | DeepWalk 窗口大小 |
| `--dw_feat_dim` | 128 | DeepWalk 嵌入维度 |
| `--dw_n_epoch` | 50 | DeepWalk 训练轮数 |
| `--gru_layer` | 1 | GRU 层数 |
| `--gamma` | 0.1 | 学习率衰减因子 |
| `--step_size` | 100 | 学习率衰减步长（轮） |
| `--eval_cycle` | 10 | 验证周期（每隔多少轮评估一次） |
| `--mix_proportion` | 0.05 | DeepWalk 与原始特征混合比例 |

---

## 数据集格式

将数据集 CSV 文件放置于 `./dataset/<dataset_name>.csv`，文件需包含以下列：

| 列名 | 类型 | 说明 |
|---|---|---|
| `workerid` | str/int | 工人唯一标识 |
| `taskid` | str/int | 任务唯一标识 |
| `workerlabel` | int/float | 工人的标注答案 |
| `goldlabel` | int/float | 任务的正确答案 |
| `time` | float | 工人完成任务所用时间（秒） |

项目中支持的数据集名称（通过 `--dataset` 指定）：
- `MG`（默认）
- `WS`
- `2018_ratings`
- `activity_keyboard`
- `Reviews`
- `tomato`
- `wine`

---

## 运行方法

### 环境依赖

```bash
pip install torch dgl pandas numpy scikit-learn tqdm
```

### 快速开始

```bash
# 使用默认参数（MG 数据集，GPU）
python train.py

# 指定数据集，使用 CPU
python train.py --dataset WS --use_cuda False

# 自定义超参数
python train.py --dataset MG --feat_dim 64 --n_epoch 100 --neg_sample 2 --lr 0.0005
```

### 输出文件

| 路径 | 说明 |
|---|---|
| `./models/evaluate/<dataset>_e_model.pt` | 验证集上最优模型 |
| `./models/test/<dataset>_t_model.pt` | 测试后的模型 |
| `./models/<dataset>_mask.txt` | 训练/验证/测试掩码 |
| `./log/detail_log.txt` | 详细训练日志（时间、参数、结果） |
| `./models/detail_log.txt` | 早停日志 |

运行前请确保目录存在：
```bash
mkdir -p models/evaluate models/test log
```

---

## 评估指标

| 指标 | 说明 |
|---|---|
| **Loss** | Margin Ranking Loss（越低越好） |
| **Accuracy** | AUC-like 指标，衡量正边得分高于负边得分的比例 |
| **Hit@1** | 对每个工人，将其嵌入与所有任务嵌入做点积排序，命中真实任务的比例（越高越好） |

---

## 模型设计要点

1. **异构消息传递**：工人节点和任务节点使用不同的参数集进行消息传递，避免同质化影响
2. **特征融合**：通过 DeepWalk 获取图结构信息, 与原始统计特征融合，同时利用 ImprovGCN 进行非线性特征增强
3. **全局节点交互建模**：TransformerEncoder（置换等变）对所有节点建模全局成对交互，不引入节点排列顺序偏差
4. **负采样策略**：保证负样本的"异构性"——工人节点的负边只连接任务节点，反之亦然，避免无效负样本
5. **早停机制**：连续 5 轮 loss 变化量 < 0.01 时提前终止，防止过拟合
