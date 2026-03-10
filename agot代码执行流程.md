---
## 总体架构

本代码实现了**注意力引导最优传输的异构个性化联邦学习**，核心思想：通过统一结构的「代理特征提取器 Proxy」作为桥梁，在不同网络架构的客户端组之间传递知识。

---

## 执行流程

### 阶段0：一次性初始化（循环外，只执行一次）

| 步骤    | 操作                                                        |
|:----- |:--------------------------------------------------------- |
| 数据划分  | `BaseNodes` 按 Dirichlet 分布为 `num_nodes` 个客户端划分 Non-IID 数据 |
| 模型分配  | `client_model_map[i] = model_names[i % len(model_names)]` |
| 网络实例  | 为每种模型结构创建一个 `nn.Module`（`nets` 字典）                        |
| 参数初始化 | `PMs[i] = deepcopy(nets[m_name].state_dict())`，全局只做一次     |
| 分层键值  | `weight_keys_dict[i] = nets[m_name].weight_keys`，全局只做一次   |

---

### 外层循环：每轮 FL 迭代（共 `num_rounds` 轮）

#### Step 1 — 余弦退火学习率 + 本地训练 [`train()`]，使用更新后的FE

- 学习率按**外层轮次**衰减：$lr_t = lr_{min} + \frac{1}{2}(lr - lr_{min})(1 + \cos\frac{\pi \cdot \text{fl\_round}}{\text{num\_rounds}})$
- 随机采样参与节点（比例 `fraction`）
- 每个被选中客户端：加载 `PMs[node_id]` → SGD 训练 `epochs` 轮 → 保存回 `PMs`
- 评估所有节点，返回 `PM_acc`

#### Step 2 — 异构分层聚合 [`split_and_aggregate_hetero_models()`]

- 按参数键名自动识别模型类型并分组
- 聚合阈值：ResNet18=3, DenseNet121=5, CNN_1=2
- 组内只聚合前 `threshold` 层 FE（特征提取层），**保留分类头不聚合**
- 按数据量加权 FedAvg，选出每组数据最大的 **Leader**

#### Step 3 — 计算响应矩阵

- Leader 数据过聚合后的 FE（截断到 `split_threshold` 层）+ GAP → $f_s \in \mathbb{R}^{N \times C_s}$
- 同一数据过 `ProxyFeatureExtractor` + GAP → $f_t \in \mathbb{R}^{N \times C_t}$

#### Step 4 — FFU 注意力模块 → OT 先验 A

- `FFUAttentionModule`：共享投影 $W_e$ 将响应映射到统一嵌入空间
- $Q = W_q \tilde{f}^s$，$K = W_k \tilde{f}^t$
- $A = \text{softmax}(QK^\top / \sqrt{d'})_{global}$ → 联合概率分布

#### Step 5 — Sinkhorn-KL 最优传输 → 知识转移矩阵 P

$$
P^* = \arg\min_{P \in \Pi(\mu,\nu)} \langle C, P \rangle + \lambda \mathrm{KL}(P \| A)
$$

- 代价矩阵 $C_{i,j} = \|\tilde{f}_i^s - \tilde{f}_j^t\|_2^2$
- 修正代价 $C' = C_{norm} - \lambda \log A$，Sinkhorn 迭代求解

#### Step 6 — 正向 OT 对齐训练（聚合FE → Proxy）

- **冻结** 聚合 FE | **训练** ProxyNet + FeatureMapper
- $L_{align} = \mathbb{E}_x \sum_j \|\hat{f}_j^t - \sum_i P^*_{i,j} f_i^s\|_2^2$
- 10 epochs，Adam，梯度裁剪 max_norm=10

#### Step 7 — 服务器聚合 Proxy（FedAvg）

- 各组的 ProxyFeatureExtractor 结构统一 → 按数据量加权聚合 → `global_proxy`

#### Step 8 — Proxy 分发

- `global_proxy` 参数下发给各 Leader

#### Step 9 — 反向知识转移（Global Proxy → 组内 FE）

- **冻结** Global Proxy | **训练** 组内聚合 FE + `reverse_mapper`
- 反向 OT 矩阵：$P_{rev} = P^\top_{row\text{-}normalized}$
- $L_{rev} = 0.5 \cdot L_{direct} + 0.5 \cdot L_{OT}$
- 10 epochs，Adam，梯度裁剪 max_norm=5

#### Step 10 — 自适应 EMA 分发更新后的 FE

$$
\theta_{new} = (1 - acc)  \cdot \theta_{updated} +  acc\cdot \theta_{original}
$$

精度高 → 保留更多原始知识，精度低 → 接收更多更新

---

## 模型结构

### 1. ResNet18（CIFAR 优化版）

```
Conv2d(3→64, 3×3, s=1) + BN + ReLU     → 32×32×64
Layer1: 2× BasicBlock(64→64)            → 32×32×64
Layer2: 2× BasicBlock(64→128, s=2)      → 16×16×128
Layer3: 2× BasicBlock(128→256, s=2)     → 8×8×256
Layer4: 2× BasicBlock(256→512, s=2)     → 4×4×512
AdaptiveAvgPool2d → Linear(512→out_dim)
```

- BasicBlock = Conv3×3→BN→ReLU→Conv3×3→BN + skip
- `weight_keys` 分 11 组，聚合 threshold=3（conv1 + bn1 + layer1[0]）

### 2. DenseNet121（CIFAR 优化版）

```
Conv1: Conv2d(3→64, 3×3, s=1) + BN + ReLU
DenseBlock1(6层, growth_rate=32) → Transition1(压缩50%)
DenseBlock2(12层) → Transition2
DenseBlock3(24层) → Transition3
DenseBlock4(16层)
BN_final → ReLU → GAP → Linear(→out_dim)
```

- DenseLayer = BN→ReLU→Conv1×1(bottleneck)→BN→ReLU→Conv3×3 + dense concat
- `weight_keys` 分 6 组，聚合 threshold=5（L1~L5，保留 L6 分类头）

### 3. MobileNetV2（CIFAR 优化版）

```
Conv2d(3→32, 3×3, s=1) + BN + ReLU6
7组 InvertedResidual（pointwise expand → depthwise 3×3 → pointwise project）
Conv1×1(320→1280) + BN + ReLU6
GAP → Dropout(0.2) → Linear(→out_dim)
```

### 4. CNN_1

```
Conv2d(3→n_k, 5×5) → MaxPool → Conv2d(→2n_k, 5×5) → MaxPool
→ FC(→2000) → FC(→500) → FC(→out_dim)
```

- 聚合 threshold=2（两个卷积层）

### 5. ProxyFeatureExtractor（跨组桥梁，4层 plain CNN）

```
Conv(3→64, 3×3, s=1)+BN+ReLU          → 32×32×64
Conv(64→128, 3×3, s=2)+BN+ReLU+Drop   → 16×16×128
Conv(128→256, 3×3, s=2)+BN+ReLU+Drop  → 8×8×256
Conv(256→ct=256, 3×3)+BN+ReLU         → 8×8×256
```

- 所有组共享同一结构，支持 FedAvg 跨组聚合；不含 GAP

### 6. FFUAttentionModule

```
W_e: Linear(N→h1)+LN+GELU → Linear(→h2)+LN+GELU → Linear(→d)  [共享]
W_q: Linear(d→d')   W_k: Linear(d→d')
输出: A = softmax_global(Q·K^T / √d')
```

### 7. FeatureMapper（残差适配器）

```
mapper: Linear(C→hidden)+LN+GELU → Linear(→C)
shortcut: Identity (或 Linear)
输出 = mapper(x) + shortcut(x)
```

---

## 知识流动全景

```
一次性初始化: 数据划分 + 模型分配 + PMs初始化
                    ↓
        ┌──── 外层循环（num_rounds轮）────┐
        │  余弦退火 lr                     │
        │  本地训练 (Step1)                 │
        │        ↓                         │
        │  组内FE加权聚合 (Step2)           │
        │  ResNet组 / DenseNet组 / ...      │
        │        ↓                         │
        │  响应矩阵 f_s, f_t (Step3)        │
        │  FFU Attention → A (Step4)        │
        │  Sinkhorn OT → P (Step5)          │
        │        ↓                         │
        │  正向对齐: FE→Proxy (Step6)       │
        │  服务器 FedAvg → Global Proxy (7) │
        │  Proxy 分发 (Step8)               │
        │  反向对齐: Proxy→FE (Step9)       │
        │  自适应EMA分发FE (Step10)          │
        │  评估 (Step11)                    │
        └──────────────────────────────────┘
```
