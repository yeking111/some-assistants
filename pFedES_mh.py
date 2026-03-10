import argparse
import copy
import csv
import logging
import math
import os
import random
import sys
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import numpy as np
import torch
import torch.nn as nn
from tqdm import trange

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from experiments.FLHetero.Models.CNNs import CNN_1, ResNet18, MobileNetV2, DenseNet121, ProxyFeatureExtractor
from experiments.FLHetero.node import BaseNodes
from experiments.utils import get_device, set_logger, set_seed, str2bool




def evaluate(net, testloader, criteria):
    """评估模型在测试集上的损失和准确率"""
    net.eval()
    with torch.no_grad():
        total_acc, total_loss, num_batch = 0, 0, 0
        for batch in testloader:
            num_batch += 1
            img, label = tuple(t.to(device) for t in batch)
            pred = net(img)
            total_loss += criteria(pred, label).item()
            total_acc += pred.argmax(1).eq(label).sum().item() / len(label)
    return total_loss / num_batch, total_acc / num_batch


def _create_model(model_name, out_dim, n_kernels=16):
    """根据模型名称创建模型实例"""
    if model_name == "resnet18":
        return ResNet18(out_dim=out_dim)
    elif model_name == "cnn1":
        return CNN_1(n_kernels=n_kernels, out_dim=out_dim)
    elif model_name == "mobilenetv2":
        return MobileNetV2(out_dim=out_dim)
    elif model_name == "densenet121":
        return DenseNet121(out_dim=out_dim)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")


def train(nodes, nets, client_model_map, PMs, num_nodes, fraction,
          epochs, current_lr, wd, device):
    """
    异构联邦学习本地训练：在已初始化的客户端上执行一轮本地训练和评估。
    
    参数:
        nodes: BaseNodes 对象（已初始化）
        nets: {model_name: nn.Module} 各模型结构的网络实例
        client_model_map: {node_id: model_name} 客户端模型分配
        PMs: {node_id: state_dict} 客户端模型参数
        num_nodes: 客户端总数
        fraction: 每轮参与训练的客户端比例
        epochs: 本地训练轮数
        current_lr: 当前轮的学习率（由外层余弦退火计算）
        wd: 权重衰减
        device: 训练设备
    返回:
        PMs: 更新后的客户端参数字典
        PM_acc: {node_id: accuracy} 各客户端精度
    """
    criteria = torch.nn.CrossEntropyLoss()
    PM_acc = {i: 0 for i in range(num_nodes)}

    select_nodes = random.sample(range(num_nodes), int(fraction * num_nodes))
    
    # 本地训练
    for node_id in select_nodes:
        m_name = client_model_map[node_id]
        net = nets[m_name]
        
        print(f'client id: {node_id} ({m_name}) | 本地训练')
        
        optimizer = torch.optim.SGD(net.parameters(), lr=current_lr, momentum=0.9, weight_decay=wd)
        net.load_state_dict(PMs[node_id])
        net.train()

        for _ in range(epochs):
            for batch in nodes.train_loaders[node_id]:
                img, label = tuple(t.to(device) for t in batch)
                optimizer.zero_grad()
                loss = criteria(net(img), label)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 50)
                optimizer.step()

        PMs[node_id] = copy.deepcopy(net.state_dict())

    # 评估所有客户端
    all_test_loss, all_test_acc = [], []
    for node_id in range(num_nodes):
        m_name = client_model_map[node_id]
        net = nets[m_name]
        net.load_state_dict(PMs[node_id])
        loss, acc = evaluate(net, nodes.test_loaders[node_id], criteria)
        all_test_loss.append(loss)
        all_test_acc.append(acc)
        PM_acc[node_id] = acc

    mean_loss = round(np.mean(all_test_loss), 4)
    mean_acc = round(np.mean(all_test_acc), 4)
    
    logging.info(f'loss:{mean_loss} | acc:{mean_acc} | lr:{current_lr:.6f}')
    
    return PMs, PM_acc


def split_and_aggregate_hetero_models(PMs, nodes, weight_keys_dict):
    """
    真正的异构联邦学习聚合：对不同结构的客户端进行自动分组并聚合。
    
    参数:
        PMs: 所有客户端的状态字典 {node_id: state_dict}
        nodes: BaseNodes对象
        weight_keys_dict: 不同模型结构对应的分层键值字典 {node_id: weight_keys}
        
    返回:
        aggregated_results: 字典，键为模型类型，值为 {aggregated_FE, leader_node_id}
    """
    # 1. 自动对客户端按模型结构分组
    groups = {}  # {model_type: [node_ids]}
    for node_id, pm in PMs.items():
        first_pm_keys = pm.keys()
        if "layer4.1.bn2.weight" in first_pm_keys:
            m_type = "resnet18"
            threshold = 3
        elif "features.denseblock4.layers.15.conv2.weight" in first_pm_keys:
            m_type = "densenet121"
            threshold = 5  # 聚合到L5(transition3+denseblock4)，保留L6(分类头)不聚合
        elif "conv1.weight" in first_pm_keys and "fc3.weight" in first_pm_keys:
            m_type = "cnn1"
            threshold = 2
        else:
            m_type = "unknown"
            threshold = 0
            
        if m_type not in groups:
            groups[m_type] = {"nodes": [], "threshold": threshold}
        groups[m_type]["nodes"].append(node_id)

    aggregated_results = {}

    # 2. 针对每一组（同种模型结构）进行聚合
    for m_type, group_info in groups.items():
        node_ids = group_info["nodes"]
        threshold = group_info["threshold"]
        
        logging.info(f"Aggregating group: {m_type} | Clients: {node_ids} | Threshold: {threshold}")
        
        # 获取该组涉及的所有参数键 (取其中一个客户端的 weight_keys)
        current_weight_keys = weight_keys_dict[node_ids[0]]
        fe_keys = []
        for i in range(min(threshold, len(current_weight_keys))):
            fe_keys.extend(current_weight_keys[i])
            
        # 找到该组内数据量最大的 Leader
        data_sizes = {idx: len(nodes.train_loaders[idx].dataset) for idx in node_ids}
        leader_id = max(data_sizes, key=data_sizes.get)
        
        # 执行该组内的加权聚合
        group_aggregated_FE = {}
        total_data = sum(data_sizes.values())
        
        for key in fe_keys:
            temp_weight = torch.zeros_like(PMs[node_ids[0]][key]).float()
            for idx in node_ids:
                weight = data_sizes[idx] / total_data
                temp_weight += PMs[idx][key].float() * weight
            group_aggregated_FE[key] = temp_weight.to(PMs[node_ids[0]][key].dtype)
            
        aggregated_results[m_type] = {
            "aggregated_FE": group_aggregated_FE,
            "leader_node_id": leader_id
        }
        
    return aggregated_results, groups


class FFUAttentionModule(nn.Module):
    """
    特征级功能单元注意力模块 (FFU Attention Module)
    
    实现论文 Step 3 ~ Step 5:
      Step 3: 统一维度投影  f̃_i = W_e · f_i ∈ R^d
      Step 4: 构造 Query/Key  Q_i = W_q · f̃_i^s,  K_j = W_k · f̃_j^t
      Step 5: 注意力分数  e_{i,j} = Q_i^T K_j / √d'
    
    输入:
        response_s: (N, C_s) 源模型聚合FE各FFU在公共数据上的响应矩阵
        response_t: (N, C_t) 代理模型各FFU在公共数据上的响应矩阵
    
    输出:
        A: (C_s, C_t) 注意力矩阵（联合概率分布，用作OT先验）
        embed_s: (C_s, d) 源模型功能嵌入
        embed_t: (C_t, d) 代理模型功能嵌入
    """
    
    def __init__(self, num_samples, embed_dim=256, attn_dim=128):
        """
        参数:
            num_samples: 公共数据集样本数 N（即响应向量 f_i 的维度）
            embed_dim:   嵌入维度 d（统一功能表示空间的维度，建议 ≥ max(C_s, C_t)/2）
            attn_dim:    注意力内部维度 d'（Query/Key 的维度，通常为 embed_dim/2）
        """
        super(FFUAttentionModule, self).__init__()
        self.embed_dim = embed_dim
        self.attn_dim = attn_dim
        
        # Step 3: 多层 MLP 统一维度投影（源模型和代理模型共享）
        # 对于 N >> embed_dim 的情况，使用渐进式降维避免信息损失
        # N → hidden1 → hidden2 → embed_dim
        hidden1 = min(512, num_samples // 2)  # 第一层隐藏维度
        hidden2 = min(256, hidden1)            # 第二层隐藏维度
        
        self.W_e = nn.Sequential(
            nn.Linear(num_samples, hidden1, bias=False),
            nn.LayerNorm(hidden1),
            nn.GELU(),
            nn.Linear(hidden1, hidden2, bias=False),
            nn.LayerNorm(hidden2),
            nn.GELU(),
            nn.Linear(hidden2, embed_dim, bias=False),
        )
        
        # Step 4: W_q ∈ R^{d' × d}  Query 投影（作用于源模型嵌入）
        self.W_q = nn.Linear(embed_dim, attn_dim, bias=False)
        
        # Step 4: W_k ∈ R^{d' × d}  Key 投影（作用于代理模型嵌入）
        self.W_k = nn.Linear(embed_dim, attn_dim, bias=False)
        
        self._init_weights()
    
    def _init_weights(self):
        """Xavier 均匀初始化，保证初始阶段各FFU的注意力分布接近均匀"""
        for module in self.W_e:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
        nn.init.xavier_uniform_(self.W_q.weight)
        nn.init.xavier_uniform_(self.W_k.weight)
    
    def forward(self, response_s, response_t):
        """
        前向传播：计算注意力矩阵 A
        
        参数:
            response_s: (N, C_s) 源模型响应矩阵，每列是FFU i 的响应向量 f_i^s ∈ R^N
            response_t: (N, C_t) 代理模型响应矩阵，每列是FFU j 的响应向量 f_j^t ∈ R^N
        
        返回:
            A:       (C_s, C_t)  注意力矩阵（全局softmax归一化的联合概率分布）
            embed_s: (C_s, d)    源模型各FFU的功能嵌入
            embed_t: (C_t, d)    代理模型各FFU的功能嵌入
        """
        # 转置: (N, C) → (C, N)，使每行成为一个FFU的响应向量
        F_s = response_s.t()  # (C_s, N)
        F_t = response_t.t()  # (C_t, N)
        
        # Step 3: 统一维度投影  f̃_i = W_e · f_i
        # W_e 由源模型和代理模型共享，确保映射到同一功能空间
        embed_s = self.W_e(F_s)  # (C_s, N) → (C_s, d)
        embed_t = self.W_e(F_t)  # (C_t, N) → (C_t, d)
        
        # Step 4: 构造 Query / Key
        Q = self.W_q(embed_s)  # (C_s, d) → (C_s, d')
        K = self.W_k(embed_t)  # (C_t, d) → (C_t, d')
        
        # Step 5: Attention Score  e_{i,j} = Q_i^T K_j / √d'
        E = torch.matmul(Q, K.t()) / math.sqrt(self.attn_dim)  # (C_s, C_t)
        
        # 全局 softmax 归一化 → 联合概率分布 (∑_{i,j} A_{i,j} = 1)
        # 用作 OT 目标函数中 KL(P ‖ A) 的先验分布
        A = torch.softmax(E.reshape(-1), dim=0).reshape(E.shape)  # (C_s, C_t)
        
        return A, embed_s, embed_t


class FeatureMapper(nn.Module):
    """
    特征空间适配映射器 (Feature Space Adapter)
    
    将代理模型的响应映射到源模型的功能语义空间，
    解决异构模型间的维度不匹配和语义鸿沟问题。
    
    论文定义: φ_t: R^{C_t} → R^{C_t} (语义适配，维度保持)
    """
    
    def __init__(self, in_channels, out_channels):
        """
        参数:
            in_channels:  代理模型的通道数 C_t
            out_channels: 输出通道数（通常等于 C_t）
        """
        super(FeatureMapper, self).__init__()
        
        hidden_dim = max(in_channels, out_channels)
        
        self.mapper = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_channels),
        )
        
        # 残差连接（维度相同时直接相加）
        self.shortcut = nn.Linear(in_channels, out_channels) if in_channels != out_channels else nn.Identity()
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        """
        参数:
            x: (batch, C_t) 代理模型的通道响应
        返回:
            out: (batch, C_t) 适配后的响应
        """
        return self.mapper(x) + self.shortcut(x)


def compute_ot_align_loss(f_s, f_t, P):
    """
    OT 引导的特征级功能对齐损失（严格按照论文实现）
    
    L_{OT-align} = Σ_{j=1}^{C_t} || f̂_j^t - Σ_{i=1}^{C_s} P_{i,j}^* f_i^s ||_2^2
    
    参数:
        f_s: (batch, C_s) 源模型各通道的响应（经过 GAP）
        f_t: (batch, C_t) 代理模型各通道的响应（经过映射器适配）
        P:   (C_s, C_t) OT 知识转移矩阵
    
    返回:
        loss: 标量损失值
    """
    # 对每个目标通道 j 计算参考值: ref_j = Σ_{i=1}^{C_s} P_{i,j} * f_i^s
    # f_s: (batch, C_s), P: (C_s, C_t)
    # 参考值: (batch, C_s) @ (C_s, C_t) = (batch, C_t)
    reference = torch.matmul(f_s, P)  # (batch, C_t)
    
    # 计算对齐损失: Σ_j || f_j^t - ref_j ||_2^2
    loss = torch.mean(torch.sum((f_t - reference) ** 2, dim=1))
    
    return loss


def sinkhorn_kl_ot(C, A, mu, nu, lam=0.1, max_iter=100, tol=1e-6):
    """
    带 KL 正则的最优传输求解器（Sinkhorn 算法）
    
    求解: P* = argmin_{P ∈ Π(μ,ν)} <C, P> + λ KL(P ‖ A)
    
    等价于求解带 KL 正则的熵正则化 OT:
        P* = argmin_{P ∈ Π(μ,ν)} <C, P> + λ Σ P_{i,j} (log P_{i,j} - log A_{i,j})
            = argmin_{P ∈ Π(μ,ν)} <C, P> + λ H(P) + λ <P, -log A>
            = argmin_{P ∈ Π(μ,ν)} <C - λ log A, P> + λ H(P)
    
    这是标准熵正则化 OT，用修正后的代价矩阵 C' = C - λ log A 求解。
    
    参数:
        C:   (C_s, C_t) 功能对齐代价矩阵
        A:   (C_s, C_t) 注意力先验矩阵（需为正值）
        mu:  (C_s,) 源模型边缘分布（行和约束）
        nu:  (C_t,) 目标模型边缘分布（列和约束）
        lam: KL 正则系数 λ
        max_iter: 最大迭代次数
        tol: 收敛阈值
    
    返回:
        P:   (C_s, C_t) 最优知识转移矩阵
    """
    # 数值稳定性：确保 A 为正
    A_safe = torch.clamp(A, min=1e-10)
    
    # 关键修复：对代价矩阵进行归一化，避免数值溢出
    # 原问题：C均值35-98时，exp(-C/0.1)接近0导致Sinkhorn失效
    C_normalized = C / (C.max() + 1e-10)  # 归一化到 [0, 1]
    
    # 修正代价矩阵: C' = C_norm - λ log(A)
    C_prime = C_normalized - lam * torch.log(A_safe)
    
    # 标准 Sinkhorn 算法求解熵正则化 OT
    # K = exp(-C'/λ)
    K = torch.exp(-C_prime / lam)
    
    # 数值稳定性：防止 K 全为0
    K = torch.clamp(K, min=1e-10)
    
    # 初始化对偶变量
    u = torch.ones_like(mu)
    v = torch.ones_like(nu)
    
    for _ in range(max_iter):
        u_prev = u.clone()
        
        # Sinkhorn 迭代
        u = mu / (K @ v + 1e-10)
        v = nu / (K.t() @ u + 1e-10)
        
        # 检查收敛
        if torch.max(torch.abs(u - u_prev)) < tol:
            break
    
    # 恢复最优传输计划
    P = torch.diag(u) @ K @ torch.diag(v)
    
    return P


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Federated Learning Experiment")

    # 数据集参数
    parser.add_argument("--data-name", type=str, default="cifar100", choices=['cifar10', 'cifar100'])
    parser.add_argument("--data-path", type=str, default="../data")
    parser.add_argument("--num-nodes", type=int, default=20)
    parser.add_argument("--fraction", type=float, default=1)
    parser.add_argument("--use-dirichlet", type=str2bool, default=True)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.01)

    # 训练参数
    parser.add_argument("--num-steps", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-2/2, help="initial learning rate")
    parser.add_argument("--lr-min", type=float, default=1e-4, help="minimum learning rate for cosine annealing")
    parser.add_argument("--wd", type=float, default=1e-3)
    parser.add_argument("--nkernels", type=int, default=16)
    parser.add_argument("--model-names", type=str, nargs='+', default=["resnet18"],
                        choices=["resnet18", "cnn1", "mobilenetv2", "densenet121"],
                        help="模型结构列表，客户端按 node_id %% len(model_names) 分配")

    # 通用参数
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--save-path", type=str, default="Results/FedDGS")
    parser.add_argument("--save-every", type=int, default=100, help="save checkpoint every N rounds")
    parser.add_argument("--num-rounds", type=int, default=100, help="number of outer FL aggregation rounds")
    parser.add_argument("--seed", type=int, default=3407)

    args = parser.parse_args()
    
    set_logger()
    set_seed(args.seed)
    device = get_device(gpus=args.gpu)

    classes_per_node = 2 if args.data_name == 'cifar10' else 10

    # ========================================================================
    # 一次性初始化（不参与外层循环）
    # ========================================================================
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.enabled = True

    # 初始化客户端节点（按 Dirichlet 分布划分数据，全局只做一次）
    nodes_obj = BaseNodes(args.data_name, args.data_path, args.num_nodes,
                          classes_per_node=classes_per_node,
                          batch_size=args.batch_size, use_dirichlet=args.use_dirichlet,
                          dirichlet_alpha=args.dirichlet_alpha)

    # 根据数据集确定输出维度
    out_dim = 10 if args.data_name == "cifar10" else 100

    # 按取余方式为每个客户端分配模型结构（全局只做一次）
    client_model_map = {}
    for i in range(args.num_nodes):
        client_model_map[i] = args.model_names[i % len(args.model_names)]

    # 为每种模型结构创建一个网络实例（全局只做一次）
    nets = {}
    for m_name in args.model_names:
        if m_name not in nets:
            nets[m_name] = _create_model(m_name, out_dim, args.nkernels).to(device)

    # 初始化客户端模型参数（全局只做一次）
    PMs = {}
    for i in range(args.num_nodes):
        m_name = client_model_map[i]
        PMs[i] = copy.deepcopy(nets[m_name].state_dict())

    # 构建 per-client 的 weight_keys 字典（全局只做一次）
    weight_keys_dict = {}
    for i in range(args.num_nodes):
        m_name = client_model_map[i]
        weight_keys_dict[i] = nets[m_name].weight_keys

    # 打印分配信息
    print(f"Data: {args.data_name} | 异构模型结构: {args.model_names}")
    for m_name in args.model_names:
        assigned = [i for i, m in client_model_map.items() if m == m_name]
        print(f"  {m_name}: 客户端 {assigned}")

    proxy_extractors = {}

    # ========================================================================
    # 外层联邦学习迭代循环
    # ========================================================================
    for fl_round in range(args.num_rounds):
        print(f"\n{'='*70}")
        print(f"     联邦学习外层迭代 Round {fl_round + 1}/{args.num_rounds}")
        print(f"{'='*70}\n")

        # 余弦退火学习率衰减（按外层迭代轮次计算）
        current_lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (
            1 + math.cos(math.pi * fl_round / args.num_rounds))
        logging.info(f'Round {fl_round + 1}/{args.num_rounds} | lr: {current_lr:.6f}')

        # 本地训练（数据划分、模型分配已在循环外完成）
        PMs, PM_acc = train(
            nodes=nodes_obj,
            nets=nets,
            client_model_map=client_model_map,
            PMs=PMs,
            num_nodes=args.num_nodes,
            fraction=args.fraction,
            epochs=args.epochs,
            current_lr=current_lr,
            wd=args.wd,
            device=device,
        )


        # 执行异构联邦学习聚合，获取每种结构各自的聚合结果及分组信息
        aggregated_results, groups = split_and_aggregate_hetero_models(PMs, nodes_obj, weight_keys_dict=weight_keys_dict)

        print(f"--- 异构分层聚合结果 ---")
        for m_type, result in aggregated_results.items():
            print(f"模型结构: {m_type}")
            print(f"  - Leader Client ID: {result['leader_node_id']}")
            print(f"  - 特征层聚合参数 (FE) 包含键数: {len(result['aggregated_FE'])}")


        # 为每一个组的 Leader Node 初始化/复用代理特征提取器 (ProxyFeatureExtractor)
        for m_type, result in aggregated_results.items():
            leader_id = result['leader_node_id']
            if m_type not in proxy_extractors:
                logging.info(f"Initializing ProxyFeatureExtractor for {m_type} (Leader: {leader_id})")
                proxy_model = ProxyFeatureExtractor(in_channels=3, ct=256).to(device)
                proxy_extractors[m_type] = {
                    "model": proxy_model,
                    "leader_id": leader_id
                }
            else:
                logging.info(f"Reusing ProxyFeatureExtractor for {m_type} (Leader: {leader_id})")
                proxy_extractors[m_type]["leader_id"] = leader_id

        print(f"已为 {len(proxy_extractors)} 种异构模型结构配置了代理特征中心。")



        # 计算各组 Leader 节点在公共数据集（使用 Leader 自身数据）上的响应向量
        # 包含：1. 聚合特征层(FE)的响应 f_s  2. 代理特征提取器(Proxy)的响应 f_t
        logging.info("Calculating response vectors for functional alignment...")

        for m_type, p_info in proxy_extractors.items():
            leader_id = p_info["leader_id"]
            proxy_net = p_info["model"]
            agg_fe_weights = aggregated_results[m_type]["aggregated_FE"]
            split_threshold = groups[m_type]["threshold"] # 获取该模型对应的阈值

            # 1. 临时构建一个完整模型并加载聚合后的 FE 权重(构建聚合后的特征提取器的结构)
            if "resnet18" in m_type:
                temp_net = ResNet18(out_dim=args.data_name == "cifar10" and 10 or 100).to(device)
                # 定义 FE 层级列表，方便索引
                fe_submodules = [
                    temp_net.conv1, temp_net.bn1, 
                    temp_net.layer1[0], temp_net.layer1[1],
                    temp_net.layer2[0], temp_net.layer2[1],
                    temp_net.layer3[0], temp_net.layer3[1],
                    temp_net.layer4[0], temp_net.layer4[1]
                ]
            elif "densenet121" in m_type:
                temp_net = DenseNet121(out_dim=args.data_name == "cifar10" and 10 or 100).to(device)
                # 这里的 features 是一个 Sequential，包含 db1, trans1, db2, trans2, db3...
                fe_submodules = list(temp_net.features.children())
            else:
                continue

            # 加载聚合权重
            current_sd = temp_net.state_dict()
            current_sd.update(agg_fe_weights)
            temp_net.load_state_dict(current_sd)
            temp_net.eval()
            proxy_net.eval()

            all_fe_responses = []    # 源模型响应 f_s
            all_proxy_responses = [] # 代理模型响应 f_t

            with torch.no_grad():
                for batch in nodes_obj.train_loaders[leader_id]:
                    img, _ = tuple(t.to(device) for t in batch)

                    # A. 动态获取源模型特征层输出 (运行到指定的 split_threshold 层)
                    feat = img
                    if "resnet18" in m_type:
                        # 运行初始层
                        feat = temp_net.relu(temp_net.bn1(temp_net.conv1(feat)))
                        # 运行到指定的 Block 阈值 (注意：ResNet 的前两层 conv1/bn1 算前两组)
                        for k in range(2, split_threshold):
                            feat = fe_submodules[k](feat)
                    elif "densenet121" in m_type:
                        # 运行初始层
                        feat = temp_net.conv1(feat)
                        # 运行 features 里的子模块直到阈值
                        for k in range(split_threshold - 1): # L1是conv1，L2开始是features里的
                            feat = fe_submodules[k](feat)

                    # 执行 GAP 得到标量响应
                    f_s = torch.mean(feat, dim=(2, 3))
                    all_fe_responses.append(f_s.cpu())

                    # B. 获取代理提取器的响应
                    f_t_map = proxy_net(img)
                    f_t = torch.mean(f_t_map, dim=(2, 3))
                    all_proxy_responses.append(f_t.cpu())

            # 合并所有 batch 得到响应矩阵 (N_samples, C)
            p_info["fe_response_matrix"] = torch.cat(all_fe_responses, dim=0)    # f_i^s
            p_info["proxy_response_matrix"] = torch.cat(all_proxy_responses, dim=0) # f_j^t

            logging.info(f"Group {m_type}: Response matrices calculated. Shape: {p_info['fe_response_matrix'].shape}")

        print(f"--- 响应向量计算完成 ---")


        # ========================================================================
        # 构建 FFU 注意力模块，计算注意力矩阵 A（OT 先验）
        # 对应论文 Step 3 ~ Step 5
        # ========================================================================
        logging.info("Computing FFU Attention Matrices for OT guidance...")

        for m_type, p_info in proxy_extractors.items():
            fe_resp = p_info["fe_response_matrix"]       # (N, C_s)
            proxy_resp = p_info["proxy_response_matrix"] # (N, C_t)

            N = fe_resp.shape[0]   # 公共数据集样本数
            C_s = fe_resp.shape[1] # 源模型 FFU 数量（通道数）
            C_t = proxy_resp.shape[1] # 代理模型 FFU 数量

            logging.info(f"Group {m_type}: N={N}, C_s={C_s}, C_t={C_t}")

            # 创建注意力模块（W_e, W_q, W_k 均为可学习参数，后续随 OT 对齐损失联合训练）
            attn_module = FFUAttentionModule(
                num_samples=N,
                embed_dim=128,   # d: 统一功能嵌入维度
                attn_dim=64      # d': 注意力内部维度
            ).to(device)

            # 前向计算注意力矩阵 A
            A, embed_s, embed_t = attn_module(
                fe_resp.to(device),
                proxy_resp.to(device)
            )

            # 存储到 proxy_extractors 字典中，供后续 OT 求解使用
            p_info["attention_module"] = attn_module   # 可学习模块（含 W_e, W_q, W_k）
            p_info["attention_matrix"] = A              # (C_s, C_t) 注意力先验
            p_info["embed_s"] = embed_s                 # (C_s, d) 源模型功能嵌入
            p_info["embed_t"] = embed_t                 # (C_t, d) 代理模型功能嵌入

            print(f"\nGroup {m_type}:")
            print(f"  注意力矩阵 A: shape={A.shape}, sum={A.sum().item():.4f}")
            print(f"  A 统计: min={A.min().item():.6f}, max={A.max().item():.6f}, mean={A.mean().item():.6f}")
            print(f"  功能嵌入: embed_s={embed_s.shape}, embed_t={embed_t.shape}")

        print(f"\n--- 注意力矩阵计算完成 ---")


        # ========================================================================
        # 使用最优传输（Optimal Transport）计算知识转移矩阵 P
        # 对应论文 Section 2: Attention 先验指导下的最优传输
        # 
        # 目标函数:
        #   P* = argmin_{P ∈ Π(μ,ν)} Σ_{i,j} P_{i,j} C_{i,j} + λ KL(P ‖ A)
        # 
        # 其中:
        #   - C_{i,j} = ‖f̃_i^s - f̃_j^t‖_2^2  功能对齐代价
        #   - A 是注意力矩阵（先验分布）
        #   - μ_i = 1/C_s, ν_j = 1/C_t  均匀边缘分布
        # ========================================================================
        logging.info("Computing Optimal Transport matrices for knowledge transfer...")

        ot_lambda = 0.1  # KL 正则系数

        for m_type, p_info in proxy_extractors.items():
            A = p_info["attention_matrix"]   # (C_s, C_t) 注意力先验
            embed_s = p_info["embed_s"]      # (C_s, d) 源模型功能嵌入
            embed_t = p_info["embed_t"]      # (C_t, d) 代理模型功能嵌入

            C_s, C_t = A.shape

            # 计算功能对齐代价矩阵 C_{i,j} = ‖f̃_i^s - f̃_j^t‖_2^2
            # 使用 broadcasting: (C_s, 1, d) - (1, C_t, d) → (C_s, C_t, d) → sum → (C_s, C_t)
            cost_matrix = torch.cdist(embed_s, embed_t, p=2).pow(2)  # (C_s, C_t)

            # 定义均匀边缘分布
            mu = torch.ones(C_s, device=device) / C_s  # 源模型边缘: 每个 FFU 知识完整分配
            nu = torch.ones(C_t, device=device) / C_t  # 目标模型边缘: 每个 FFU 接收能力均等

            # 求解 OT 问题
            P = sinkhorn_kl_ot(
                C=cost_matrix,
                A=A,
                mu=mu,
                nu=nu,
                lam=ot_lambda,
                max_iter=100,
                tol=1e-6
            )

            # 存储知识转移矩阵
            p_info["transport_matrix"] = P  # (C_s, C_t)
            p_info["cost_matrix"] = cost_matrix

            # 验证约束满足情况
            row_sum_err = torch.abs(P.sum(dim=1) - mu).max().item()
            col_sum_err = torch.abs(P.sum(dim=0) - nu).max().item()
            total_mass = P.sum().item()

            print(f"\nGroup {m_type}:")
            print(f"  知识转移矩阵 P: shape={P.shape}")
            print(f"  P 统计: min={P.min().item():.6f}, max={P.max().item():.6f}, sum={total_mass:.4f}")
            print(f"  约束误差: 行和={row_sum_err:.2e}, 列和={col_sum_err:.2e}")
            print(f"  代价矩阵 C: mean={cost_matrix.mean().item():.4f}, max={cost_matrix.max().item():.4f}")

        print(f"\n--- 知识转移矩阵 P 计算完成 ---")


        # ========================================================================
        # OT 引导的特征级功能对齐损失构建与联合训练
        # 对应论文 Section 3: OT 引导的特征级功能对齐损失（知识迁移）
        # 
        # 总损失: L = L_CE + β L_{OT-align}
        # L_{OT-align} = E_{x ~ D_pub} Σ_j || f̂_j^t - Σ_i P_{i,j}^* f_i^s ||_2^2
        # ========================================================================
        logging.info("Building OT-guided feature alignment training...")

        # 超参数
        align_lr = 1e-3          # 对齐训练学习率
        align_epochs = 5        # 对齐训练轮数
        beta = 0.5               # OT 对齐损失权重

        criteria = torch.nn.CrossEntropyLoss()

        for m_type, p_info in proxy_extractors.items():
            print(f"\n=== 开始对齐训练: {m_type} ===")

            leader_id = p_info["leader_id"]
            proxy_net = p_info["model"]  # 代理特征提取器
            P = p_info["transport_matrix"].detach()  # 固定的 OT 矩阵

            C_s = P.shape[0]  # 源模型通道数
            C_t = P.shape[1]  # 代理模型通道数

            # 每轮重新创建特征映射器（适配层轻量, 源/目标特征分布每轮都变, 复用会导致尺度漂移）
            feature_mapper = FeatureMapper(C_t, C_t).to(device)

            # 优化器: 同时优化代理提取器和映射器
            optimizer = torch.optim.Adam(
                list(proxy_net.parameters()) + list(feature_mapper.parameters()),
                lr=align_lr
            )

            # 重建源模型特征提取器（冻结参数，仅用于提取 f_s）
            agg_fe_weights = aggregated_results[m_type]["aggregated_FE"]
            split_threshold = groups[m_type]["threshold"]

            if "resnet18" in m_type:
                source_net = ResNet18(out_dim=args.data_name == "cifar10" and 10 or 100).to(device)
                fe_submodules = [
                    source_net.conv1, source_net.bn1,
                    source_net.layer1[0], source_net.layer1[1],
                    source_net.layer2[0], source_net.layer2[1],
                    source_net.layer3[0], source_net.layer3[1],
                    source_net.layer4[0], source_net.layer4[1]
                ]
            elif "densenet121" in m_type:
                source_net = DenseNet121(out_dim=args.data_name == "cifar10" and 10 or 100).to(device)
                fe_submodules = list(source_net.features.children())
            else:
                continue

            # 加载聚合权重并冻结
            current_sd = source_net.state_dict()
            current_sd.update(agg_fe_weights)
            source_net.load_state_dict(current_sd)
            source_net.eval()
            for param in source_net.parameters():
                param.requires_grad = False

            # 训练循环
            proxy_net.train()
            feature_mapper.train()

            for epoch in range(align_epochs):
                epoch_loss_align = 0.0
                num_batches = 0

                for batch in nodes_obj.train_loaders[leader_id]:
                    img, label = tuple(t.to(device) for t in batch)

                    # 1. 获取源模型特征 f_s (冻结)
                    with torch.no_grad():
                        feat = img
                        if "resnet18" in m_type:
                            feat = source_net.relu(source_net.bn1(source_net.conv1(feat)))
                            for k in range(2, split_threshold):
                                feat = fe_submodules[k](feat)
                        elif "densenet121" in m_type:
                            feat = source_net.conv1(feat)
                            for k in range(split_threshold - 1):
                                feat = fe_submodules[k](feat)
                        f_s = torch.mean(feat, dim=(2, 3))  # (batch, C_s)

                    # 2. 获取代理模型特征 f_t
                    f_t_map = proxy_net(img)  # (batch, C_t, H, W)
                    f_t = torch.mean(f_t_map, dim=(2, 3))  # (batch, C_t)

                    # 3. 通过映射器适配: f̂_t = φ_t(f_t)
                    f_t_adapted = feature_mapper(f_t)  # (batch, C_t)

                    # 4. 计算 OT 对齐损失
                    loss_align = compute_ot_align_loss(f_s, f_t_adapted, P)

                    # 5. 总损失（此处仅使用对齐损失，可扩展加入 L_CE）
                    loss = beta * loss_align

                    # 6. 反向传播
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        list(proxy_net.parameters()) + list(feature_mapper.parameters()), 
                        max_norm=10.0
                    )
                    optimizer.step()

                    epoch_loss_align += loss_align.item()
                    num_batches += 1

                avg_align = epoch_loss_align / num_batches
                logging.info(f"  Epoch {epoch+1}/{align_epochs} | L_align: {avg_align:.4f}")

            # 保存训练后的模块
            p_info["feature_mapper"] = feature_mapper
            print(f"--- {m_type} 对齐训练完成 ---")

        print(f"\n=== 所有模型组 OT 对齐训练完成 ===")


        # ========================================================================
        # 模拟服务器端聚合代理特征提取器
        # 
        # 所有模型组的 ProxyFeatureExtractor 结构相同，可通过 FedAvg 风格聚合
        # 聚合权重按各组数据量加权
        # ========================================================================
        logging.info("Aggregating proxy feature extractors at server side...")

        # 1. 收集各组的 proxy_net 参数和数据量权重
        proxy_state_dicts = {}
        group_data_sizes = {}

        for m_type, p_info in proxy_extractors.items():
            leader_id = p_info["leader_id"]
            proxy_net = p_info["model"]

            # 获取该组 Leader 的数据量作为权重
            data_size = len(nodes_obj.train_loaders[leader_id].dataset)

            proxy_state_dicts[m_type] = proxy_net.state_dict()
            group_data_sizes[m_type] = data_size

            logging.info(f"  Group {m_type}: data_size={data_size}")

        total_data = sum(group_data_sizes.values())

        # 2. 加权聚合所有 proxy_net 的参数 (FedAvg)
        aggregated_proxy_state = {}

        # 获取参数键（所有 proxy_net 结构相同）
        first_m_type = list(proxy_state_dicts.keys())[0]
        param_keys = proxy_state_dicts[first_m_type].keys()

        for key in param_keys:
            aggregated_proxy_state[key] = torch.zeros_like(
                proxy_state_dicts[first_m_type][key], dtype=torch.float32
            )

            for m_type, state_dict in proxy_state_dicts.items():
                weight = group_data_sizes[m_type] / total_data
                aggregated_proxy_state[key] += weight * state_dict[key].float()

            # 恢复原始数据类型
            aggregated_proxy_state[key] = aggregated_proxy_state[key].to(
                proxy_state_dicts[first_m_type][key].dtype
            )

        # 3. 创建全局聚合的代理特征提取器
        global_proxy = ProxyFeatureExtractor(in_channels=3, ct=256).to(device)
        global_proxy.load_state_dict(aggregated_proxy_state)
        global_proxy.eval()

        print(f"\n=== 服务器端代理特征提取器聚合完成 ===")
        print(f"  参与聚合的模型组数: {len(proxy_state_dicts)}")
        print(f"  聚合权重分配:")
        for m_type, data_size in group_data_sizes.items():
            print(f"    - {m_type}: {data_size}/{total_data} = {data_size/total_data:.4f}")
        print(f"  全局代理模型参数量: {sum(p.numel() for p in global_proxy.parameters()):,}")



        # ========================================================================
        # 将聚合后的代理特征提取器分发给各个 Leader Node 节点
        # 
        # 模拟联邦学习中服务器→客户端的下行通信过程
        # 每个 Leader Node 接收全局聚合的 proxy 参数，用于下一轮本地训练
        # ========================================================================
        logging.info("Distributing aggregated proxy to Leader Nodes...")

        distributed_proxies = {}  # {leader_id: proxy_model}

        for m_type, p_info in proxy_extractors.items():
            leader_id = p_info["leader_id"]

            # 1. 更新该组的 proxy_net 参数（模拟下载全局模型）
            p_info["model"].load_state_dict(aggregated_proxy_state)

            # 2. 为每个 Leader 创建独立的 proxy 副本（模拟本地持有）
            local_proxy = ProxyFeatureExtractor(in_channels=3, ct=256).to(device)
            local_proxy.load_state_dict(aggregated_proxy_state)
            local_proxy.eval()

            distributed_proxies[leader_id] = {
                "model": local_proxy,
                "model_type": m_type,
                # feature_mapper 本来就在 Leader 本地训练，无需分发
                # 直接引用本地的映射器
                "feature_mapper": p_info.get("feature_mapper", None),
            }

            logging.info(f"  → Leader {leader_id} ({m_type}): 已接收聚合代理模型")

        # 4. 打印分发摘要
        print(f"\n=== 代理特征提取器分发完成 ===")
        print(f"  分发目标节点数: {len(distributed_proxies)}")
        for lid, info in distributed_proxies.items():
            mapper_status = "本地已有" if info["feature_mapper"] is not None else "无"
            print(f"    Leader {lid} ({info['model_type']}): Proxy ✓ (已接收), Mapper: {mapper_status}")


        # ========================================================================
        # 反向知识转移：聚合Proxy → 组内聚合FE
        # 
        # 目的：将全局代理特征提取器中融合的跨组知识反向传递给各组的特征提取层
        # 
        # 知识流动路径：
        #   组A_FE → Proxy_A ─┐
        #                     ├→ Global_Proxy ─→ 组A_FE (反向传递)
        #   组B_FE → Proxy_B ─┘               ─→ 组B_FE (反向传递)
        # ========================================================================
        logging.info("Starting reverse knowledge transfer: Global Proxy → Local FE...")

        # 反向对齐超参数
        reverse_align_lr = 5e-4       # 略微增大学习率以加速收敛
        reverse_align_epochs = 5     # 增加训练轮数
        reverse_beta = 0.3            # 反向对齐损失权重

        updated_fe_weights = {}  # {m_type: updated_fe_state_dict}

        for m_type, p_info in proxy_extractors.items():
            print(f"\n=== 开始反向知识转移: {m_type} ===")

            leader_id = p_info["leader_id"]

            # 1. 获取全局聚合的代理特征提取器（作为 source，冻结）
            global_proxy_net = distributed_proxies[leader_id]["model"]
            global_proxy_net.eval()
            for param in global_proxy_net.parameters():
                param.requires_grad = False

            # 2. 重建组内聚合的FE（作为 target，可训练）
            agg_fe_weights = aggregated_results[m_type]["aggregated_FE"]
            split_threshold = groups[m_type]["threshold"]

            if "resnet18" in m_type:
                local_fe_net = ResNet18(out_dim=args.data_name == "cifar10" and 10 or 100).to(device)
                fe_submodules = [
                    local_fe_net.conv1, local_fe_net.bn1,
                    local_fe_net.layer1[0], local_fe_net.layer1[1],
                    local_fe_net.layer2[0], local_fe_net.layer2[1],
                    local_fe_net.layer3[0], local_fe_net.layer3[1],
                    local_fe_net.layer4[0], local_fe_net.layer4[1]
                ]
            elif "densenet121" in m_type:
                local_fe_net = DenseNet121(out_dim=args.data_name == "cifar10" and 10 or 100).to(device)
                fe_submodules = list(local_fe_net.features.children())
            else:
                continue

            # 加载组内聚合的FE权重
            current_sd = local_fe_net.state_dict()
            current_sd.update(agg_fe_weights)
            local_fe_net.load_state_dict(current_sd)

            # 3. 每轮重新创建反向映射器（同 feature_mapper，每轮特征分布都变）
            C_t = 256  # 全局Proxy通道数
            C_s = p_info["fe_response_matrix"].shape[1]  # 本地FE通道数
            reverse_mapper = FeatureMapper(C_t, C_s).to(device)

            # 4. 计算反向OT矩阵（转置原OT矩阵并归一化）
            P_forward = p_info["transport_matrix"].detach()  # (C_s, C_t)
            P_reverse = P_forward.t()  # (C_t, C_s)
            P_reverse = P_reverse / (P_reverse.sum(dim=1, keepdim=True) + 1e-10)

            # 5. 设置优化器 - 可训练参数为按阈值分层后的特征提取层参数
            # 即 agg_fe_weights 中涉及的所有层
            trainable_params = []
            if "resnet18" in m_type:
                # ResNet18: 聚合层为 fe_submodules[0:split_threshold]
                # 包括 conv1, bn1, layer1, layer2, layer3, 以及部分 layer4（取决于阈值）
                for k in range(min(split_threshold, len(fe_submodules))):
                    trainable_params += list(fe_submodules[k].parameters())
            elif "densenet121" in m_type:
                # DenseNet121: 聚合层为 conv1 + features[0:split_threshold-1]
                trainable_params += list(local_fe_net.conv1.parameters())
                for k in range(min(split_threshold - 1, len(fe_submodules))):
                    trainable_params += list(fe_submodules[k].parameters())

            trainable_params += list(reverse_mapper.parameters())

            optimizer = torch.optim.Adam(trainable_params, lr=reverse_align_lr)

            # 6. 反向对齐训练循环
            local_fe_net.train()
            reverse_mapper.train()

            for epoch in range(reverse_align_epochs):
                epoch_loss = 0.0
                num_batches = 0

                for batch in nodes_obj.train_loaders[leader_id]:
                    img, label = tuple(t.to(device) for t in batch)

                    # A. 获取全局Proxy特征 (frozen)
                    with torch.no_grad():
                        f_proxy_map = global_proxy_net(img)
                        f_proxy = torch.mean(f_proxy_map, dim=(2, 3))  # (batch, C_t)

                    # B. 获取本地FE特征 (trainable)
                    feat = img
                    if "resnet18" in m_type:
                        feat = local_fe_net.relu(local_fe_net.bn1(local_fe_net.conv1(feat)))
                        for k in range(2, split_threshold):
                            feat = fe_submodules[k](feat)
                    elif "densenet121" in m_type:
                        feat = local_fe_net.conv1(feat)
                        for k in range(split_threshold - 1):
                            feat = fe_submodules[k](feat)
                    f_local = torch.mean(feat, dim=(2, 3))  # (batch, C_s)

                    # C. 计算反向对齐损失
                    # 通过反向映射器将 proxy 特征适配到 FE 特征空间
                    f_proxy_mapped = reverse_mapper(f_proxy)  # (batch, C_t) → (batch, C_s)

                    # 使用反向 OT 矩阵计算参考值
                    reference = torch.matmul(f_proxy, P_reverse)  # (batch, C_s)

                    # 综合损失：直接映射对齐 + OT引导对齐
                    loss_direct = torch.mean(torch.sum((f_local - f_proxy_mapped) ** 2, dim=1))
                    loss_ot = torch.mean(torch.sum((f_local - reference) ** 2, dim=1))
                    loss_reverse = 0.5 * loss_direct + 0.5 * loss_ot

                    loss = reverse_beta * loss_reverse

                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=5.0)
                    optimizer.step()

                    epoch_loss += loss_reverse.item()
                    num_batches += 1

                avg_loss = epoch_loss / num_batches
                logging.info(f"  Epoch {epoch+1}/{reverse_align_epochs} | L_reverse: {avg_loss:.4f}")

            # 7. 保存更新后的FE权重
            updated_fe_weights[m_type] = {k: v.clone() for k, v in local_fe_net.state_dict().items() if k in agg_fe_weights}
            p_info["reverse_mapper"] = reverse_mapper
            p_info["updated_fe_net"] = local_fe_net

            print(f"--- {m_type} 反向知识转移完成 ---")

        print(f"\n=== 所有模型组反向知识转移完成 ===")


        # ========================================================================
        # 将更新后的FE分发给组内各个客户端（基于精度的自适应EMA混合）
        # 
        # 策略：精度高的客户端保留更多原始知识，精度低的接收更多更新
        # ========================================================================
        logging.info("Distributing updated FE to all clients within each group...")
        logging.info(f"  客户端精度分布: min={min(PM_acc.values()):.4f}, max={max(PM_acc.values()):.4f}")

        for m_type, group_info in groups.items():
            node_ids = group_info["nodes"]
            updated_fe = updated_fe_weights.get(m_type, None)

            if updated_fe is None:
                continue

            for node_id in node_ids:
                # 直接使用精度作为混合比例
                acc = PM_acc[node_id]

                current_pm = PMs[node_id]
                for key in updated_fe:
                    if key in current_pm:
                        # 混合: new = acc*updated + (1-acc)*original
                        # acc：本地模型全部参数更新后的准确率
                        # 精度高 → 保留更多原始知识，精度低 → 接收更多更新
                        original = current_pm[key].float()
                        updated = updated_fe[key].float()
                        mixed = (1 - acc) * updated + acc * original
                        current_pm[key] = mixed.to(current_pm[key].dtype)
                PMs[node_id] = current_pm

            logging.info(f"  {m_type}: 已将更新后的FE(自适应EMA)分发给客户端 {node_ids}")

        print(f"\n=== FE 分发完成，进入下一轮本地训练 ===")
        
'''完整流程回顾:
      1. 本地训练(更新后的FE): 各客户端在本地数据上训练 + 评估
      2. 组内聚合: 同构客户端的FE按数据量加权聚合
      3. 正向对齐: 聚合FE → Proxy (通过OT矩阵P引导)
      4. Proxy聚合: 服务器聚合各组的Proxy
      5. Proxy分发: 全局Proxy下发至各Leader
      6. 反向对齐: Global Proxy → 组内FE (跨组知识融合)
      7. FE分发: 更新后的FE分发给组内所有客户端
     '''