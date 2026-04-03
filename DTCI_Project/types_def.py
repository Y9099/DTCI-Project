import torch
from dataclasses import dataclass
from config import CONFIG

V = CONFIG["num_vehicles"]
L = CONFIG["num_rsus"]


@dataclass
class MicroState:
    """微观时间尺度的状态空间 st (参考论文 IV.A State Space 定义)"""
    # 1. 物理信道与移动性特征
    sinr: torch.Tensor  # Shape:[batch_size, V, L] - 实时信噪比
    dist: torch.Tensor  # Shape:[batch_size, V, L] - 相对距离

    # 2. 多模态与上下文特征
    kv_cache_size: torch.Tensor  # Shape: [batch_size, V] - 积累的KV Cache大小 S_i^{KV}(t)
    vision_raw_size: torch.Tensor  # Shape: [batch_size, V] - 原始视觉数据大小

    # 3. 宏观预算动态特征 (必须受 GAT 约束)
    rem_gpu: torch.Tensor  # Shape:[batch_size, L] - RSU 剩余计算力 C_j^{rem}(t)
    rem_mem: torch.Tensor  # Shape: [batch_size, L] - RSU 剩余内存 M_j^{rem}(t)
    rem_time: torch.Tensor  # Shape: [batch_size, V] - 剩余安全截止时间


@dataclass
class MicroAction:
    """微观混合动作空间 at"""
    alpha_vision: torch.Tensor  # Shape: [batch_size, V] - 范围 [alpha_min, 1]
    x_mig: torch.Tensor  # Shape: [batch_size, V] - 离散二值 {0, 1}

    # PPO 训练必须记录的对数概率和分布熵
    log_prob_alpha: torch.Tensor = None
    log_prob_x_mig: torch.Tensor = None