# modules/compressor.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from config import CONFIG  # <-- 新增：统一从全局配置读取参数


class SemanticCompressor(nn.Module):
    def __init__(self, d_model=256, d_k=64, kappa=5.0):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_k

        # <-- 修改：不再使用写死的默认参数，而是从项目的唯一真理 CONFIG 中获取
        self.alpha_min = CONFIG.get("alpha_min", 0.1)
        self.kappa = kappa

        # 可训练的投影矩阵
        self.W_Q = nn.Linear(d_model, d_k, bias=False)
        self.W_K = nn.Linear(d_model, d_k, bias=False)
        self.W_V = nn.Linear(d_model, d_k, bias=False)

        nn.init.xavier_uniform_(self.W_Q.weight)
        nn.init.xavier_uniform_(self.W_K.weight)
        nn.init.xavier_uniform_(self.W_V.weight)

    def prune(self, vision_tokens_size, alpha_vision, guide_embedding=None, vision_embedding=None):
        batch_size, V = vision_tokens_size.shape
        device = vision_tokens_size.device

        # 如果没有提供 embedding，退化到线性压缩 (优雅降级，完美适配第1-2周空转环境)
        if guide_embedding is None or vision_embedding is None:
            compressed_size = vision_tokens_size * alpha_vision
            semantic_loss = torch.exp(-self.kappa * alpha_vision)
            return compressed_size, semantic_loss

        # 合并 batch 和 V 维度，以便统一处理多车辆并发
        guide_flat = guide_embedding.view(batch_size * V, -1, self.d_model)  # [B*V, N_q, d]
        vision_flat = vision_embedding.view(batch_size * V, -1, self.d_model)  # [B*V, N_v, d]
        alpha_flat = alpha_vision.reshape(-1)  # [B*V]

        # 1. 投影 (公式10)
        Q = self.W_Q(guide_flat)  # [B*V, N_q, d_k]
        K = self.W_K(vision_flat)  # [B*V, N_v, d_k]

        # 2. 交叉注意力得分 (公式11)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)  # [B*V, N_q, N_v]
        A_cross = F.softmax(scores, dim=-1)

        # 3. 聚合重要性：对引导维度取平均
        importance = A_cross.mean(dim=1)  # [B*V, N_v]

        # 4. 确定每个车辆保留的 token 数量，防止探索越界
        N_v = vision_flat.shape[1]
        alpha_clipped = torch.clamp(alpha_flat, self.alpha_min, 1.0)
        k_list = (alpha_clipped * N_v).int().tolist()
        k_list = [max(1, min(k, N_v)) for k in k_list]

        # 5. Top‑k 剪枝，得到压缩后的 token 数量
        compressed_num_flat = torch.tensor(k_list, device=device, dtype=vision_tokens_size.dtype)
        compressed_size = compressed_num_flat.view(batch_size, V)

        # 6. 语义损失 (公式2)
        semantic_loss_flat = torch.exp(-self.kappa * alpha_clipped)
        semantic_loss = semantic_loss_flat.view(batch_size, V)

        return compressed_size, semantic_loss