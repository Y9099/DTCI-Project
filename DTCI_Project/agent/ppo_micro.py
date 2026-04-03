# agent/ppo_micro.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Categorical
from types_def import MicroState
from config import CONFIG


class MicroPPOActor(nn.Module):
    """微观时间尺度 t 的 PPO Actor 网络 (Eq. 17, 18)"""

    def __init__(self):
        super().__init__()
        self.V = CONFIG["num_vehicles"]
        self.L = CONFIG["num_rsus"]

        # 计算 state 平铺后的总维度
        state_dim = (self.V * self.L * 2) + (self.V * 3) + (self.L * 2)

        self.shared_mlp = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        # 连续动作分支 (视觉压缩率 Alpha)
        self.alpha_mu = nn.Linear(128, self.V)
        self.alpha_sigma = nn.Linear(128, self.V)

        # 离散动作分支 (KV Cache迁移 X_mig)
        self.mig_logits = nn.Linear(128, self.V * 2)

    def flatten_state(self, state: MicroState) -> torch.Tensor:
        """把字典形式的状态平铺为一维向量，供 MLP 处理"""
        batch_size = state.sinr.shape[0]
        components = [
            state.sinr.view(batch_size, -1),
            state.dist.view(batch_size, -1),
            state.kv_cache_size.view(batch_size, -1),
            state.vision_raw_size.view(batch_size, -1),
            state.rem_gpu.view(batch_size, -1),
            state.rem_mem.view(batch_size, -1),
            state.rem_time.view(batch_size, -1)
        ]
        return torch.cat(components, dim=1)

    def forward(self, state: MicroState):
        x = self.flatten_state(state)
        features = self.shared_mlp(x)

        # 构造 Alpha 的正态分布
        mu = torch.sigmoid(self.alpha_mu(features))  # 均值在 (0, 1) 之间
        sigma = F.softplus(self.alpha_sigma(features)) + 1e-4
        alpha_dist = Normal(mu, sigma)

        # 构造迁移决策的类别分布 (0 或者是 1)
        logits = self.mig_logits(features).view(-1, self.V, 2)
        mig_dist = Categorical(logits=logits)

        return alpha_dist, mig_dist