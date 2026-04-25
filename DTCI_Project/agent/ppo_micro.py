# agent/ppo_micro.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Categorical
from types_def import MicroState
from config import CONFIG


class MicroPPONetwork(nn.Module):
    """微观时间尺度 t 的 PPO Actor-Critic 网络"""

    def __init__(self):
        super().__init__()
        self.V = CONFIG["num_vehicles"]
        self.L = CONFIG["num_rsus"]
        self.alpha_min = CONFIG.get("alpha_min", 0.1)  # 引入下限

        state_dim = (self.V * self.L * 2) + (self.V * 3) + (self.L * 2)

        self.shared_mlp = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )

        self.alpha_mu = nn.Linear(128, self.V)
        self.alpha_sigma = nn.Linear(128, self.V)
        self.mig_logits = nn.Linear(128, self.V * 2)
        self.critic_head = nn.Linear(128, 1)

    def flatten_state(self, state: MicroState) -> torch.Tensor:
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

        # ====== 严格约束动作的物理边界，防止越界造成的概率爆炸 ======
        mu_raw = torch.sigmoid(self.alpha_mu(features))
        mu = mu_raw * (1.0 - self.alpha_min) + self.alpha_min  # 强制映射到 [0.1, 1.0]

        # ====== 提高 sigma 下限至 0.05，防止塌缩成确定性动作 ======
        sigma = F.softplus(self.alpha_sigma(features)) + 0.05
        alpha_dist = Normal(mu, sigma)

        logits = self.mig_logits(features).view(-1, self.V, 2)
        mig_dist = Categorical(logits=logits)

        state_value = self.critic_head(features)

        return alpha_dist, mig_dist, state_value