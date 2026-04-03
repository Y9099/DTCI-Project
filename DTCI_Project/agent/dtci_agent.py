import torch
from agent.ppo_micro import MicroPPOActor
from types_def import MicroState, MicroAction
from config import CONFIG


class DTCIAgent:
    def __init__(self):
        self.actor = MicroPPOActor()
        self.alpha_min = CONFIG["alpha_min"]

    def generate_safe_mask(self, state: MicroState) -> torch.Tensor:
        """
        约束掩码 M(s_t): 如果车辆累积的 KV cache 加上当前的 Backhaul 负载超过带宽，
        则掩码该车辆的迁移选项，强制其本地重计算。
        返回 Shape: [batch, V] (1代表允许迁移，0代表禁止并强制本地重算)
        """
        # 这是一个简化版逻辑，检查回程带宽 (论文 C6 约束)
        batch_size = state.kv_cache_size.shape[0]
        V = CONFIG["num_vehicles"]
        mask = torch.ones((batch_size, V))

        # 如果某车 KV Cache > 500，且剩余回传容量不足，则禁止迁移
        # 这里仅写伪逻辑，具体阈值需跑起来后调
        for b in range(batch_size):
            if torch.sum(state.kv_cache_size[b]) > CONFIG["backhaul_capacity"]:
                # 简单：把 KV cache 最大的车的 mask 置为 0
                max_idx = torch.argmax(state.kv_cache_size[b])
                mask[b, max_idx] = 0.0
        return mask

    def select_action_with_mask(self, state: MicroState) -> MicroAction:
        alpha_dist, mig_dist = self.actor(state)

        # 1. 采样 alpha 并截断到 [alpha_min, 1]
        alpha = alpha_dist.sample()
        alpha = torch.clamp(alpha, min=self.alpha_min, max=1.0)

        # 2. 采样离散动作并应用掩码 (公式20)
        x_mig_raw = mig_dist.sample()  # [batch, V]
        mask = self.generate_safe_mask(state)
        x_mig_safe = x_mig_raw * mask  # Mask 为 0 的地方，x_mig 强制变为 0 (重计算)

        return MicroAction(
            alpha_vision=alpha,
            x_mig=x_mig_safe,
            log_prob_alpha=alpha_dist.log_prob(alpha),
            log_prob_x_mig=mig_dist.log_prob(x_mig_safe)
        )