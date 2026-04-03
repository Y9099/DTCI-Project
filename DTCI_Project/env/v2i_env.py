# env/v2i_env.py
import gym
import torch
from config import CONFIG
from types_def import MicroState, MicroAction
from env.channel import PhysicalChannel
from modules.compressor import SemanticCompressor
from modules.llm_engine import EdgeMLLMEngine


class VehicularMLLMEnv(gym.Env):
    """强化学习主环境骨架"""

    def __init__(self):
        super().__init__()
        self.batch_size = CONFIG["batch_size"]
        self.V = CONFIG["num_vehicles"]
        self.L = CONFIG["num_rsus"]

        # 实例化子模块
        self.channel = PhysicalChannel()
        self.compressor = SemanticCompressor()
        self.llm = EdgeMLLMEngine()

        # 宏观预算寄存器 (由 GAT 写入)
        self.macro_budget_gpu = torch.zeros((self.batch_size, self.L))
        self.macro_budget_mem = torch.zeros((self.batch_size, self.L))

        # 环境内部状态追踪
        self.current_kv_cache = torch.rand((self.batch_size, self.V)) * 500.0

    def update_macro_budgets(self, c_max: torch.Tensor, m_max: torch.Tensor):
        """接口：宏观预算"""
        self.macro_budget_gpu = c_max
        self.macro_budget_mem = m_max

    def reset(self) -> MicroState:
        """初始化环境，并返回初始状态"""
        dist, sinr = self.channel.step_mobility_and_channel(self.batch_size)

        return MicroState(
            sinr=sinr,
            dist=dist,
            kv_cache_size=self.current_kv_cache,
            vision_raw_size=torch.ones((self.batch_size, self.V)) * 1024.0,  # 假设初始图片大小1024
            rem_gpu=self.macro_budget_gpu.clone(),
            rem_mem=self.macro_budget_mem.clone(),
            rem_time=torch.ones((self.batch_size, self.V)) * 2.0  # 假定剩余期限 2.0秒
        )

    def step(self, action: MicroAction):
        """执行微观时间步，串联全流程"""
        # 1. 通信与压缩阶段
        fake_vision_raw = torch.ones((self.batch_size, self.V)) * 1024.0
        compressed_size, semantic_loss = self.compressor.prune(fake_vision_raw, action.alpha_vision)

        # 2. 计算物理传输延迟
        dist, sinr = self.channel.step_mobility_and_channel(self.batch_size)
        t_trans = self.channel.compute_wireless_transmission_delay(compressed_size, sinr[:, :, 0])

        # 3. 计算端到端延迟
        t_e2e = self.llm.compute_e2e_latency(t_trans, self.current_kv_cache, action.x_mig)

        # 4. 模拟 Eq(19) 宏观预算扣除
        rem_gpu_next = self.macro_budget_gpu - torch.sum(action.alpha_vision, dim=1, keepdim=True) * 100
        rem_mem_next = self.macro_budget_mem - torch.sum(self.current_kv_cache, dim=1, keepdim=True)

        # 更新下一个状态
        next_state = MicroState(
            sinr=sinr, dist=dist,
            kv_cache_size=self.current_kv_cache + 10.0,  # 假设 KV cache 每次推演增加 10
            vision_raw_size=fake_vision_raw,
            rem_gpu=rem_gpu_next,
            rem_mem=rem_mem_next,
            rem_time=torch.ones((self.batch_size, self.V))
        )

        # 5. Eq(13) 计算复合 Reward：负的延迟和语义损失
        reward = -1.0 * (torch.sum(t_e2e, dim=1) + torch.sum(semantic_loss, dim=1))

        done = False
        info = {"t_e2e": t_e2e.mean().item()}
        return next_state, reward, done, info