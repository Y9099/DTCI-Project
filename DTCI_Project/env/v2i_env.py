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

        # 保存预算上限，Eq.(19) 的显存更新要用
        self.macro_budget_gpu_max = torch.zeros((self.batch_size, self.L))
        self.macro_budget_mem_max = torch.zeros((self.batch_size, self.L))

        # 环境内部状态追踪
        self.current_kv_cache = torch.rand((self.batch_size, self.V)) * 500.0

        # 超参数
        self.fake_vision_raw_size = CONFIG.get("fake_vision_raw_size", 1024.0)
        self.kv_cache_growth = CONFIG.get("kv_cache_growth", 10.0)
        self.prefill_gpu_coeff = CONFIG.get("prefill_gpu_coeff", 1.0)

        # Eq.(13) reward 权重
        self.w_latency = CONFIG.get("reward_weight_latency", 1.0)
        self.w_semantic = CONFIG.get("reward_weight_semantic", 1.0)
        self.w_gpu_penalty = CONFIG.get("reward_weight_gpu_penalty", 1.0)
        self.w_mem_penalty = CONFIG.get("reward_weight_mem_penalty", 1.0)

        self.init_rem_time = CONFIG.get("init_rem_time", 2.0)
        self.slot_duration = CONFIG.get("slot_duration", 1.0)

    def update_macro_budgets(self, c_max: torch.Tensor, m_max: torch.Tensor):
        """接口：宏观预算"""
        self.macro_budget_gpu = c_max.clone()
        self.macro_budget_mem = m_max.clone()
        self.macro_budget_gpu_max = c_max.clone()
        self.macro_budget_mem_max = m_max.clone()

    def reset(self) -> MicroState:
        """初始化环境，并返回初始状态"""
        dist, sinr = self.channel.step_mobility_and_channel(self.batch_size)

        self.current_kv_cache = torch.rand((self.batch_size, self.V)) * 500.0

        return MicroState(
            sinr=sinr,
            dist=dist,
            kv_cache_size=self.current_kv_cache,
            vision_raw_size=torch.ones((self.batch_size, self.V)) * self.fake_vision_raw_size,
            rem_gpu=self.macro_budget_gpu.clone(),   # [B, L]
            rem_mem=self.macro_budget_mem.clone(),   # [B, L]
            rem_time=torch.ones((self.batch_size, self.V)) * self.init_rem_time
        )

    def step(self, action: MicroAction):
        """执行微观时间步，串联全流程"""

        # -------------------------------------------------
        # 1. 通信与压缩阶段
        # 保持 [B, V]
        # -------------------------------------------------
        fake_vision_raw = torch.ones((self.batch_size, self.V)) * self.fake_vision_raw_size
        compressed_size, semantic_loss = self.compressor.prune(
            fake_vision_raw,
            action.alpha_vision
        )
        # compressed_size: [B, V]
        # semantic_loss:   [B, V]

        # -------------------------------------------------
        # 2. 物理信道演进与传输延迟
        # 改成真实 RSU 选择逻辑
        # -------------------------------------------------
        dist, sinr = self.channel.step_mobility_and_channel(self.batch_size)
        # sinr: [B, V, L]

        # 每辆车选择当前 SINR 最好的 RSU
        serving_rsu_idx = torch.argmax(sinr, dim=2)  # [B, V]

        # 取出每辆车对应服务 RSU 的 SINR，保持 [B, V]
        serving_sinr = torch.gather(
            sinr,
            dim=2,
            index=serving_rsu_idx.unsqueeze(-1)
        ).squeeze(-1)  # [B, V]

        t_trans = self.channel.compute_wireless_transmission_delay(
            compressed_size,
            serving_sinr
        )
        # t_trans: [B, V]

        # -------------------------------------------------
        # 3. 端到端与迁移延迟屏障
        # 保持 [B, V]
        # -------------------------------------------------
        t_e2e = self.llm.compute_e2e_latency(
            t_trans,
            self.current_kv_cache,
            action.x_mig
        )
        # t_e2e: [B, V]

        # -------------------------------------------------
        # 4. Eq.(19) 宏观预算动态更新
        #
        # GPU:
        #   C_rem_j(t+1) = C_rem_j(t) - sum_{i in V_j} C_prefill_i
        #
        # MEM:
        #   M_rem_j(t+1) = M_max_j(T) - sum_{i in V_j} S_i^KV(t+1)
        #
        # -------------------------------------------------

        # 4.1 每辆车的 prefill GPU 消耗估计，保持 [B, V]
        c_prefill_hat = compressed_size * self.prefill_gpu_coeff  # [B, V]

        # 4.2 聚合到 RSU，得到 [B, L]
        gpu_cost_per_rsu = torch.zeros(
            (self.batch_size, self.L),
            dtype=c_prefill_hat.dtype,
            device=c_prefill_hat.device
        )
        gpu_cost_per_rsu.scatter_add_(dim=1, index=serving_rsu_idx, src=c_prefill_hat)

        # 4.3 更新 GPU 剩余预算，不允许负数
        raw_rem_gpu_next = self.macro_budget_gpu - gpu_cost_per_rsu   # [B, L]
        gpu_overuse_rsu = torch.relu(-raw_rem_gpu_next)               # [B, L]
        rem_gpu_next = torch.clamp(raw_rem_gpu_next, min=0.0)         # [B, L]

        # 4.4 KV cache 演进，保持 [B, V]
        kv_cache_next = self.current_kv_cache + self.kv_cache_growth  # [B, V]

        # 4.5 聚合 RSU 上的 KV cache 占用，得到 [B, L]
        kv_mem_per_rsu = torch.zeros(
            (self.batch_size, self.L),
            dtype=kv_cache_next.dtype,
            device=kv_cache_next.device
        )
        kv_mem_per_rsu.scatter_add_(dim=1, index=serving_rsu_idx, src=kv_cache_next)

        # 4.6 更新 MEM 剩余预算，不允许负数
        raw_rem_mem_next = self.macro_budget_mem_max - kv_mem_per_rsu  # [B, L]
        mem_overuse_rsu = torch.relu(-raw_rem_mem_next)                # [B, L]
        rem_mem_next = torch.clamp(raw_rem_mem_next, min=0.0)          # [B, L]

        # 4.7 将 RSU 级惩罚映射回车辆级，保持 reward 为 [B, V]
        gpu_penalty_vehicle = torch.gather(
            gpu_overuse_rsu,
            dim=1,
            index=serving_rsu_idx
        )  # [B, V]

        mem_penalty_vehicle = torch.gather(
            mem_overuse_rsu,
            dim=1,
            index=serving_rsu_idx
        )  # [B, V]

        # 4.8 写回环境内部状态
        self.macro_budget_gpu = rem_gpu_next
        self.macro_budget_mem = rem_mem_next
        self.current_kv_cache = kv_cache_next

        # 更新下一个状态
        next_state = MicroState(
            sinr=sinr,
            dist=dist,
            kv_cache_size=self.current_kv_cache,    # [B, V]
            vision_raw_size=fake_vision_raw,        # [B, V]
            rem_gpu=rem_gpu_next,                   # [B, L]
            rem_mem=rem_mem_next,                   # [B, L]
            rem_time=torch.clamp(
                torch.ones((self.batch_size, self.V)) * self.init_rem_time - self.slot_duration,
                min=0.0
            )                                       # [B, V]
        )

        # -------------------------------------------------
        # 5. Eq.(13) Reward
        # 保持 reward 为 [B, V]
        # -------------------------------------------------
        reward = -(
            self.w_latency * t_e2e
            + self.w_semantic * semantic_loss
            + self.w_gpu_penalty * gpu_penalty_vehicle
            + self.w_mem_penalty * mem_penalty_vehicle
        )
        # reward: [B, V]

        done = False
        info = {
            "t_e2e": t_e2e.mean().item(),
            "t_trans": t_trans.mean().item(),
            "semantic_loss": semantic_loss.mean().item(),
            "gpu_overuse": gpu_overuse_rsu.mean().item(),
            "mem_overuse": mem_overuse_rsu.mean().item()
        }
        return next_state, reward, done, info