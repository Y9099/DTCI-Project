# modules/llm_engine.py
import torch
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))
from config import CONFIG


class EdgeMLLMEngine:
    def __init__(self):
        # 统一从 CONFIG 获取参数，保持全局唯一控制权
        self.backhaul_bps = CONFIG.get("backhaul_bps", 8e9)  # 回程带宽 (bps)
        self.token_bits = CONFIG.get("token_bits", 16384)  # 每 token 比特数 (对齐一阳的物理引擎)
        self.theta1 = CONFIG.get("theta1", 1e-6)  # FFN 系数
        self.theta2 = CONFIG.get("theta2", 1e-9)  # Attention 系数
        self.gpu_compute = CONFIG.get("gpu_compute", 1e12)  # GPU 算力 (FLOP/s)
        self.kv_size_to_token_ratio = CONFIG.get("kv_size_to_token_ratio", 10.0)
        self.V = CONFIG["num_vehicles"]

    def migration_latency(self, kv_cache_tokens):
        # 有线迁移延迟 (秒)
        data_bits = kv_cache_tokens * self.token_bits
        return data_bits / self.backhaul_bps

    def inc_prefill_latency(self, new_tokens, cached_tokens, allocated_compute=None):
        # 增量预填充延迟，公式 (6)
        if allocated_compute is None:
            allocated_compute = self.gpu_compute
        flops = (self.theta1 * new_tokens +
                 self.theta2 * new_tokens * (new_tokens + cached_tokens))
        return flops / allocated_compute

    def recomp_prefill_latency(self, new_tokens, cached_tokens, allocated_compute=None):
        # 完全重计算延迟，公式 (7)
        if allocated_compute is None:
            allocated_compute = self.gpu_compute
        total = new_tokens + cached_tokens
        flops = self.theta1 * total + self.theta2 * total * total
        return flops / allocated_compute

    def decode_latency(self, output_tokens, allocated_compute=None):
        # 解码延迟
        if allocated_compute is None:
            allocated_compute = self.gpu_compute
        return self.theta1 * output_tokens / allocated_compute

    def compute_e2e_latency(self, t_trans, kv_cache_size, x_mig, new_tokens=None, cached_tokens=None, output_tokens=10,
                            allocated_compute=None):
        batch_size = t_trans.shape[0]
        device = t_trans.device

        # 1. KV Cache 大小 → Token数映射
        kv_cache_tokens = kv_cache_size / self.kv_size_to_token_ratio

        # 2. 处理默认值
        if new_tokens is None:
            new_tokens = kv_cache_tokens
        if cached_tokens is None:
            cached_tokens = kv_cache_tokens
        if allocated_compute is None:
            allocated_compute = self.gpu_compute

        # 3. 计算迁移延迟
        t_mig = self.migration_latency(kv_cache_tokens)  # [batch, V]

        # 4. 计算两种预填充延迟
        t_inc = self.inc_prefill_latency(new_tokens, cached_tokens, allocated_compute)
        t_recomp = self.recomp_prefill_latency(new_tokens, cached_tokens, allocated_compute)

        # 5. 解码延迟
        t_decode = self.decode_latency(output_tokens, allocated_compute)
        t_decode = t_decode * torch.ones((batch_size, self.V), device=device)

        # 6. 同步屏障 + 端到端延迟计算（公式8）
        # 使用 torch.maximum 计算两个 Tensor 的逐元素最大值，更加严谨
        sync = torch.where(x_mig == 1, torch.maximum(t_trans, t_mig), t_trans)
        prefill = torch.where(x_mig == 1, t_inc, t_recomp)

        t_e2e = sync + prefill + t_decode

        return t_e2e