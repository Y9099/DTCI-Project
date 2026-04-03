# modules/llm_engine.py
import torch


class EdgeMLLMEngine:
    """M-LLM 推理延迟与上下文迁移模拟 - 交由龙硕第2周实现内部逻辑"""

    def __init__(self):
        self.B_backhaul = 1000.0  # 有线回传速率

    def compute_e2e_latency(self, t_trans_wireless: torch.Tensor, kv_size: torch.Tensor,
                            x_mig: torch.Tensor) -> torch.Tensor:
        """
        严格实现论文 Eq(8): 包含最大值同步屏障的端到端延迟
        :param t_trans_wireless: 无线传输压缩特征的延迟 [batch, V]
        :param kv_size: 需要迁移的 KV Cache 大小 [batch, V]
        :param x_mig: 迁移决策 {0, 1} 的张量 [batch, V]
        """
        # 有线回传延迟
        t_mig_backhaul = kv_size / self.B_backhaul

        # 伪造增量 prefill 和 完整重算 latency
        t_inc = torch.ones_like(t_trans_wireless) * 0.1  # 假定增量需要 0.1s
        t_recomp = torch.ones_like(t_trans_wireless) * 1.5  # 假定完整重算需要 1.5s
        t_decode = torch.ones_like(t_trans_wireless) * 0.5  # 假定解码需要 0.5s

        # Eq(8) 核心屏障逻辑：
        # 如果 x_mig=1，必须等 wireless 和 backhaul 两个流都到达后才能 prefill (取 max)
        latency_mig = torch.max(t_trans_wireless, t_mig_backhaul) + t_inc
        # 如果 x_mig=0，放弃迁移回传，直接基于到达的 wireless 数据做完整重算
        latency_recomp = t_trans_wireless + t_recomp

        # 最终延迟 (利用 x_mig 作为掩码进行二选一)
        t_e2e = x_mig * latency_mig + (1.0 - x_mig) * latency_recomp + t_decode
        return t_e2e