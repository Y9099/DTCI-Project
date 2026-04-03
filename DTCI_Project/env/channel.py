# env/channel.py
import torch
from config import CONFIG


class PhysicalChannel:
    """车辆移动与瑞利衰落信道模型 - 交由鄂一阳第2周实现"""

    def __init__(self):
        self.V = CONFIG["num_vehicles"]
        self.L = CONFIG["num_rsus"]

    def step_mobility_and_channel(self, batch_size=1):
        """模拟车辆移动与信道变化，返回距离和 SINR"""
        # 返回假数据，保证 Shape =[batch, V, L] 即可
        dist = torch.rand((batch_size, self.V, self.L)) * 500.0  # 距离 0-500米
        sinr = torch.rand((batch_size, self.V, self.L)) * 20.0  # SINR 0-20 dB
        return dist, sinr

    def compute_wireless_transmission_delay(self, data_size: torch.Tensor, sinr: torch.Tensor) -> torch.Tensor:
        """Eq(5): 根据香农定理计算传输延迟，这里返回模拟值 Shape[batch, V]"""
        # 暂时用简单的除法模拟：数据越大延迟越高，信噪比越高延迟越低
        # 加上 1e-3 防止除以 0
        delay = (data_size * 0.001) / (sinr + 1e-3)
        return delay