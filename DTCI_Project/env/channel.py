# env/channel.py
import torch
import math
from config import CONFIG


class PhysicalChannel:
    """车辆移动与瑞利衰落信道模型 - 交由鄂一阳第2周实现"""

    def __init__(self):
        self.V = CONFIG["num_vehicles"]
        self.L = CONFIG["num_rsus"]

        self.N = CONFIG["vehicle_antennas"]  # 车辆发射天线数
        self.M = CONFIG["rsu_antennas"]  # RSU接收天线数
        self.B = CONFIG["bandwidth_mhz"] * 1e6  # 带宽(Hz)
        self.alpha_pl = CONFIG["path_loss_exp"]
        self.slot_dt = CONFIG["micro_slot_dt"]

        # 路径损耗与功率参数（dB转线性值）
        self.rho0_linear = 10 ** (CONFIG["path_loss_ref"] / 10)

        # vehicle_max_power = 30 dBm -> mW
        self.tx_power_mw = 10 ** (CONFIG["vehicle_max_power"] / 10)

        # noise_psd = -174 dBm/Hz -> mW/Hz
        self.noise_psd_mw_hz = 10 ** (CONFIG["noise_psd"] / 10)
        self.noise_power_mw = self.noise_psd_mw_hz * self.B

        # 初始化车辆与RSU二维坐标
        self.vehicle_pos = torch.rand((self.V, 2), dtype=torch.float32) * 500.0  # 车辆分布在0-500m区域

        if self.L == 1:
            rsu_x = torch.tensor([250.0], dtype=torch.float32)
        else:
            rsu_x = torch.linspace(100.0, 400.0, steps=self.L)
        rsu_y = torch.linspace(100.0, 400.0, steps=self.L)
        self.rsu_pos = torch.stack([rsu_x, rsu_y], dim=1)  # [L, 2]

    def step_mobility_and_channel(self, batch_size=1):
        """模拟车辆移动与信道变化，返回距离和 SINR"""
        # ====================== 1. 车辆移动性模拟======================
        max_step = 120 / 3.6 * self.slot_dt  # 0-120km/h → 50ms步长约0~1.67m
        move_step = (torch.rand_like(self.vehicle_pos) - 0.5) * 2 * max_step
        self.vehicle_pos = torch.clamp(self.vehicle_pos + move_step, min=0.0, max=500.0)

        # 计算距离矩阵 [batch, V, L]
        veh = self.vehicle_pos.unsqueeze(0).repeat(batch_size, 1, 1)  # [B,V,2]
        rsu = self.rsu_pos.unsqueeze(0).repeat(batch_size, 1, 1)  # [B,L,2]
        dist = torch.cdist(veh, rsu)  # [B,V,L]

        # ====================== 2. 论文公式(4)：MIMO瑞利衰落信道矩阵 ======================
        dist_safe = torch.clamp(dist, min=1.0)
        path_loss = self.rho0_linear * (dist_safe ** (-self.alpha_pl))  # [B,V,L]

        # 瑞利衰落分量：\tilde{H} ~ CN(0,1)
        h_real = torch.randn((batch_size, self.V, self.L, self.M, self.N), dtype=torch.float32)
        h_imag = torch.randn((batch_size, self.V, self.L, self.M, self.N), dtype=torch.float32)
        h_rayleigh = (h_real + 1j * h_imag) / math.sqrt(2.0)  # 标准复高斯

        H = torch.sqrt(path_loss).unsqueeze(-1).unsqueeze(-1) * h_rayleigh  # [B,V,L,M,N]

        # ====================== 3. 论文公式(3)：基于矩阵乘法的等效SINR计算 ======================
        ones_m = torch.ones((batch_size, self.V, self.L, self.M, 1), dtype=torch.cfloat)
        g = torch.matmul(H.conj().transpose(-1, -2), ones_m)  # [B,V,L,N,1]

        g_norm = torch.linalg.norm(g, dim=-2, keepdim=True).clamp(min=1e-12)
        w = g / g_norm  # [B,V,L,N,1]

        # ---- 3.2 构造有用信号协方差矩阵 S_{i,j} = P * H w w^H H^H ----
        Hw = torch.matmul(H, w)  # [B,V,L,M,1]
        signal_cov = self.tx_power_mw * torch.matmul(Hw, Hw.conj().transpose(-1, -2))  # [B,V,L,M,M]

        # ---- 3.3 构造干扰+噪声协方差矩阵 D_{i,j} = sum_{v!=i} S_{v,j} + sigma^2 I ----
        I_M = torch.eye(self.M, dtype=torch.cfloat).view(1, 1, 1, self.M, self.M)

        # 按车辆维度求和：同一RSU上的所有车辆总协方差
        total_cov_per_rsu = signal_cov.sum(dim=1, keepdim=True)  # [B,1,L,M,M]

        # 对每个车辆，减去自身就是干扰项
        interference_cov = total_cov_per_rsu - signal_cov  # [B,V,L,M,M]

        D = interference_cov + self.noise_power_mw * I_M  # [B,V,L,M,M]

        # ---- 3.4 计算等效 SINR 标量 ----
        # 论文式(3)结构：H^H w w^H H D^{-1}
        D_inv = torch.linalg.inv(D)  # [B,V,L,M,M]
        sinr_matrix = torch.matmul(signal_cov, D_inv)  # [B,V,L,M,M]
        sinr_linear = torch.real(torch.diagonal(sinr_matrix, dim1=-2, dim2=-1).sum(dim=-1))  # [B,V,L]

        sinr_linear = torch.clamp(sinr_linear, min=1e-12)
        sinr = 10 * torch.log10(sinr_linear)  # 转dB

        return dist, sinr


    def compute_wireless_transmission_delay(self, data_size: torch.Tensor, sinr: torch.Tensor) -> torch.Tensor:
        """Eq(5): 根据香农定理计算传输延迟，这里返回模拟值 Shape[batch, V]"""
        # ====================== 论文公式(5)：香农定理延迟计算 ======================
        if sinr.dim() == 3:
            sinr_linear = 10 ** (sinr / 10)
            eff_sinr = sinr_linear.max(dim=2)[0]  # [batch, V]
        elif sinr.dim() == 2:
            eff_sinr = 10 ** (sinr / 10)  # [batch, V]
        else:
            raise ValueError(f"sinr shape must be [batch,V,L] or [batch,V], got {sinr.shape}")

        # 2. 信道容量：C = B * log2(1 + SINR)
        # 由于当前框架输出的是等效标量SINR，因此采用单流Shannon形式
        capacity_bps = self.B * torch.log2(1.0 + eff_sinr)

        # 3. 数据量转换：MB → bit
        data_size_bit = data_size * CONFIG.get("token_bits", 16384.0)  # 16384:token_bit_size

        # 4. 延迟 = 数据量 / 容量
        delay = data_size_bit / torch.clamp(capacity_bps, min=1e-12)

        return delay