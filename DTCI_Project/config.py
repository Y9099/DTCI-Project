# config.py
# 论文 Table I 及算法核心超参数配置

CONFIG = {
    # 物理网络参数 (Table I)
    "num_vehicles": 9,  # |V| 车辆数
    "num_rsus": 3,  # |L| 边缘服务器 (RSU) 数
    "vehicle_antennas": 8,  # N 车辆天线数
    "rsu_antennas": 16,  # M RSU天线数
    "bandwidth_mhz": 10,  # B = 10 MHz
    "path_loss_ref": -60,  # rho_0 = -60 dB
    "path_loss_exp": 2.0,  # alpha = 2.0
    "noise_psd": -174,  # 噪声功率谱密度 dBm/Hz
    "sensing_sinr_thresh": 2,  # dB
    "vehicle_max_power": 30,  # dBm

    # 算法与系统超参数
    "alpha_min": 0.1,  # 连续视觉压缩下限 alpha_{min}
    "backhaul_capacity": 1000,  # B_{backhaul} 回程链路最大容量 (MB/s)
    "micro_slot_dt": 0.05,  # 微观时间尺度 t = 50ms

    # 训练与测试张量维度参数
    "batch_size": 1,  # PPO 环境交互默认的 Batch Size
}