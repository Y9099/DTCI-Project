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

    # 环境与奖励超参数
    "fake_vision_raw_size": 1024.0,  # 假定的原始视觉特征大小
    "kv_cache_growth": 10.0,  # 每次交互 KV cache 的增长量
    "prefill_gpu_coeff": 1.0,  # prefill 阶段的 GPU 消耗系数
    "slot_duration": 0.05,  # 微观时间步的时长 (50ms)
    "init_rem_time": 2.0,  # 车辆任务的初始截止时间 (2.0s)

    # 奖励函数权重
    "reward_weight_latency": 1.0,  # 端到端延迟的惩罚权重
    "reward_weight_semantic": 1.0,  # 语义损失的惩罚权重
    "reward_weight_gpu_penalty": 5.0,  # GPU 超载的惩罚权重 (可设高一点防止超载)
    "reward_weight_mem_penalty": 5.0,  # 内存 超载的惩罚权重

    # M-LLM 引擎计算与回程网络超参数
    "backhaul_bps": 8e9,                # 有线回传带宽 (约 8 Gbps，对应 1000 MB/s)
    "token_bits": 16384.0,              # 单个 Token 的比特数 (假设 1024维 FP16 特征)
    "theta1": 1e-6,                     # 大模型 FFN 层线性计算系数 (论文公式 6, 7)
    "theta2": 1e-9,                     # 大模型 Attention 层二次方计算系数 (论文公式 6, 7)
    "gpu_compute": 1e12,                # 边缘服务器算力评估值 (1 TFLOP/s)
    "kv_size_to_token_ratio": 10.0,     # KV Cache 体积映射为 Token 数量的比例系数
}