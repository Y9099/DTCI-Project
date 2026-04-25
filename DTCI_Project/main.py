# main.py
import torch
import torch.optim as optim
import time
from agent.gat_macro import MacroGATProvisioner
from agent.dtci_agent import DTCIAgent
from env.v2i_env import VehicularMLLMEnv
from config import CONFIG


def build_macro_graph(state, num_rsus, feature_dim=16):
    """
    动态提取宏观图特征：根据微观环境的实时状态，统计各 RSU 的负载和车流密度
    """
    batch_size = state.sinr.shape[0]
    V = state.sinr.shape[1]
    L = num_rsus

    # 初始化节点特征和邻接矩阵
    rsu_features = torch.zeros((batch_size, L, feature_dim), device=state.sinr.device)
    # 假设 RSU 之间是完全连通的物理拓扑 (主干网互联)
    adj_matrix = torch.ones((batch_size, L, L), device=state.sinr.device)

    # 找到每辆车当前连接的 RSU
    serving_rsu_idx = torch.argmax(state.sinr, dim=2)  # [B, V]

    for b in range(batch_size):
        for v in range(V):
            rsu_id = serving_rsu_idx[b, v]
            # 特征 0: 车辆连接数 (负载密度)
            rsu_features[b, rsu_id, 0] += 1.0
            # 特征 1: 累计信噪比 (后续求平均)
            rsu_features[b, rsu_id, 1] += state.sinr[b, v, rsu_id]
            # 特征 2: 累计历史 KV Cache 积压量
            rsu_features[b, rsu_id, 2] += state.kv_cache_size[b, v]

        # 计算平均值并进行简单的归一化，防止数值过大干扰 GAT
        for l in range(L):
            count = rsu_features[b, l, 0]
            if count > 0:
                rsu_features[b, l, 1] /= (count * 20.0)  # 假设最大SINR约20，归一化
                rsu_features[b, l, 2] /= (count * 1000.0)  # 归一化 KV 缓存特征

            # 特征 0 (车辆数) 归一化
            rsu_features[b, l, 0] /= V

    return rsu_features, adj_matrix


def train_dual_timescale_loop():
    print("=====================================================")
    print("双时间尺度联合训练 (Algorithm 1)")
    print("=====================================================")

    # 1. 实例化核心组件
    env = VehicularMLLMEnv()
    macro_gat = MacroGATProvisioner()
    micro_agent = DTCIAgent()

    # 为 GAT 也准备一个优化器 (为后续联合反向传播做准备)
    gat_optimizer = optim.Adam(macro_gat.parameters(), lr=1e-3)

    L = CONFIG["num_rsus"]

    # ==========================================
    # 2. 双时间尺度嵌套训练主循环
    # ==========================================
    MAX_EPISODES = 100  # 总回合数
    MACRO_PERIODS_T = 4  # 每个 Episode 经历几个宏观周期 T
    MICRO_STEPS_t = 15  # 每个宏观周期内包含几个微观时隙 t

    print(f"\n每个 Episode 经历 {MACRO_PERIODS_T} 个宏观周期 T，每个宏观周期内包含 {MICRO_STEPS_t} 个微观时隙 t")
    start_time = time.time()

    for episode in range(MAX_EPISODES):
        state = env.reset()
        episode_reward_sum = 0.0

        # 记录整个大回合的宏观数据，用于 GAT 监控
        ep_gpu_overuse = 0.0
        ep_mem_overuse = 0.0

        # 【大齿轮】：宏观时间尺度 T
        for T in range(MACRO_PERIODS_T):

            # --- 步骤 1：宏观图构建与资源分配 ---
            rsu_features, adj_matrix = build_macro_graph(state, L)

            # GAT 前向传播，得出最新的全局上限
            c_max, m_max = macro_gat(rsu_features, adj_matrix)

            # 把新的预算下发给物理环境
            env.update_macro_budgets(c_max, m_max)

            macro_reward_sum = 0.0

            # 【小齿轮】：微观时间尺度 t (应对信道快衰落)
            for t in range(MICRO_STEPS_t):
                # PPO 智能体感知微观环境
                action, log_probs, value = micro_agent.select_action_with_mask(state)

                # 物理世界推演
                next_state, reward, done, info = env.step(action)

                # 记录记忆
                micro_agent.store_transition(state, action, reward, log_probs, value, done)

                macro_reward_sum += reward.sum().item()
                ep_gpu_overuse += info["gpu_overuse"]
                ep_mem_overuse += info["mem_overuse"]
                state = next_state

            # 一个宏观周期 T 结束，微观 PPO 累积了足够的 Batch 数据，执行反向传播！
            micro_agent.update()

            episode_reward_sum += macro_reward_sum

            # --- 步骤 2：宏观 GAT 的联合反向传播 (雏形) ---
            # 逻辑：如果 GAT 分配的预算导致下面微观环境超载被狂罚（macro_reward极低），
            # 我们可以将微观奖励作为信号，指导 GAT 调整分配策略。
            # 为了第一步平稳过渡，我们用 L2 正则化约束 GAT 的激进分配，后续可接入强化学习梯度
            gat_loss = (c_max.mean() * 0.001) + (m_max.mean() * 0.001)  # 鼓励节约资源

            gat_optimizer.zero_grad()
            gat_loss.backward()
            gat_optimizer.step()

        # --- 打印训练日志 ---
        if (episode + 1) % 5 == 0:
            avg_e2e = info["t_e2e"]
            avg_sem = info["semantic_loss"]

            print(f"Episode {episode + 1:3d}/{MAX_EPISODES} | "
                  f"总奖惩: {episode_reward_sum:7.1f} | "
                  f"端到端延迟: {avg_e2e:.3f}s | 语义损失: {avg_sem:.3f} | "
                  f"全周期GPU超载: {ep_gpu_overuse:.1f}")

    end_time = time.time()
    print(f"\n双时间尺度联合训练完成，总耗时: {end_time - start_time:.2f} 秒。")


if __name__ == "__main__":
    train_dual_timescale_loop()