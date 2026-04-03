# main.py
import torch
from agent.gat_macro import MacroGATProvisioner
from agent.dtci_agent import DTCIAgent
from env.v2i_env import VehicularMLLMEnv
from config import CONFIG


def test_pipeline():
    print("=== 开始初始化双时间尺度 DTCI 系统 ===")

    # 初始化三个核心组件
    env = VehicularMLLMEnv()
    macro_gat = MacroGATProvisioner()
    micro_agent = DTCIAgent()

    # ==========================================
    # 1. 模拟宏观时间尺度 T 的动作
    # ==========================================
    print("\n[Macro-T] 正在通过 GAT 分配全局 RSU 预算...")
    batch_size = CONFIG["batch_size"]
    L = CONFIG["num_rsus"]

    # 伪造宏观图拓扑输入
    fake_rsu_features = torch.rand((batch_size, L, 16))
    fake_adj_matrix = torch.eye(L).unsqueeze(0).repeat(batch_size, 1, 1)

    # GAT 预测上限
    c_max, m_max = macro_gat(fake_rsu_features, fake_adj_matrix)
    print(f" -> 分配 GPU 算力上限 Shape: {c_max.shape}, 数值预览: {c_max[0].detach().numpy()}")
    print(f" -> 分配 KV 显存上限 Shape: {m_max.shape}, 数值预览: {m_max[0].detach().numpy()}")

    # 下发给环境
    env.update_macro_budgets(c_max, m_max)

    # ==========================================
    # 2. 模拟微观时间尺度 t 的连续动作闭环
    # ==========================================
    state = env.reset()  # 这里的 state 绝对不会是 None 了
    print("\n[Micro-t] 开始微观 PPO 强化学习闭环...")

    for t in range(1, 6):  # 跑 5 个 time slot 测试
        print(f"\n--- Time Slot {t} ---")

        # PPO 智能体根据状态做出动作，并经过安全掩码裁剪
        action = micro_agent.select_action_with_mask(state)

        print(f"动作 - 视觉压缩率 Alpha : {action.alpha_vision.detach().numpy()}")
        print(f"动作 - KV 迁移决策 X_mig: {action.x_mig.detach().numpy()}")

        # 环境根据动作推演物理规律，返回新状态和奖励
        next_state, reward, done, info = env.step(action)

        print(f"环境反馈 - Reward: {reward.mean().item():.4f}, 平均端到端延迟: {info['t_e2e']:.4f}")

        # 更新状态，进入下一个循环
        state = next_state

    print("\n=== 测试通过：系统全链路张量流转正常，无 Shape 错误！ ===")


if __name__ == "__main__":
    test_pipeline()