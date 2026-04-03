import torch
import torch.nn as nn
from config import CONFIG

class MacroGATProvisioner(nn.Module):
    def __init__(self, node_feature_dim=16, hidden_dim=64):
        super().__init__()
        self.L = CONFIG["num_rsus"]
        # 暂时用简单的线性层代替 GAT 的消息传递，保证通道跑通
        self.fake_gat_layer = nn.Linear(node_feature_dim, hidden_dim)
        self.gpu_head = nn.Linear(hidden_dim, 1)
        self.mem_head = nn.Linear(hidden_dim, 1)

    def forward(self, rsu_features: torch.Tensor, adj_matrix: torch.Tensor):
        """
        :param rsu_features: Shape [L, node_feature_dim] (宏观节点特征，如车流密度)
        :param adj_matrix: Shape [L, L] (邻接矩阵)
        :return c_max, m_max: Shape [L], [L] (分配的GPU和内存上限)
        """
        x = torch.relu(self.fake_gat_layer(rsu_features))
        c_max = torch.sigmoid(self.gpu_head(x)).squeeze(-1) * 10000 # 映射到一定范围
        m_max = torch.sigmoid(self.mem_head(x)).squeeze(-1) * 50000
        return c_max, m_max