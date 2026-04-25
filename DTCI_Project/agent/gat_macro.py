# agent/gat_macro.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import CONFIG


class GATLayer(nn.Module):
    """单头图注意力层 (严格对应论文 Eq. 15, 16)"""

    def __init__(self, in_features, out_features, alpha=0.2):
        super(GATLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha

        # 线性特征映射矩阵 W^{(k)}
        self.W = nn.Linear(in_features, out_features, bias=False)
        # 注意力计算向量 a^{(k)}
        self.a = nn.Parameter(torch.empty(size=(2 * out_features, 1)))
        self.leakyrelu = nn.LeakyReLU(self.alpha)

        # 初始化参数
        nn.init.xavier_uniform_(self.W.weight.data, gain=1.414)
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

    def forward(self, h: torch.Tensor, adj: torch.Tensor):
        """
        :param h: 节点特征矩阵 Shape [Batch, L, in_features]
        :param adj: 邻接矩阵 Shape [Batch, L, L]
        """
        B, L, _ = h.shape
        Wh = self.W(h)  # [Batch, L, out_features]

        # 构造节点对 [Wh_i || Wh_j]
        Wh_repeat1 = Wh.unsqueeze(2).repeat(1, 1, L, 1)  # [Batch, L, L, out_features]
        Wh_repeat2 = Wh.unsqueeze(1).repeat(1, L, 1, 1)  # [Batch, L, L, out_features]
        a_input = torch.cat([Wh_repeat1, Wh_repeat2], dim=-1)  # [Batch, L, L, 2*out_features]

        # 计算注意力得分 (未经过 Softmax 的 e_ij)
        e = self.leakyrelu(torch.matmul(a_input, self.a).squeeze(-1))  # [Batch, L, L]

        # 使用邻接矩阵 Masking：没有连接的边赋一个极小的值 (-9e15)
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)

        # 归一化注意力系数 beta_{ij}^{(k)} (公式 16)
        attention = F.softmax(attention, dim=-1)

        # 聚合邻居特征 (公式 15)
        h_prime = torch.matmul(attention, Wh)  # [Batch, L, out_features]
        return F.elu(h_prime)


class MultiHeadGATLayer(nn.Module):
    """多头图注意力机制"""

    def __init__(self, in_features, out_features, num_heads, alpha=0.2):
        super(MultiHeadGATLayer, self).__init__()
        # 实例化多个独立并行的单头 GAT
        self.heads = nn.ModuleList([GATLayer(in_features, out_features, alpha) for _ in range(num_heads)])

    def forward(self, h, adj):
        # 拼接所有头的输出: ||_{k=1}^{K} h_i^{(k)}
        head_outputs = [head(h, adj) for head in self.heads]
        return torch.cat(head_outputs, dim=-1)  # [Batch, L, num_heads * out_features]


class MacroGATProvisioner(nn.Module):
    """宏观时间尺度 T 的图注意力网络分配器 (GAT)"""

    def __init__(self, node_feature_dim=16, hidden_dim=32, num_heads=4):
        super(MacroGATProvisioner, self).__init__()
        self.L = CONFIG["num_rsus"]

        # 多头图注意力层 (输入维度 -> 隐藏维度)
        self.gat_layer = MultiHeadGATLayer(node_feature_dim, hidden_dim, num_heads)

        # 经过多头拼接后，特征维度变为 hidden_dim * num_heads
        concat_dim = hidden_dim * num_heads

        # 用于输出物理资源上限的 MLP 预测头
        self.gpu_head = nn.Sequential(
            nn.Linear(concat_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.mem_head = nn.Sequential(
            nn.Linear(concat_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, rsu_features: torch.Tensor, adj_matrix: torch.Tensor):
        """
        :param rsu_features: 宏观图节点特征 [Batch, L, feature_dim] (如各RSU区域的车辆密度、平均信噪比)
        :param adj_matrix: RSU拓扑邻接矩阵[Batch, L, L]
        :return c_max, m_max: RSU物理资源分配上限 [Batch, L]
        """
        # 1. 提取图拓扑特征
        x = self.gat_layer(rsu_features, adj_matrix)  # [Batch, L, concat_dim]

        # 2. 预测并映射到实际物理资源范围
        # Sigmoid 保证输出在[0, 1] 之间，乘以最大系数转化为真实物理容量
        # 假定单个 RSU 的系统最大算力池为 20000.0 GFLOPs
        # 假定单个 RSU 的系统最大显存池为 100000.0 MB
        max_gpu_capacity = 20000.0
        max_mem_capacity = 100000.0

        c_max = torch.sigmoid(self.gpu_head(x)).squeeze(-1) * max_gpu_capacity
        m_max = torch.sigmoid(self.mem_head(x)).squeeze(-1) * max_mem_capacity

        # 保证分配下去的预算有一个安全底线，防止分配出 0 预算导致整个微观系统瞬间崩溃
        c_max = torch.clamp(c_max, min=1000.0)
        m_max = torch.clamp(m_max, min=5000.0)

        return c_max, m_max