# modules/compressor.py
import torch


class SemanticCompressor:
    """任务引导的跨模态 Token 裁剪 (TG-CMTP) - 交由龙硕第2周实现内部逻辑"""

    def __init__(self):
        self.kappa = 2.0  # 论文公式 (2) 的形状参数

    def prune(self, vision_tokens_size: torch.Tensor, alpha_vision: torch.Tensor) -> tuple:
        """
        :param vision_tokens_size: Shape [batch, V]
        :param alpha_vision: Shape [batch, V]
        :return: (compressed_size, semantic_loss)
        """
        # 模拟公式 (1)：压缩后的数据大小 = 原始大小 * 压缩率
        compressed_size = vision_tokens_size * alpha_vision

        # 模拟公式 (2)：语义精度惩罚 L^{sem}_i
        # alpha 越小，保留的越少，惩罚呈指数级增加
        semantic_loss = torch.exp(-self.kappa * alpha_vision)

        return compressed_size, semantic_loss