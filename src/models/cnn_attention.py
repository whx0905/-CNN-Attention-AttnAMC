"""
创新点：基于 1D-CNN 与 Multi-Head Self-Attention 的无线电调制识别模型 (PyTorch版)
"""
import torch
import torch.nn as nn

class CNNAttention_AMC(nn.Module):
    def __init__(self, num_classes=24, dropout_rate=0.5):
        super().__init__()
        
        # --- 1. CNN 局部特征提取 (降维降噪) ---
        # PyTorch 输入维度期望: (Batch_size, Channels, Length) -> 即 (Batch, 2, 1024)
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=2, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2), # 输出长度变为 512

            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)  # 输出维度: (Batch, 128, 256)
        )

        # --- 2. Transformer 核心：自注意力机制 ---
        # embed_dim 必须等于上一层的 channel 数 (128)
        self.attention = nn.MultiheadAttention(embed_dim=128, num_heads=4, dropout=0.2, batch_first=True)
        self.norm1 = nn.LayerNorm(128)
        
        self.ffn = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU()
        )
        self.norm2 = nn.LayerNorm(128)

        # --- 3. 全局池化与分类头 ---
        self.classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # x 初始维度: (Batch, 2, 1024)
        x = self.cnn(x) # 经过CNN后维度: (Batch, 128, 256)

        # PyTorch Attention 要求输入维度为 (Batch, Seq_len, Channels) (当 batch_first=True)
        x = x.permute(0, 2, 1) # 维度转换: (Batch, 256, 128)

        # 自注意力计算 (Query, Key, Value 都是 x 本身)
        attn_out, _ = self.attention(x, x, x)
        x = self.norm1(x + attn_out) # 残差连接 + 归一化

        # 前馈网络
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out) # 残差连接 + 归一化

        # 全局平均池化 (在 Seq_len 维度上求平均) -> 结果维度: (Batch, 128)
        x = x.mean(dim=1)

        # 最终分类
        out = self.classifier(x)
        return out