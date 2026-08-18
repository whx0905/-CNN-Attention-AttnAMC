import torch
import torch.nn as nn

class CNNLSTM_AMC(nn.Module):
    def __init__(self, num_classes=24, lstm_units=128, dropout_rate=0.5):
        super().__init__()
        # CNN 特征提取
        self.cnn = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2), nn.BatchNorm1d(64),
            
            nn.Conv1d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2), nn.BatchNorm1d(128)
        )
        # LSTM 时序建模 (PyTorch 中 batch_first=True 非常重要)
        self.lstm = nn.LSTM(input_size=128, hidden_size=lstm_units, batch_first=True)
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(lstm_units, 128), nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.cnn(x)
        # PyTorch 的 Conv1d 输出是 (Batch, Channels, SeqLen)
        # LSTM 需要的是 (Batch, SeqLen, Channels)，所以要置换维度
        x = x.permute(0, 2, 1) 
        _, (h_n, _) = self.lstm(x) # 只取 LSTM 最后一个时间步的隐藏状态
        x = h_n[-1] 
        return self.classifier(x)