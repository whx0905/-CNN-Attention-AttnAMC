import torch
import torch.nn as nn

class CNN1D_AMC(nn.Module):
    def __init__(self, num_classes=24, dropout_rate=0.5):
        super().__init__()
        # Block 1
        self.block1 = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=3, padding=1, bias=False), nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1, bias=False), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.BatchNorm1d(64)
        )
        # Block 2
        self.block2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1, bias=False), nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1, bias=False), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.BatchNorm1d(128)
        )
        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 256, 256), nn.ReLU(), # 假设输入长度 1024，池化两次变 256
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        return self.classifier(x)