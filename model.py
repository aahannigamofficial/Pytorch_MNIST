import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # Input: [batch, 1, 28, 28]
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)   # -> [batch, 32, 28, 28]
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  # -> [batch, 64, 28, 28]
        self.pool = nn.MaxPool2d(2, 2)                            # halves H and W
        # After two pools: 28 -> 14 -> 7
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)                             # 10 classes
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # [batch, 32, 14, 14]
        x = self.pool(F.relu(self.conv2(x)))   # [batch, 64, 7, 7]
        x = x.view(-1, 64 * 7 * 7)              # flatten -> [batch, 3136]
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)                         # [batch, 10]
        return x