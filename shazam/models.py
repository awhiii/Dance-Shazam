
import torch.nn as nn
import torch.nn.functional as F


class ActionMLP(nn.Module):


    def __init__(self, input_size=30 * 99, num_classes=4, dropout=0.0):
        super().__init__()
        layers = [nn.Flatten(), nn.Linear(input_size, 128), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers += [nn.Linear(128, 64), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(64, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)            # (N, num_classes) 로짓


class TemporalCNN(nn.Module):


    def __init__(self, feat_dim, num_classes=4, hidden=64, kernel=5, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(feat_dim, hidden, kernel_size=kernel, padding=kernel // 2)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=kernel, padding=kernel // 2)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):                 # x: (N, 30, D)
        x = x.transpose(1, 2)             # (N, D, 30)  Conv1d 는 (배치, 채널, 길이) 순서를 받는다
        x = F.relu(self.conv1(x))         # (N, 64, 30)
        x = F.relu(self.conv2(x))         # (N, 64, 30)
        x = x.mean(dim=2)                 # (N, 64)     시간 축 평균
        return self.fc(self.drop(x))      # (N, num_classes)


class GRUClassifier(nn.Module):

    def __init__(self, feat_dim, num_classes=4, hidden=64, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(feat_dim, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x):                 # x: (N, 30, D)
        _, h = self.gru(x)                # h: (1, N, 64) 마지막 시점의 은닉 상태
        return self.fc(self.drop(h[-1]))  # (N, num_classes)


def build_model(cfg, feat_dim, num_classes, seq_length=30):
    name = cfg["model"]
    if name == "mlp":
        return ActionMLP(input_size=seq_length * feat_dim, num_classes=num_classes,
                         dropout=cfg.get("dropout", 0.0))
    if name == "cnn":
        return TemporalCNN(feat_dim, num_classes, dropout=cfg.get("dropout", 0.3))
    if name == "gru":
        return GRUClassifier(feat_dim, num_classes, dropout=cfg.get("dropout", 0.3))
    raise ValueError(f"모르는 모델 이름: {name}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
