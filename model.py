import torch
import torch.nn as nn
from config import Config


class SiameseClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(Config.hidden_size * 2, 2048),
            nn.LayerNorm(2048),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(2048, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(0.5)
        )
        self.classifier = nn.Linear(1024, 2)

        self.projection = nn.Sequential(
            nn.Linear(Config.hidden_size, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128)
        )

    def forward(self, orig_emb, para_emb):
        orig_emb = orig_emb.squeeze(1)
        para_emb = para_emb.squeeze(1)
        combined = torch.cat([orig_emb, para_emb], dim=1)
        fused = self.fusion(combined)
        logits = self.classifier(fused)

        proj_orig = self.projection(orig_emb)
        proj_para = self.projection(para_emb)

        return logits, proj_orig, proj_para


class CNNClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(Config.hidden_size, 128, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Linear(256 * 2, 2)
        self.projection = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )

    def forward(self, orig_emb, para_emb):
        orig_emb = orig_emb.transpose(1, 2)
        para_emb = para_emb.transpose(1, 2)

        orig_emb = self.pool(nn.functional.relu(self.conv2(nn.functional.relu(self.conv1(orig_emb))))).squeeze(2)
        para_emb = self.pool(nn.functional.relu(self.conv2(nn.functional.relu(self.conv1(para_emb))))).squeeze(2)

        combined = torch.cat([orig_emb, para_emb], dim=1)
        logits = self.fc(combined)

        proj_orig = self.projection(orig_emb)
        proj_para = self.projection(para_emb)

        return logits, proj_orig, proj_para


class RNNClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.RNN(Config.hidden_size, 256, batch_first=True)
        self.fc = nn.Linear(256 * 2, 2)
        self.projection = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )

    def forward(self, orig_emb, para_emb):
        _, orig_emb = self.rnn(orig_emb)
        _, para_emb = self.rnn(para_emb)
        orig_emb = orig_emb.squeeze(0)
        para_emb = para_emb.squeeze(0)

        combined = torch.cat([orig_emb, para_emb], dim=1)
        logits = self.fc(combined)

        proj_orig = self.projection(orig_emb)
        proj_para = self.projection(para_emb)

        return logits, proj_orig, proj_para


class LSTMClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(Config.hidden_size, 256, batch_first=True)
        self.fc = nn.Linear(256 * 2, 2)
        self.projection = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )

    def forward(self, orig_emb, para_emb):
        _, (orig_emb, _) = self.lstm(orig_emb)
        _, (para_emb, _) = self.lstm(para_emb)
        orig_emb = orig_emb.squeeze(0)
        para_emb = para_emb.squeeze(0)

        combined = torch.cat([orig_emb, para_emb], dim=1)
        logits = self.fc(combined)

        proj_orig = self.projection(orig_emb)
        proj_para = self.projection(para_emb)

        return logits, proj_orig, proj_para


class BiLSTMClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(Config.hidden_size, 256, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(256 * 2 * 2, 2)
        self.projection = nn.Sequential(
            nn.Linear(256 * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )

    def forward(self, orig_emb, para_emb):
        _, (orig_emb, _) = self.lstm(orig_emb)
        _, (para_emb, _) = self.lstm(para_emb)
        orig_emb = orig_emb.transpose(0, 1).reshape(orig_emb.size(1), -1)
        para_emb = para_emb.transpose(0, 1).reshape(para_emb.size(1), -1)

        combined = torch.cat([orig_emb, para_emb], dim=1)
        logits = self.fc(combined)

        proj_orig = self.projection(orig_emb)
        proj_para = self.projection(para_emb)

        return logits, proj_orig, proj_para


class GRUClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(Config.hidden_size, 256, batch_first=True)
        self.fc = nn.Linear(256 * 2, 2)
        self.projection = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )

    def forward(self, orig_emb, para_emb):
        _, orig_emb = self.gru(orig_emb)
        _, para_emb = self.gru(para_emb)
        orig_emb = orig_emb.squeeze(0)
        para_emb = para_emb.squeeze(0)

        combined = torch.cat([orig_emb, para_emb], dim=1)
        logits = self.fc(combined)

        proj_orig = self.projection(orig_emb)
        proj_para = self.projection(para_emb)

        return logits, proj_orig, proj_para


class RCNNClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(Config.hidden_size, 256, batch_first=True, bidirectional=True)
        self.conv = nn.Conv1d(512, 256, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Linear(256 * 2, 2)
        self.projection = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )

    def forward(self, orig_emb, para_emb):
        orig_emb, _ = self.lstm(orig_emb)
        para_emb, _ = self.lstm(para_emb)

        orig_emb = orig_emb.transpose(1, 2)
        para_emb = para_emb.transpose(1, 2)

        orig_emb = self.pool(nn.functional.relu(self.conv(orig_emb))).squeeze(2)
        para_emb = self.pool(nn.functional.relu(self.conv(para_emb))).squeeze(2)

        combined = torch.cat([orig_emb, para_emb], dim=1)
        logits = self.fc(combined)

        proj_orig = self.projection(orig_emb)
        proj_para = self.projection(para_emb)

        return logits, proj_orig, proj_para


class CapsuleClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.capsule = nn.ModuleList([
            nn.Linear(Config.hidden_size, 256) for _ in range(3)
        ])
        self.fc = nn.Linear(256 * 2, 2)

        self.projection = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )

    def forward(self, orig_emb, para_emb):
        orig_emb = orig_emb.squeeze(1)
        para_emb = para_emb.squeeze(1)

        orig_emb = torch.stack([capsule(orig_emb) for capsule in self.capsule], dim=1).mean(dim=1)
        para_emb = torch.stack([capsule(para_emb) for capsule in self.capsule], dim=1).mean(dim=1)
        combined = torch.cat([orig_emb, para_emb], dim=1)
        logits = self.fc(combined)

        proj_orig = self.projection(orig_emb)
        proj_para = self.projection(para_emb)

        return logits, proj_orig, proj_para


class ResidualClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.residual1 = nn.Sequential(
            nn.Linear(Config.hidden_size, 256),
            nn.ReLU(),
            nn.Linear(256, Config.hidden_size)
        )
        self.residual2 = nn.Sequential(
            nn.Linear(Config.hidden_size, 256),
            nn.ReLU(),
            nn.Linear(256, Config.hidden_size)
        )
        self.fc = nn.Linear(Config.hidden_size * 2, 2)

        self.projection = nn.Sequential(
            nn.Linear(Config.hidden_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )

    def forward(self, orig_emb, para_emb):
        orig_emb = orig_emb.squeeze(1)
        para_emb = para_emb.squeeze(1)

        orig_emb = orig_emb + self.residual1(orig_emb)
        orig_emb = orig_emb + self.residual2(orig_emb)

        para_emb = para_emb + self.residual1(para_emb)
        para_emb = para_emb + self.residual2(para_emb)

        combined = torch.cat([orig_emb, para_emb], dim=1)
        logits = self.fc(combined)

        proj_orig = self.projection(orig_emb)
        proj_para = self.projection(para_emb)

        return logits, proj_orig, proj_para


class DenseClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense1 = nn.Linear(Config.hidden_size, 256)
        self.dense2 = nn.Linear(Config.hidden_size + 256, 256)
        self.dense3 = nn.Linear(Config.hidden_size + 256 + 256, 256)
        self.fc = nn.Linear(256 * 2, 2)

        self.projection = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )

    def forward(self, orig_emb, para_emb):
        orig_emb = orig_emb.squeeze(1)
        para_emb = para_emb.squeeze(1)

        orig_emb1 = self.dense1(orig_emb)
        orig_emb2 = self.dense2(torch.cat([orig_emb, orig_emb1], dim=1))
        orig_emb3 = self.dense3(torch.cat([orig_emb, orig_emb1, orig_emb2], dim=1))

        para_emb1 = self.dense1(para_emb)
        para_emb2 = self.dense2(torch.cat([para_emb, para_emb1], dim=1))
        para_emb3 = self.dense3(torch.cat([para_emb, para_emb1, para_emb2], dim=1))

        combined = torch.cat([orig_emb3, para_emb3], dim=1)
        logits = self.fc(combined)

        proj_orig = self.projection(orig_emb3)
        proj_para = self.projection(para_emb3)

        return logits, proj_orig, proj_para


class AttentionClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=Config.hidden_size, num_heads=8)
        self.fc = nn.Linear(Config.hidden_size * 2, 2)
        self.projection = nn.Sequential(
            nn.Linear(Config.hidden_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64)
        )

    def forward(self, orig_emb, para_emb):
        orig_emb = orig_emb.squeeze(1)
        para_emb = para_emb.squeeze(1)

        orig_emb = orig_emb.unsqueeze(0)
        para_emb = para_emb.unsqueeze(0)

        orig_emb, _ = self.attention(orig_emb, orig_emb, orig_emb)
        para_emb, _ = self.attention(para_emb, para_emb, para_emb)

        orig_emb = orig_emb.squeeze(0)
        para_emb = para_emb.squeeze(0)

        if Config.is_ablation:
            combined = torch.cat([orig_emb, orig_emb], dim=1)
            logits = self.fc(combined)

            proj_orig = self.projection(orig_emb)
            return logits, proj_orig, proj_orig

        else:
            combined = torch.cat([orig_emb, para_emb], dim=1)
            logits = self.fc(combined)

            proj_orig = self.projection(orig_emb)
            proj_para = self.projection(para_emb)

            return logits, proj_orig, proj_para


class HybridLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=torch.tensor(Config.class_weights, device=Config.device))
        self.alpha = Config.alpha
        self.temp = Config.temp

    def forward(self, logits, proj_orig, proj_para, labels):
        ce_loss = self.ce(logits, labels)

        norm_orig = nn.functional.normalize(proj_orig, dim=1)
        norm_para = nn.functional.normalize(proj_para, dim=1)
        sim_matrix = torch.mm(norm_orig, norm_para.T) / self.temp
        targets = torch.arange(sim_matrix.size(0), device=Config.device)
        contrast_loss = nn.functional.cross_entropy(sim_matrix, targets)

        orth_loss = torch.abs(torch.sum(norm_orig * norm_para)).mean()

        return ce_loss + self.alpha * contrast_loss + 0.1 * orth_loss


def get_model(model_type):
    if model_type == "siamese":
        return SiameseClassifier()
    elif model_type == "cnn":
        return CNNClassifier()
    elif model_type == "rnn":
        return RNNClassifier()
    elif model_type == "lstm":
        return LSTMClassifier()
    elif model_type == "bilstm":
        return BiLSTMClassifier()
    elif model_type == "gru":
        return GRUClassifier()
    elif model_type == "rcnn":
        return RCNNClassifier()
    elif model_type == "capsule":
        return CapsuleClassifier()
    elif model_type == "residual":
        return ResidualClassifier()
    elif model_type == "dense":
        return DenseClassifier()
    elif model_type == "attention":
        return AttentionClassifier()
    else:
        raise ValueError(f"Unknown model type: {model_type}")
