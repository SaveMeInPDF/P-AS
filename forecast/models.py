"""PyTorch architectures and the five independent votes."""
import numpy as np
import pandas as pd
import torch
from torch import nn

from .features import LOOKBACK, NEURAL, daily_returns, polynomial_vote


class LSTM(nn.Module):
    def __init__(self, context_features=0):
        super().__init__()
        self.encoder = nn.LSTM(1, 16, batch_first=True)
        self.head = nn.Linear(16 + context_features, 1)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x[:, :LOOKBACK].unsqueeze(-1))
        return self.head(torch.cat((hidden[-1], x[:, LOOKBACK:]), dim=1)).flatten()


class ConvNet(nn.Module):
    def __init__(self, context_features=0):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(1, 12, 3), nn.ReLU(), nn.AvgPool1d(2), nn.Flatten(),
            nn.Linear(12 * ((LOOKBACK - 2) // 2) + context_features, 1),
        )

    def forward(self, x):
        features = x[:, :LOOKBACK].unsqueeze(1)
        *encoder, head = self.layers
        for layer in encoder:
            features = layer(features)
        return head(torch.cat((features, x[:, LOOKBACK:]), dim=1)).flatten()


class NeuralBoost(nn.Module):
    """Additive logistic gradient boosting with small neural regression learners."""
    def __init__(self, context_features=0):
        super().__init__()
        self.register_buffer("initial_logit", torch.zeros(()))
        self.shrinkage = 0.5
        self.learners = nn.ModuleList(
            nn.Sequential(nn.Linear(LOOKBACK + context_features, 12), nn.Tanh(), nn.Linear(12, 1))
            for _ in range(8)
        )

    def forward(self, x):
        return self.initial_logit + self.shrinkage * sum(learner(x).flatten() for learner in self.learners)


def build_model(name, *, context_features=0):
    factories = {
        "lstm": LSTM, "cnn": ConvNet, "neural_boost": NeuralBoost,
        "mlp": lambda context: nn.Sequential(
            nn.Linear(LOOKBACK + context, 32), nn.ReLU(), nn.Linear(32, 12), nn.ReLU(),
            nn.Linear(12, 1), nn.Flatten(start_dim=0),
        ),
    }
    return factories[name](context_features)


@torch.inference_mode()
def feature_votes(models, features):
    x = torch.from_numpy(features)
    votes = {}
    for name in NEURAL:
        model = models[name].eval()
        logits = torch.cat([model(batch) for batch in x.split(1024)])
        if not torch.isfinite(logits).all():
            raise ValueError(f"Non-finite prediction from {name}")
        votes[name] = logits.numpy() > 0
    return pd.DataFrame(votes, dtype=np.int8)


def network_votes(models, windows):
    return feature_votes(models, daily_returns(windows))


def predict(models, windows):
    """Return five binary votes, their count, and an unweighted majority decision."""
    frame = network_votes(models, windows)
    frame["polynomial"] = polynomial_vote(windows).astype(np.int8)
    frame["up_votes"] = frame.sum(axis=1)
    frame["direction"] = np.where(frame["up_votes"] >= 3, "up", "flat_or_down")
    return frame
