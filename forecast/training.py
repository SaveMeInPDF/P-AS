"""CPU training and out-of-time evaluation, used by the training notebook."""
import numpy as np
import pandas as pd
import torch
from torch import nn

from .features import LOOKBACK, NEURAL, VOTERS, daily_returns
from .models import build_model, predict


def time_split(meta, test_fraction=0.2):
    """Share a calendar cutoff across exchanges and purge labels crossing it."""
    dates = np.sort(meta["target_date"].unique())
    if len(dates) < 2:
        raise ValueError("At least two distinct target dates are needed for evaluation")
    cutoff = dates[max(0, int(len(dates) * (1 - test_fraction)) - 1)]
    train = meta["target_date"].le(cutoff).to_numpy()
    test = meta["as_of_date"].ge(cutoff).to_numpy()
    if not train.any() or not test.any():
        raise ValueError("Insufficient history for a chronological train/test split")
    return train, test


def _fit_batches(model, x, target, loss_fn, epochs, lr):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(512):
            optimizer.zero_grad()
            loss = loss_fn(model(x[batch]).reshape(-1), target[batch])
            loss.backward()
            optimizer.step()


def fit_model(name, x, y, seed=42, *, balance_classes=False):
    """Fit a binary model from return windows and optional trailing context features."""
    torch.manual_seed(seed + NEURAL.index(name))
    model = build_model(name, context_features=x.shape[1] - LOOKBACK)
    prior = y.mean()
    if balance_classes and not 0 < prior.item() < 1:
        raise ValueError("Both classes are required for balanced training")
    if name == "neural_boost":
        if balance_classes:
            sample_weight = torch.where(y.eq(1), 0.5 / prior, 0.5 / (1 - prior))
        else:
            model.initial_logit.copy_(torch.logit(prior.clamp(1e-5, 1 - 1e-5)))
            sample_weight = 1.0
        logits = model.initial_logit.expand_as(y).clone()
        for learner in model.learners:
            # Negative gradient of binary log loss with respect to the current logit.
            residual = sample_weight * (y - torch.sigmoid(logits))
            _fit_batches(learner, x, residual, nn.MSELoss(), epochs=4, lr=0.002)
            with torch.no_grad():
                logits += model.shrinkage * learner(x).flatten()
    else:
        pos_weight = (1 - prior) / prior if balance_classes else None
        _fit_batches(model, x, y, nn.BCEWithLogitsLoss(pos_weight=pos_weight), epochs=6, lr=0.001)
    return model.eval()


def tensors(windows, meta):
    return torch.from_numpy(daily_returns(windows)), torch.tensor(meta["target"].to_numpy(), dtype=torch.float32)


def evaluate(models, windows, target, train_up_rate):
    votes = predict(models, windows)
    predictions = {name: votes[name].to_numpy() for name in VOTERS}
    predictions["ensemble"] = votes["direction"].eq("up").to_numpy()
    predictions["train_majority"] = np.full(len(target), int(train_up_rate > 0.5))
    rows = []
    for name, prediction in predictions.items():
        recalls = [(prediction[target == cls] == cls).mean() for cls in np.unique(target)]
        rows.append({"model": name, "accuracy": (prediction == target).mean(),
                     "balanced_accuracy": np.mean(recalls), "up_rate": prediction.mean()})
    return pd.DataFrame(rows).set_index("model")
