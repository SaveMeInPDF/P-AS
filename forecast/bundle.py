"""Publish one portable archive with four independent weight files and the feature contract."""
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import torch

from .features import DEGREE, LOOKBACK, NEURAL
from .models import build_model


CONTRACT = {
    "format_version": 1, "lookback_returns": LOOKBACK, "polynomial_degree": DEGREE,
    "horizon_sessions": 1, "features": "clipped_pct_log_returns_v1",
    "target": "next_adj_close_gt_current", "networks": list(NEURAL),
}


def save_bundle(path: Path, models, training_info, *, contract=CONTRACT):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        with ZipFile(temp_path, "w") as archive:
            archive.writestr("manifest.json", json.dumps({**training_info, **contract}, indent=2))
            for name in NEURAL:
                weights = io.BytesIO()
                torch.save(models[name].state_dict(), weights)
                archive.writestr(f"{name}.pt", weights.getvalue())
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_bundle(path: Path, *, contract=CONTRACT, previous_contract=None):
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        contracts = (contract,) if previous_contract is None else (contract, previous_contract)
        matched = next((candidate for candidate in contracts
                        if all(manifest.get(key) == value for key, value in candidate.items())), None)
        if matched is None:
            raise ValueError(f"Incompatible ensemble manifest in {path}")
        models = {}
        for name in NEURAL:
            weights = io.BytesIO(archive.read(f"{name}.pt"))
            model = build_model(name, context_features=len(matched.get("context_columns", ())))
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            models[name] = model.eval()
    return models, manifest
