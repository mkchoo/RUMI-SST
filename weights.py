"""Load the released RUMI-SST weights or an EMA checkpoint from train.py."""
from pathlib import Path

import torch


def load_weights(model, path):
    path = Path(path)
    if path.is_dir():
        state = {}
        for index in (1, 2):
            shard = path / f"rumi-sst-{index:02d}.pt"
            tensors = torch.load(shard, map_location="cpu", weights_only=True)
            if state.keys() & tensors.keys():
                raise ValueError(f"Duplicate tensor names in {shard.name}")
            state.update(tensors)
    else:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("stage") != 4:
            raise ValueError("Use a stage 4 checkpoint for SST and uncertainty inference.")
        state = checkpoint["ema"] if "ema" in checkpoint else checkpoint["model"]
    model.load_state_dict(state, strict=True)
    return model
