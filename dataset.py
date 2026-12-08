"""Read the grouped NetCDF4 SST patches and mask satellite inputs during training."""

import math
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


def _field(file, names, time=-1, *, stacked=False):
    for name in names:
        if name in file:
            values = np.asarray(file[name], dtype=np.float32).squeeze()
            if stacked and values.ndim == 2:
                continue
            if values.ndim == 3:
                values = values[time]
            if values.ndim != 2:
                raise ValueError(f"{file.filename}: expected a 2D SST field at {name}")
            return values
    return None


def _on_grid(values, mask, shape, min_coverage):
    """Interpolate ocean temperatures without mixing in missing neighbours."""
    values = np.where(mask, values, np.float32(0))
    if values.shape == shape:
        return values, mask
    stacked = torch.from_numpy(np.stack([values, mask.astype(np.float32)]))[None]
    total, coverage = F.interpolate(stacked, size=shape, mode="bilinear", align_corners=False)[0].numpy()
    valid = coverage > min_coverage
    return np.where(valid, total / np.maximum(coverage, 1e-6), 0), valid


def _sst(values, shape, flags=None, min_coverage=1e-6):
    if values is None:
        return np.zeros(shape, np.float32), np.zeros(shape, bool)
    valid = np.isfinite(values) & (values >= -5) & (values <= 45)
    if flags is not None:
        flags = np.nan_to_num(flags, nan=0)
        if flags.shape != values.shape:
            flags = F.interpolate(torch.from_numpy(flags)[None, None], size=values.shape, mode="nearest")[
                0, 0
            ].numpy()
        valid &= flags == 0
    return _on_grid(values, valid, shape, min_coverage)


class SSTPatchDataset(Dataset):
    """Prepared 400 × 400 NetCDF4 patches in degrees Celsius.

    Training masks missing L3S-DY targets. Inference needs only a background
    and the geographic mask; each of the four sensor fields may be missing.
    """

    def __init__(self, files, *, supervised=True, shape=(400, 400), stage=4, augment=False):
        self.files = [Path(file) for file in files]
        if not self.files:
            raise ValueError("No SST patches found")
        self.supervised = supervised
        self.shape = tuple(shape)
        self.stage = stage
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        with h5py.File(path, "r") as file:
            bg = _field(file, ["oisst/curr_background_sst", "oisst/curr_truth_sst"])
            if bg is None:
                raise KeyError(f"{path}: missing OISST background")
            bg_mask = _field(file, ["oisst/curr_background_mask", "oisst/curr_truth_mask"])
            bg, ocean = _sst(bg, self.shape, bg_mask, min_coverage=0.5)
            flags = _field(file, ["l3s/curr_mask"])
            if flags is not None:
                land = np.isclose(flags, 1).astype(np.float32)
                if land.shape != self.shape:
                    land = F.interpolate(torch.from_numpy(land)[None, None], size=self.shape, mode="nearest")[
                        0, 0
                    ].numpy()
                ocean &= land == 0
            if self.supervised:
                target = _field(file, ["l3s/curr_sst"])
                if target is None:
                    raise KeyError(f"{path}: missing L3S-DY training target")
                target, valid = _sst(target, self.shape)
                ocean &= valid

            lo, hi = (-5.0, 45.0)
            if ocean.any():
                lo, hi = float(bg[ocean].min()), float(bg[ocean].max())
            if hi - lo < 5:
                mid = 0.5 * (lo + hi)
                lo, hi = mid - 2.5, mid + 2.5
            lo, hi = np.float32(lo), np.float32(hi)

            def normalize(values, valid):
                return np.where(valid, (values - lo) / (hi - lo) * 2 - 1, 0)

            fields = {
                "background": normalize(bg, ocean),
                "ocean_mask": ocean,
                "common_mask": ~ocean,
                "land_mask": ~ocean,
            }
            if self.supervised:
                fields.update(data=normalize(target, ocean), supervision_mask=ocean)
            for sensor in ("viirs", "avhrr"):
                for prefix, day in (("", "curr"), ("prev_", "prev")):
                    if self.stage == 1 or (day == "prev" and self.stage == 2):
                        continue
                    raw = _field(file, [f"{sensor}/{day}_sst"])
                    if raw is None and day == "prev":
                        raw = _field(file, [f"{sensor}/curr_sst"], -2, stacked=True)
                    values, valid = _sst(raw, self.shape)
                    valid &= ocean
                    fields[f"{prefix}{sensor}_value"] = normalize(values, valid)
                    fields[f"{prefix}{sensor}_mask"] = valid

        batch = {k: torch.from_numpy(v.astype(np.float32, copy=False))[None] for k, v in fields.items()}
        batch.update(path=str(path), norm_min=torch.tensor(lo), norm_max=torch.tensor(hi))
        return mask_observations(batch) if self.augment else batch


def _randint(low, high):
    return torch.randint(low, high + 1, ()).item()


def _stroke(mask, vertices, length, width):
    """Carve a freeform cloud from a boolean availability mask on the CPU."""
    h, w = mask.shape
    x, y = _randint(0, w - 1), _randint(0, h - 1)
    angle = 2 * math.pi * torch.rand(()).item()
    for _ in range(_randint(*vertices)):
        angle += 2 * torch.rand(()).item() - 1
        step, radius = _randint(*length), _randint(*width) / 2
        xn = min(max(x + step * math.cos(angle), 0), w - 1)
        yn = min(max(y + step * math.sin(angle), 0), h - 1)
        ix, iy = max(0, int(min(x, xn) - radius - 2)), max(0, int(min(y, yn) - radius - 2))
        jx, jy = min(w, int(max(x, xn) + radius + 3)), min(h, int(max(y, yn) + radius + 3))
        yy, xx = np.ogrid[iy:jy, ix:jx]
        dx, dy = xn - x, yn - y
        along = np.clip(((xx - x) * dx + (yy - y) * dy) / max(dx * dx + dy * dy, 1e-6), 0, 1)
        covered = (xx - x - along * dx) ** 2 + (yy - y - along * dy) ** 2 <= radius**2
        mask[iy:jy, ix:jx] &= ~covered
        x, y = xn, yn


def _cloud_mask(shape, independent):
    h, w = shape
    keep = np.ones(shape, dtype=bool)
    p = 0.5 if independent else 0.2
    if torch.rand(()).item() < p:
        low, high = (40, 160) if independent else (60, 220)
        for _ in range(1 if independent else _randint(1, 2)):
            rh = _randint(min(low, h), min(high, h))
            rw = _randint(min(low, w), min(high, w))
            y, x = _randint(0, h - rh), _randint(0, w - rw)
            keep[y : y + rh, x : x + rw] = False
    if torch.rand(()).item() < p:
        strokes = _randint(1, 2 if independent else 5)
        for _ in range(strokes):
            if independent:
                _stroke(keep, (2, 6), (20, 100), (6, 32))
            else:
                _stroke(keep, (3, 8), (30, 140), (8, 48))
    if not independent and torch.rand(()).item() < 0.2:
        probability = 0.3 + 0.4 * torch.rand(()).item()
        coarse = torch.rand(1, 1, math.ceil(h / 16), math.ceil(w / 16)) < probability
        keep &= F.interpolate(coarse.float(), size=shape, mode="nearest")[0, 0].numpy().astype(bool)
    return keep


def mask_observations(batch):
    """Training-only augmentation. Call on CPU worker patches before collation."""
    if torch.rand(()).item() >= 0.5:
        return batch
    shape = batch["background"].shape[-2:]
    for day in ("", "prev_"):
        if f"{day}viirs_mask" not in batch:
            continue
        common = _cloud_mask(shape, independent=False)
        if torch.rand(()).item() < 0.05:
            common[:] = False
        for sensor in ("viirs", "avhrr"):
            keep = common & _cloud_mask(shape, independent=True)
            if torch.rand(()).item() < 0.10:
                keep[:] = False
            keep = torch.from_numpy(keep)
            for field in ("mask", "value"):
                batch[f"{day}{sensor}_{field}"] *= keep
    return batch
