"""Reconstruct one day of nighttime SST and pixelwise uncertainty."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from blending import patch_grid, write_mosaic
from dataset import SSTPatchDataset
from flow import RectifiedFlow
from model import build_model
from weights import load_weights


def patch_noise(paths, reference, seed, reference_dir=None):
    """Key the initial noise to a patch, independently of batch size or order."""
    noise = []
    for path in paths:
        name = Path(path).name
        key = name if reference_dir is None else str((reference_dir / name).resolve())
        digest = hashlib.blake2b(f"{seed}:{key}".encode(), digest_size=8).digest()
        generator = torch.Generator(device=reference.device)
        generator.manual_seed(int.from_bytes(digest, "little") & ((1 << 63) - 1))
        noise.append(torch.randn(reference.shape[1:], dtype=reference.dtype,
                                 device=reference.device, generator=generator))
    return torch.stack(noise)


@torch.inference_mode()
def predict_patches(model, loader, device, steps, seed, reference_dir):
    flow = RectifiedFlow.for_model({"predict": "clean", "projection": False,
                                    "temperature": 0.0}, model)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for cpu in loader:
        ocean = cpu["ocean_mask"][:, 0].numpy() > 0.5
        keep = np.flatnonzero(ocean.any(axis=(1, 2))).tolist()
        sst = np.zeros(ocean.shape, dtype=np.float32)
        variance_sum = np.zeros_like(sst)
        if keep:
            batch = {key: tensor[keep].to(device) for key, tensor in cpu.items()
                     if isinstance(tensor, torch.Tensor)}
            noise = patch_noise([cpu["path"][k] for k in keep], batch["background"], seed, reference_dir)
            scale = (batch["norm_max"] - batch["norm_min"]).view(-1, 1, 1, 1) / 2
            total = torch.zeros_like(noise, dtype=torch.float32)

            def record_step(index, tau, mean, std):
                # Convert the predicted clean-SST standard deviation to °C before squaring.
                total.add_((std.float() * scale).square())

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                result = flow.sample(model, batch, steps=steps, noise=noise, step_observer=record_step)
            sst[keep] = flow.decode(result.float(), batch)[:, 0].cpu().numpy()
            variance_sum[keep] = total[:, 0].cpu().numpy()
        yield from zip(sst, variance_sum, ocean)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-dir", type=Path, required=True, help="Directory of tiled NetCDF inputs")
    parser.add_argument("--output", type=Path, required=True, help="Output mosaic NetCDF")
    parser.add_argument("--date", help="YYYYMMDD, if the directory contains several dates")
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parent / "weights")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-reference-dir", type=Path,
                        help="Original absolute day/patch directory for matching historical path-keyed noise")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("Steps and batch size must be positive, and workers must be nonnegative.")
    grid = patch_grid(args.patch_dir, args.date)
    if any(path.resolve() == args.output.resolve() for _, _, path in grid):
        parser.error("Choose an output path separate from the input patches.")
    dataset = SSTPatchDataset([path for _, _, path in grid], supervised=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                        multiprocessing_context="spawn" if args.workers else None)
    device = torch.device(args.device)
    model = load_weights(build_model(), args.weights).to(device).eval()
    predictions = predict_patches(model, loader, device, args.steps, args.seed, args.noise_reference_dir)
    write_mosaic(args.output, grid, predictions, args.steps, args.seed)
    print(f"Saved {len(grid)} patches to {args.output}")


if __name__ == "__main__":
    main()
