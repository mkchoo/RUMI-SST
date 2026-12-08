"""Train RUMI-SST from paired daily SST patches, on one or more devices."""

import argparse
from copy import deepcopy
import glob
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, set_seed
from torch.utils.data import DataLoader, DistributedSampler, Subset

from dataset import SSTPatchDataset
from flow import RectifiedFlow
from model import build_model


def configure_stage(model, stage):
    model.use_control = stage >= 2
    model.use_temporal = stage >= 3
    model.mean_variance_net = stage == 4
    for name, param in model.named_parameters():
        if name.startswith("variance_head."):
            trainable = stage == 4
        elif name.startswith("temporal"):
            trainable = stage == 3
        elif name.startswith("control"):
            trainable = stage in (2, 3)
        else:
            trainable = stage < 4
        param.requires_grad_(trainable)


@torch.no_grad()
def update_ema(ema, model, decay):
    for average, live in zip(ema.parameters(), model.parameters(), strict=True):
        if live.requires_grad and decay:
            average.mul_(decay).add_(live, alpha=1 - decay)
        else:
            average.copy_(live)
    for average, live in zip(ema.buffers(), model.buffers(), strict=True):
        average.copy_(live)


def on_device(batch, device):
    return {
        k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
    }


def generator_for(path, stream, seed, device):
    key = f"{seed}|{stream}|{path}".encode()
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return torch.Generator(device=device).manual_seed(int.from_bytes(digest, "little") % (2**63 - 1))


@torch.inference_mode()
def validate(ema, flow, loader, accelerator, seed):
    """One reproducible noise/time pair per patch. Score the central 200 × 200 ocean cells."""
    device = accelerator.device
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    for batch in loader:
        batch = on_device(batch, device)
        target = batch["data"]
        h, w = target.shape[-2:]
        sy, sx = min(200, h), min(200, w)
        y, x = (h - sy) // 2, (w - sx) // 2
        center = torch.zeros_like(target)
        center[:, :, y : y + sy, x : x + sx] = 1
        for key in batch:
            if key.startswith(("viirs_", "avhrr_", "prev_viirs_", "prev_avhrr_")):
                batch[key] *= 1 - center
        mask = center * batch["supervision_mask"]
        if not mask.any():
            continue
        noise = torch.stack(
            [
                torch.randn(
                    target.shape[1:], device=device, generator=generator_for(p, "random_t_loss", seed, device)
                )
                for p in batch["path"]
            ]
        )
        times = torch.cat(
            [
                flow.training_times(1, torch.device("cpu"), generator=generator_for(p, "time", seed, "cpu"))
                for p in batch["path"]
            ]
        ).to(device)
        with accelerator.autocast():
            loss, _, _ = flow.loss_and_estimate(
                ema, batch, noise=noise, times=times, evaluation_mask=mask, project_estimate=False
            )
        pixels = mask.sum().double()
        totals += torch.stack([loss.double() * pixels, pixels])
    numerator, count = accelerator.reduce(totals, reduction="sum").tolist()
    if count == 0:
        raise ValueError("No valid validation targets inside the centre holdout")
    return numerator / count


def save(path, payload):
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as tmp:
        temp_path = Path(tmp.name)
    try:
        torch.save(payload, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="Training patch glob, in quotes")
    parser.add_argument("--val", required=True, help="Validation patch glob, in quotes")
    parser.add_argument("--output", type=Path, default=Path("runs/rumi"))
    parser.add_argument("--resume", type=Path, help="Resume at the next epoch from last.pt")
    parser.add_argument("--batch-size", type=int, help="Override the per-device batch sizes (16/8/8/8)")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--stage-epochs",
        nargs=4,
        type=int,
        default=[20, 10, 20, 10],
        metavar=("PRIOR", "CURRENT", "PAST", "VAR"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mixed-precision", choices=["no", "bf16"], default="bf16")
    parser.add_argument(
        "--compile", action="store_true", help="Compile the training forward pass with PyTorch"
    )
    args = parser.parse_args()
    if (
        min(args.stage_epochs) < 1
        or args.workers < 0
        or (args.batch_size is not None and args.batch_size < 1)
    ):
        parser.error("Epoch and batch sizes must be positive and workers nonnegative")
    return args


def main():
    args = parse_args()
    acc = Accelerator(
        mixed_precision=args.mixed_precision,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.resume and (args.output / "last.pt").exists():
        raise FileExistsError("Use a fresh output directory or resume from last.pt")
    set_seed(args.seed)
    train_files, val_files = sorted(glob.glob(args.train)), sorted(glob.glob(args.val))
    raw = build_model()
    optimizer = torch.optim.AdamW(raw.parameters(), lr=1e-4, weight_decay=1e-4)
    ema = deepcopy(raw).requires_grad_(False).eval().to(acc.device)
    model, optimizer = acc.prepare(raw, optimizer)
    if args.compile:
        raw.compile()
    epoch, previous_stage, ema_steps, best = 0, 0, 0, float("inf")
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if saved["stage_epochs"] != args.stage_epochs:
            raise ValueError("Resume with the same stage lengths used to create last.pt")
        raw.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"])
        epoch, previous_stage = saved["epoch"], saved["stage"]
        ema_steps, best = saved["ema_steps"], saved["best"]
        del saved

    end_epoch = 0
    for stage, length in enumerate(args.stage_epochs, 1):
        end_epoch += length
        if epoch >= end_epoch:
            continue
        if previous_stage != stage:
            raw.load_state_dict(ema.state_dict())
            ema_steps, best = 0, float("inf")
        configure_stage(raw, stage)
        ema.use_control, ema.use_temporal, ema.mean_variance_net = (
            raw.use_control,
            raw.use_temporal,
            raw.mean_variance_net,
        )
        flow = RectifiedFlow.for_model({"predict": "clean", "max_timesteps": 100, "t_eps": 1e-4}, raw)
        batch_size = args.batch_size or (16 if stage == 1 else 8)
        train = SSTPatchDataset(train_files, stage=stage, augment=stage >= 2)
        validation = SSTPatchDataset(val_files, stage=stage)
        # Each validation patch contributes once, including uneven final batches.
        val_shard = Subset(validation, range(acc.process_index, len(validation), acc.num_processes))
        options = dict(batch_size=batch_size, num_workers=args.workers, pin_memory=acc.device.type == "cuda")
        val_loader = DataLoader(val_shard, **options)
        sampler = DistributedSampler(
            train,
            num_replicas=acc.num_processes,
            rank=acc.process_index,
            seed=args.seed,
            shuffle=True,
            drop_last=True,
        )
        train_loader = DataLoader(train, sampler=sampler, drop_last=True, **options)
        if not len(train_loader):
            raise ValueError("Too few training patches for this batch size and device count")
        warmup = (1000, 500, 100, 100)[stage - 1]
        for epoch in range(epoch + 1, end_epoch + 1):
            sampler.set_epoch(epoch)
            set_seed(args.seed + epoch + 100003 * acc.process_index)
            loss_sum = torch.zeros((), device=acc.device)
            model.train()
            for batch in train_loader:
                batch = on_device(batch, acc.device)
                optimizer.zero_grad(set_to_none=True)
                with acc.autocast():
                    loss, _ = flow.loss(model, batch)
                acc.backward(loss)
                acc.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                ema_steps += 1
                update_ema(ema, raw, 0.999 if ema_steps > warmup else 0.0)
                loss_sum += loss.detach()
            train_loss = acc.reduce(loss_sum / len(train_loader), reduction="mean").item()
            score = validate(ema, flow, val_loader, acc, args.seed)
            acc.print(f"Epoch {epoch} | stage {stage} | train {train_loss:.6f} | val {score:.6f}", flush=True)
            if acc.is_main_process:
                weights = {"stage": stage, "epoch": epoch, "model": ema.state_dict()}
                if score < best:
                    save(args.output / f"best_stage{stage}.pt", weights)
                if epoch == end_epoch:
                    save(args.output / f"stage{stage}.pt", weights)
                best = min(best, score)
                save(
                    args.output / "last.pt",
                    {
                        "model": raw.state_dict(),
                        "ema": ema.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "stage": stage,
                        "epoch": epoch,
                        "best": best,
                        "ema_steps": ema_steps,
                        "stage_epochs": args.stage_epochs,
                    },
                )
            acc.wait_for_everyone()
        previous_stage = stage


if __name__ == "__main__":
    main()
