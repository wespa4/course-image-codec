import argparse
import csv
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import TileDataset, tiny_image_splits
from .model import LATENT_CHANNELS, LATENT_SIDE, build_model


def save_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def save_weights(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = torch.zeros((), device=device)
    with torch.set_grad_enabled(training):
        for inputs in loader:
            inputs = inputs.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(inputs), inputs)
            if training:
                loss.backward()
                optimizer.step()
            total += loss.detach() * len(inputs)
    mse = total.item() / len(loader.dataset)
    if not math.isfinite(mse):
        raise ValueError("Training produced a non-finite MSE")
    return mse


def fit(channels, args, train, validation):
    output = args.output / f"latent-{LATENT_SIDE**2 * channels}"
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "training.pt"
    best_path = output / "best.pt"
    config = {
        "channels": channels, "classes": args.classes, "seed": args.seed,
        "dataset": str(args.data.resolve()), "epochs": args.epochs, "batch_size": args.batch_size,
    }
    if args.architecture != "plain":
        config["architecture"] = args.architecture
    torch.manual_seed(args.seed)
    model = build_model(channels, args.architecture).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.00005)
    valid_loader = DataLoader(validation, batch_size=args.batch_size)
    rows = []
    if state_path.exists():
        state = torch.load(state_path, weights_only=True, map_location="cpu")
        if state["config"] != config:
            raise ValueError(f"Different training settings in {state_path}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        rows = state["history"]
        del state
    best = min((row["validation_mse"] for row in rows), default=math.inf)
    print(f"{output.name}: {len(train)} train, {len(validation)} validation, {len(rows)}/{args.epochs} epochs", flush=True)

    for index in range(len(rows), args.epochs):
        torch.manual_seed(args.seed + index)
        train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
        train_mse = epoch(model, train_loader, args.device, optimizer)
        validation_mse = epoch(model, valid_loader, args.device)
        row = {
            "epoch": index + 1,
            "train_mse": train_mse,
            "validation_mse": validation_mse,
            "validation_psnr_from_mse": -10 * math.log10(max(validation_mse, 1e-12)),
        }
        rows.append(row)
        if validation_mse < best:
            best = validation_mse
            save_weights(best_path, {
                "channels": channels, "architecture": args.architecture, "model": model.state_dict(),
                "row": row, "config": config,
            })
        scheduler.step()
        save_weights(state_path, {
            "config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "history": rows,
        })
        save_rows(output / "epochs.csv", rows)
        print(
            f"{output.name} {index + 1:02d}/{args.epochs}: "
            f"train MSE={train_mse:.5f}, validation MSE={validation_mse:.5f}",
            flush=True,
        )
    saved = torch.load(best_path, weights_only=True, map_location="cpu")
    model.load_state_dict(saved["model"])
    verified = epoch(model, valid_loader, args.device)
    if not math.isclose(verified, best, abs_tol=0.000005):
        raise ValueError(f"Validation does not match the saved checkpoint for {output.name}")
    return {"latent_values": LATENT_SIDE**2 * channels, **saved["row"]}


def main():
    parser = argparse.ArgumentParser(description="Обучение трёх размеров кода на Tiny ImageNet")
    parser.add_argument("--data", type=Path, default=Path("data/tiny-imagenet-200"))
    parser.add_argument("--output", type=Path, default=Path("data/runs"))
    parser.add_argument("--classes", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--channels", type=int, nargs="+", choices=LATENT_CHANNELS, default=LATENT_CHANNELS)
    parser.add_argument("--architecture", choices=("plain", "pyramid"), default="plain")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or len(set(args.channels)) != len(args.channels):
        parser.error("Нужны положительные параметры обучения и неповторяющиеся размеры кода")
    if args.architecture == "pyramid" and args.channels != [16]:
        parser.error("Пирамидальный кодек использует --channels 16")
    splits = tiny_image_splits(args.data, args.classes, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    save_rows(args.output / "splits.csv", [
        {"split": split, "images": len(paths)} for split, paths in splits.items()
    ])
    train = TileDataset(splits["train"], augment=True)
    validation = TileDataset(splits["validation"])
    rows = [fit(channels, args, train, validation) for channels in args.channels]
    save_rows(args.output / "checkpoints.csv", rows)


if __name__ == "__main__":
    main()
