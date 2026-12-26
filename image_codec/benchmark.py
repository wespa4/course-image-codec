import argparse
import io
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image, features
from torch.nn import functional as F
from torchvision.transforms.functional import pil_to_tensor

from .codec import HEADER, decode, encode, load_model, read_image, to_pil
from .data import tiny_image_splits
from .model import LATENT_CHANNELS, LATENT_SIDE, TILE_SIZE, restore_tiles, tiles
from .report import read_rows, write_report
from .training import save_rows

matplotlib.use("Agg")
from matplotlib import pyplot as plt


QUALITY_LEVELS = (5, 10, 20, 35, 55, 75, 90)


def image_quality(reference, restored):
    mse = (reference - restored).square().mean().item()
    psnr = -10 * math.log10(max(mse, 1e-12))
    window = min(7, reference.shape[-2], reference.shape[-1])
    window -= 1 - window % 2
    fields = torch.cat((reference, restored, reference.square(), restored.square(), reference * restored))
    averaged = F.avg_pool2d(F.avg_pool2d(fields, (1, window), 1), (window, 1), 1)
    mu_x, mu_y, second_x, second_y, cross = averaged.chunk(5)
    var_x = (second_x - mu_x.square()).clamp(min=0)
    var_y = (second_y - mu_y.square()).clamp(min=0)
    covariance = cross - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * covariance + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (var_x + var_y + c2)
    )
    return psnr, ssim.mean().clamp(-1, 1).item()


def conventional(image, image_format, quality):
    buffer = io.BytesIO()
    options = {"optimize": True} if image_format == "JPEG" else {"method": 4}
    image.save(buffer, format=image_format, quality=quality, **options)
    size = buffer.tell()
    buffer.seek(0)
    with Image.open(buffer) as restored:
        return size, restored.convert("RGB")


@torch.inference_mode()
def reconstruct_without_rounding(image, model):
    device = next(model.parameters()).device
    blocks = [
        model.decoder(model.encoder(batch.to(device))).cpu()
        for batch in tiles(image).split(32)
    ]
    return to_pil(restore_tiles(torch.cat(blocks), *image.shape[-2:]))


def assess(dataset, paths, models):
    results = []
    examples = []
    quantization = defaultdict(list)
    example_indices = {index * len(paths) // min(3, len(paths)) for index in range(min(3, len(paths)))}
    for index, path in enumerate(paths):
        image = read_image(path)
        pil = to_pil(image)
        pixels = pil.width * pil.height
        decoded = {}
        for (method, values), (model, identifier, _) in models.items():
            stream = encode(image, model, identifier)
            restored = to_pil(decode(stream, model, identifier))
            blocks = math.ceil(pil.height / TILE_SIZE) * math.ceil(pil.width / TILE_SIZE)
            raw_bytes = HEADER.size + blocks * values
            psnr, ssim = image_quality(image, pil_to_tensor(restored).float().div(255))
            results.append({
                "dataset": dataset, "method": method, "setting": values,
                "image": path.name, "pixels": pixels, "bytes": len(stream),
                "uncompressed_code_bytes": raw_bytes, "psnr": psnr, "ssim": ssim,
            })
            if index < 100:
                plain = reconstruct_without_rounding(image, model)
                plain_psnr, plain_ssim = image_quality(image, pil_to_tensor(plain).float().div(255))
                quantization[method, values].append((plain_psnr, psnr, plain_ssim, ssim))
            if index in example_indices:
                decoded[method, values] = (len(stream), restored)
        for format_name in ("JPEG", "WebP"):
            for setting in QUALITY_LEVELS:
                size, restored = conventional(pil, format_name, setting)
                psnr, ssim = image_quality(image, pil_to_tensor(restored).float().div(255))
                results.append({
                    "dataset": dataset, "method": format_name, "setting": setting,
                    "image": path.name, "pixels": pixels, "bytes": size,
                    "uncompressed_code_bytes": "", "psnr": psnr, "ssim": ssim,
                })
                if index in example_indices:
                    decoded[(format_name, setting)] = (size, restored)
        if index in example_indices:
            method, values = max(models, key=lambda key: (key[0] != "IC64", key[1]))
            target_size, target = decoded[method, values]
            panels = [("Исходник", pil), (f"{method} · {target_size} Б", target)]
            for format_name in ("JPEG", "WebP"):
                size, restored = min(
                    (decoded[(format_name, setting)] for setting in QUALITY_LEVELS),
                    key=lambda item: abs(item[0] - target_size),
                )
                panels.append((f"{format_name} · {size} Б", restored))
            examples.append(panels)
        if (index + 1) % 100 == 0 or index + 1 == len(paths):
            print(f"{dataset}: {index + 1}/{len(paths)}", flush=True)
    ablation = []
    for (method, values), measured in quantization.items():
        plain, quantized, plain_ssim, quantized_ssim = np.mean(measured, axis=0)
        ablation.append({
            "dataset": dataset, "method": method, "latent_values": values, "images": len(measured),
            "float_psnr": plain, "int8_psnr": quantized, "psnr_difference": quantized - plain,
            "float_ssim": plain_ssim, "int8_ssim": quantized_ssim,
        })
    return results, examples, ablation


def summarize(results):
    groups = defaultdict(list)
    for row in results:
        groups[(row["dataset"], row["method"], row["setting"])].append(row)
    summary = []
    for (dataset, method, setting), rows in sorted(groups.items()):
        pixels = sum(row["pixels"] for row in rows)
        bytes_total = sum(row["bytes"] for row in rows)
        raw_code = sum(row["uncompressed_code_bytes"] for row in rows) if method.startswith("IC64") else 0
        summary.append({
            "dataset": dataset, "method": method, "setting": setting,
            "images": len(rows), "bpp": 8 * bytes_total / pixels,
            "mean_bytes": bytes_total / len(rows), "rgb_compression_ratio": 3 * pixels / bytes_total,
            "raw_code_bpp": 8 * raw_code / pixels if raw_code else "",
            "psnr": sum(row["psnr"] for row in rows) / len(rows),
            "ssim": sum(row["ssim"] for row in rows) / len(rows),
        })
    return summary


def matched_rates(results):
    rows = []
    for learned in (row for row in results if row["method"].startswith("IC64")):
        rate = learned["bpp"]
        for method in ("JPEG", "WebP"):
            baseline = sorted(
                (row for row in results if row["dataset"] == learned["dataset"] and row["method"] == method),
                key=lambda row: row["bpp"],
            )
            points = [row["bpp"] for row in baseline]
            comparable = bool(points and points[0] <= rate <= points[-1])
            psnr = float(np.interp(rate, points, [row["psnr"] for row in baseline])) if comparable else None
            ssim = float(np.interp(rate, points, [row["ssim"] for row in baseline])) if comparable else None
            rows.append({
                "dataset": learned["dataset"], "method": learned["method"],
                "latent_values": learned["setting"], "bpp": rate,
                "baseline": method, "baseline_psnr": psnr, "ic64_psnr": learned["psnr"],
                "psnr_difference": learned["psnr"] - psnr if comparable else None,
                "baseline_ssim": ssim, "ic64_ssim": learned["ssim"],
                "ssim_difference": learned["ssim"] - ssim if comparable else None,
            })
    return rows


def save_figures(output, summary, all_examples):
    figure, axes = plt.subplots(len(all_examples), 2, figsize=(10, 3.9 * len(all_examples)), squeeze=False, layout="constrained")
    for (dataset, examples), row in zip(all_examples.items(), axes):
        for panel, metric in zip(row, ("psnr", "ssim")):
            for method in dict.fromkeys(entry["method"] for entry in summary):
                points = sorted(
                    (entry for entry in summary if entry["dataset"] == dataset and entry["method"] == method),
                    key=lambda entry: entry["bpp"],
                )
                panel.plot([entry["bpp"] for entry in points], [entry[metric] for entry in points], "o-", label=method)
                if method == "IC64":
                    for entry in points:
                        panel.annotate(str(entry["setting"]), (entry["bpp"], entry[metric]), xytext=(5, -12), textcoords="offset points")
            panel.set(title=dataset, xlabel="Бит на пиксель", ylabel=metric.upper())
            panel.grid(alpha=0.25)
            panel.legend()
        gallery, panels = plt.subplots(len(examples), 4, figsize=(11, 2.8 * len(examples)), squeeze=False, layout="constrained")
        for images, axes_row in zip(examples, panels):
            for (title, image), panel in zip(images, axes_row):
                panel.imshow(image)
                panel.set_title(title)
                panel.axis("off")
        gallery.savefig(output / f"{dataset.lower()}_examples.png", dpi=150)
        plt.close(gallery)
    figure.savefig(output / "rate_distortion.png", dpi=150)
    plt.close(figure)


def save_training_plot(output, models):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for (method, values), (_, _, directory) in models.items():
        rows = read_rows(directory / "epochs.csv")
        for axis, key, title in (
            (axes[0], "train_mse", "Обучение"),
            (axes[1], "validation_mse", "Валидация"),
        ):
            label = str(values) if method == "IC64" else method
            axis.plot([int(row["epoch"]) for row in rows], [float(row[key]) for row in rows], "o-", label=label)
            axis.set(title=title, xlabel="Эпоха", ylabel="MSE")
            axis.legend(title="Чисел на блок")
    figure.savefig(output / "training_curves.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Сравнить IC64, JPEG и WebP на одинаковых изображениях")
    parser.add_argument("--data", type=Path, default=Path("data/tiny-imagenet-200"))
    parser.add_argument("--kodak", type=Path, default=Path("data/kodak"))
    parser.add_argument("--runs", type=Path, default=Path("data/runs"))
    parser.add_argument("--pyramid-runs", type=Path, help="Папка обучения пирамидального варианта")
    parser.add_argument("--output", type=Path, default=Path("data/benchmark"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--channels", type=int, nargs="+", choices=LATENT_CHANNELS, default=LATENT_CHANNELS)
    parser.add_argument("--limit", type=int, help="Ограничение числа изображений для пробного прогона")
    args = parser.parse_args()
    if not features.check("webp"):
        parser.error("В Pillow нужна поддержка WebP")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть положительным")
    models = {}
    configs = set()
    choices = [("IC64", LATENT_SIDE**2 * channels, args.runs) for channels in args.channels]
    if args.pyramid_runs is not None:
        choices.append(("IC64-пирамида", 1024, args.pyramid_runs))
    for method, values, runs in choices:
        directory = runs / f"latent-{values}"
        path = directory / "best.pt"
        model, identifier = load_model(path, args.device)
        settings = torch.load(path, weights_only=True, map_location="cpu")["config"]
        configs.add((settings["classes"], settings["seed"]))
        models[method, values] = model, identifier, directory
    if len(configs) != 1:
        parser.error("Все кодеки должны быть обучены на одном разбиении")
    classes, seed = configs.pop()
    tiny = tiny_image_splits(args.data, classes, seed)["test"]
    kodak = sorted(args.kodak.glob("kodim*.png"))
    if len(kodak) != 24:
        parser.error("В папке Kodak должно быть 24 изображения")

    args.output.mkdir(parents=True, exist_ok=True)
    details, ablation, all_examples = [], [], {}
    for name, paths in (("TinyImageNet", tiny), ("Kodak", kodak)):
        rows, previews, quantization = assess(name, paths[:args.limit], models)
        details.extend(rows)
        ablation.extend(quantization)
        all_examples[name] = previews
    summary = summarize(details)
    save_rows(args.output / "per_image.csv", details)
    save_rows(args.output / "comparison.csv", summary)
    save_rows(args.output / "matched_rates.csv", matched_rates(summary))
    save_rows(args.output / "quantization.csv", ablation)
    save_figures(args.output, summary, all_examples)
    save_training_plot(args.output, models)
    write_report(args.output, args.runs, args.pyramid_runs)


if __name__ == "__main__":
    main()
