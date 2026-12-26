import csv
from pathlib import Path


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def number(value, digits=2):
    return f"{float(value):.{digits}f}".replace(".", ",")


def write_report(output, runs):
    summary = read_rows(output / "comparison.csv")
    matched = read_rows(output / "matched_rates.csv")
    checkpoints = read_rows(runs / "checkpoints.csv")
    splits = {row["split"]: int(row["images"]) for row in read_rows(runs / "splits.csv")}
    learned = [row for row in summary if row["method"] == "IC64"]
    lines = [
        "# Сравнение IC64 с JPEG и WebP",
        "",
        "Файл IC64 хранит квантованные значения и размеры исходного изображения. "
        "На одно изображение передаётся только этот файл. Веса энкодера и декодера общие для всех изображений.",
        "",
        f"Для обучения использовано {splits['train']} блоков Tiny ImageNet, для выбора весов — "
        f"{splits['validation']}. Тест Tiny ImageNet взят из отдельной размеченной части. "
        "Фотографии Kodak обрабатываются в исходном разрешении. "
        "IC64 дополняет края и кодирует блоками 64×64, после восстановления дополнение обрезается.",
        "",
        "## Обучение", "",
        "| Чисел на блок | Лучшая эпоха | MSE на валидации |",
        "|---:|---:|---:|",
    ]
    for row in checkpoints:
        lines.append(f"| {row['latent_values']} | {row['epoch']} | {number(row['validation_mse'], 5)} |")
    lines.extend([
        "",
        "## Размер и качество", "",
        "Битрейт рассчитан по фактической длине файлов вместе с заголовками. "
        "PSNR и SSIM (RGB, равномерное окно 7×7) усреднены по изображениям. Перед подсчётом метрик выход IC64 "
        "переведён в 8-битный RGB, как при сохранении восстановленного PNG.",
        "",
        "| Набор | Фото | Чисел на блок | Бит/пиксель | До zlib, бит/пиксель | PSNR, дБ | SSIM | Сжатие к RGB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in learned:
        lines.append(
            f"| {row['dataset']} | {row['images']} | {row['setting']} | {number(row['bpp'], 3)} | "
            f"{number(row['raw_code_bpp'], 3)} | {number(row['psnr'])} | {number(row['ssim'], 3)} | "
            f"{number(row['rgb_compression_ratio'], 1)}× |"
        )
    lines.extend([
        "", "## Сравнение при близком битрейте", "",
        "Для JPEG и WebP значения между измеренными точками получены линейной интерполяцией. "
        "В таблице есть только те пары, для которых фактический битрейт IC64 попал в измеренный диапазон.",
        "",
        "| Набор | Чисел на блок | Кодек | Бит/пиксель | PSNR IC64 | PSNR другого кодека | Разница IC64, дБ |",
        "|---|---:|---|---:|---:|---:|---:|",
    ])
    for row in matched:
        if row["baseline_psnr"]:
            lines.append(
                f"| {row['dataset']} | {row['latent_values']} | {row['baseline']} | {number(row['bpp'], 3)} | "
                f"{number(row['ic64_psnr'])} | {number(row['baseline_psnr'])} | {number(row['psnr_difference'])} |"
            )
    lines.extend(["", "## Выводы", ""])
    for dataset in sorted({row["dataset"] for row in learned}):
        codes = sorted((row for row in learned if row["dataset"] == dataset), key=lambda row: int(row["setting"]))
        smallest, largest = codes[0], codes[-1]
        lines.append(
            f"На {dataset} при переходе от {smallest['setting']} к {largest['setting']} числам "
            f"PSNR изменился с {number(smallest['psnr'])} до {number(largest['psnr'])} дБ. "
            f"Битрейт при этом изменился с {number(smallest['bpp'], 3)} до {number(largest['bpp'], 3)} бит/пиксель."
        )
    for baseline in ("JPEG", "WebP"):
        differences = [
            float(row["psnr_difference"]) for row in matched if row["baseline"] == baseline and row["psnr_difference"]
        ]
        if differences:
            lines.append(
                f"В измеренном диапазоне разница IC64 относительно {baseline} по PSNR лежит "
                f"от {number(min(differences))} до {number(max(differences))} дБ."
            )
    lines.extend([
        "",
        "Блоки декодируются независимо. Это упрощает восстановление фотографий произвольного размера, "
        "но на границах блоков возможны видимые переходы.",
        "",
        "- [Кривые обучения](training_curves.png)",
        "- [Графики битрейта и качества](rate_distortion.png)",
        "- [Все измерения](comparison.csv) и [сравнение при близком битрейте](matched_rates.csv)",
    ])
    (output / "report.md").write_text("\n".join(lines) + "\n")
