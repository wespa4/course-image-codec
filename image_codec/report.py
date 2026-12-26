import csv
from pathlib import Path


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def number(value, digits=2):
    rounded = round(float(value), digits)
    return f"{0 if rounded == 0 else rounded:.{digits}f}".replace(".", ",")


def write_report(output, runs, pyramid_runs=None):
    summary = read_rows(output / "comparison.csv")
    matched = read_rows(output / "matched_rates.csv")
    quantization = read_rows(output / "quantization.csv")
    checkpoints = [("IC64", row) for row in read_rows(runs / "checkpoints.csv")]
    if pyramid_runs is not None:
        checkpoints.extend(("IC64-пирамида", row) for row in read_rows(pyramid_runs / "checkpoints.csv"))
    splits = {row["split"]: int(row["images"]) for row in read_rows(runs / "splits.csv")}
    learned = [row for row in summary if row["method"].startswith("IC64")]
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
        "| Вариант | Чисел на блок | Лучшая эпоха | MSE на валидации |",
        "|---|---:|---:|---:|",
    ]
    for method, row in checkpoints:
        lines.append(f"| {method} | {row['latent_values']} | {row['epoch']} | {number(row['validation_mse'], 5)} |")
    if pyramid_runs is not None:
        lines.extend([
            "",
            "Для сравнения архитектур добавлен вариант с теми же 1024 значениями на блок. "
            "Из них 768 хранят цветовую основу 16×16, ещё 256 — код остатка между этой основой и исходным блоком.",
        ])
    lines.extend([
        "",
        "## Размер и качество", "",
        "Битрейт рассчитан по фактической длине файлов вместе с заголовками. "
        "PSNR и SSIM (RGB, равномерное окно 7×7) усреднены по изображениям. Перед подсчётом метрик выход IC64 "
        "переведён в 8-битный RGB, как при сохранении восстановленного PNG.",
        "",
        "| Набор | Вариант | Фото | Чисел на блок | Бит/пиксель | До zlib, бит/пиксель | PSNR, дБ | SSIM | Сжатие к RGB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in learned:
        lines.append(
            f"| {row['dataset']} | {row['method']} | {row['images']} | {row['setting']} | {number(row['bpp'], 3)} | "
            f"{number(row['raw_code_bpp'], 3)} | {number(row['psnr'])} | {number(row['ssim'], 3)} | "
            f"{number(row['rgb_compression_ratio'], 1)}× |"
        )
    lines.extend([
        "", "## Сравнение при близком битрейте", "",
        "Для JPEG и WebP значения между измеренными точками получены линейной интерполяцией. "
        "В таблице есть только те пары, для которых фактический битрейт IC64 попал в измеренный диапазон.",
        "",
        "| Набор | Вариант | Чисел на блок | Кодек | Бит/пиксель | PSNR IC64 | PSNR другого кодека | Разница IC64, дБ |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ])
    for row in matched:
        if row["baseline_psnr"]:
            lines.append(
                f"| {row['dataset']} | {row['method']} | {row['latent_values']} | {row['baseline']} | {number(row['bpp'], 3)} | "
                f"{number(row['ic64_psnr'])} | {number(row['baseline_psnr'])} | {number(row['psnr_difference'])} |"
            )
    lines.extend([
        "", "## Что меняет округление", "",
        "Те же веса проверены с округлением кода до int8 и с прямой передачей значений энкодера "
        "в декодер. Это сравнение отделяет эффект округления от ошибок самой модели.",
        "",
        "| Набор | Вариант | Чисел на блок | Фото | PSNR без округления | PSNR int8 | Разница int8, дБ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in quantization:
        lines.append(
            f"| {row['dataset']} | {row['method']} | {row['latent_values']} | {row['images']} | "
            f"{number(row['float_psnr'], 3)} | {number(row['int8_psnr'], 3)} | {number(row['psnr_difference'], 3)} |"
        )
    lines.extend(["", "## Выводы", ""])
    for dataset in sorted({row["dataset"] for row in learned}):
        codes = [row for row in learned if row["dataset"] == dataset and row["method"] == "IC64"]
        best = max(codes, key=lambda row: float(row["psnr"]))
        lines.append(
            f"На {dataset} среди обычных автоэнкодеров лучший PSNR получился у кода из {best['setting']} чисел. "
            f"Он дал {number(best['psnr'])} дБ при {number(best['bpp'], 3)} бит/пиксель."
        )
        if pyramid_runs is not None and any(int(row["setting"]) == 1024 for row in codes):
            pyramid = next(row for row in learned if row["dataset"] == dataset and row["method"] == "IC64-пирамида")
            plain = next(row for row in codes if int(row["setting"]) == 1024)
            difference = float(pyramid["psnr"]) - float(plain["psnr"])
            lines.append(
                f"Замена обычного кода из 1024 чисел на цветовую основу с остатком изменила PSNR "
                f"на {number(difference)} дБ. Фактический битрейт изменился с "
                f"{number(plain['bpp'], 3)} до {number(pyramid['bpp'], 3)} бит/пиксель."
            )
        lines.append("")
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
        f"Округление изменило средний PSNR не более чем на "
        f"{number(max(abs(float(row['psnr_difference'])) for row in quantization), 3)} дБ "
        "на проверенной подвыборке. Основной вклад в ошибку здесь даёт само восстановление.",
        "",
        "Блоки декодируются независимо. Это упрощает восстановление фотографий произвольного размера, "
        "но на границах блоков возможны видимые переходы.",
        "",
        "- [Кривые обучения](training_curves.png)",
        "- [Графики битрейта и качества](rate_distortion.png)",
        "- [Все измерения](comparison.csv) и [сравнение при близком битрейте](matched_rates.csv)",
        "- [Сравнение с округлением и без него](quantization.csv)",
    ])
    (output / "report.md").write_text("\n".join(lines) + "\n")
