import argparse
from pathlib import Path

from .codec import decode, encode, load_model, read_image, to_pil


def main():
    parser = argparse.ArgumentParser(description="Сохранение и восстановление изображений в формате IC64")
    parser.add_argument("command", choices=("encode", "decode"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Входной и выходной файлы должны отличаться")
    model, model_id = load_model(args.weights, args.device)
    if args.command == "encode":
        image = read_image(args.input)
        stream = encode(image, model, model_id)
        args.output.write_bytes(stream)
        _, height, width = image.shape
        print(f"{len(stream)} байт, {8 * len(stream) / (height * width):.3f} бит/пиксель")
    else:
        restored = decode(args.input.read_bytes(), model, model_id)
        to_pil(restored).save(args.output, format="PNG")


if __name__ == "__main__":
    main()
