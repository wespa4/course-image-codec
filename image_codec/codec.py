import hashlib
import io
import struct
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import pil_to_tensor

from .model import LATENT_CHANNELS, LATENT_SIDE, TILE_SIZE, build_model, quantize, restore_tiles, tiles


HEADER = struct.Struct(">4sBBII16s")
MAGIC = b"IC64"
VERSION = 1
MAX_PIXELS = 16_777_216


def checked_grid(height, width):
    rows = (height + TILE_SIZE - 1) // TILE_SIZE
    columns = (width + TILE_SIZE - 1) // TILE_SIZE
    if height < 1 or width < 1 or rows * columns * TILE_SIZE**2 > MAX_PIXELS:
        raise ValueError("Invalid dimensions or image exceeds the format's pixel limit")
    return rows, columns


def load_model(path, device):
    weights = Path(path).read_bytes()
    checkpoint = torch.load(io.BytesIO(weights), weights_only=True, map_location="cpu")
    model = build_model(checkpoint["channels"], checkpoint.get("architecture", "plain"))
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), hashlib.sha256(weights).digest()[:16]


def read_image(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        checked_grid(image.height, image.width)
        return pil_to_tensor(image.convert("RGB")).float().div(255)


def to_pil(tensor):
    pixels = (tensor.detach().clamp(0, 1).mul(255).round().to(torch.uint8).cpu().permute(1, 2, 0))
    return Image.fromarray(pixels.numpy())


@torch.inference_mode()
def encode(image, model, model_id, batch_size=32):
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("Expected an RGB tensor with dimensions C × H × W")
    _, height, width = image.shape
    checked_grid(height, width)
    if len(model_id) != 16 or batch_size < 1:
        raise ValueError("Invalid model identifier or batch size")
    device = next(model.parameters()).device
    codes = [quantize(model.encoder(blocks.to(device))).cpu().numpy().tobytes()
             for blocks in tiles(image).split(batch_size)]
    header = HEADER.pack(MAGIC, VERSION, model.channels, height, width, model_id)
    return header + zlib.compress(b"".join(codes))


@torch.inference_mode()
def decode(stream, model, model_id, batch_size=32):
    if len(stream) <= HEADER.size or batch_size < 1:
        raise ValueError("Incomplete file or invalid batch size")
    magic, version, channels, height, width, fingerprint = HEADER.unpack_from(stream)
    if magic != MAGIC or version != VERSION:
        raise ValueError("Unknown format or version")
    rows, columns = checked_grid(height, width)
    if channels not in LATENT_CHANNELS:
        raise ValueError("Invalid latent size")
    if fingerprint != model_id or channels != model.channels:
        raise ValueError("The decoder checkpoint differs from the one used to encode the image")
    expected = rows * columns * channels * LATENT_SIDE**2
    inflater = zlib.decompressobj()
    try:
        codes = inflater.decompress(stream[HEADER.size:], expected + 1)
    except zlib.error as error:
        raise ValueError("Cannot decompress the latent stream") from error
    if len(codes) != expected or not inflater.eof or inflater.unused_data or inflater.unconsumed_tail:
        raise ValueError("Invalid latent length or trailing data")
    latent = torch.from_numpy(np.frombuffer(codes, dtype=np.int8).copy()).float().div(127)
    latent = latent.reshape(-1, channels, LATENT_SIDE, LATENT_SIDE)
    device = next(model.parameters()).device
    blocks = torch.cat([model.decoder(batch.to(device)).cpu() for batch in latent.split(batch_size)])
    return restore_tiles(blocks, height, width)
