import torch
from torch import nn
from torch.nn import functional as F


TILE_SIZE = 64
LATENT_SIDE = 8
LATENT_CHANNELS = (4, 8, 16)


def quantize(latent):
    return (latent.clamp(-1, 1) * 127).round().to(torch.int8)


def fake_quantize(latent):
    rounded = quantize(latent).to(latent.dtype) / 127
    return latent + (rounded - latent).detach()


def conv(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
        nn.GELU(),
    )


def upsample(in_channels, out_channels):
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), conv(in_channels, out_channels))


class TileCodec(nn.Module):
    def __init__(self, channels):
        super().__init__()
        if channels not in LATENT_CHANNELS:
            raise ValueError(f"Latent channels must be one of {LATENT_CHANNELS}")
        self.channels = channels
        self.encoder = nn.Sequential(
            conv(3, 32, stride=2),
            conv(32, 48, stride=2),
            conv(48, 64, stride=2),
            conv(64, 64),
            nn.Conv2d(64, channels, 1),
            nn.Tanh(),
        )
        self.decoder = nn.Sequential(
            conv(channels, 64),
            upsample(64, 48),
            upsample(48, 32),
            upsample(32, 24),
            nn.Conv2d(24, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, image):
        return self.decoder(fake_quantize(self.encoder(image)))


class PyramidEncoder(nn.Module):
    def __init__(self, residual):
        super().__init__()
        self.residual = residual

    def forward(self, image):
        base = F.avg_pool2d(image, 4)
        enlarged = F.interpolate(base, scale_factor=4, mode="bilinear", align_corners=False)
        low_band = F.pixel_unshuffle(base * 2 - 1, 2)
        return torch.cat((low_band, self.residual(image - enlarged)), dim=1)


class PyramidDecoder(nn.Module):
    def __init__(self, residual):
        super().__init__()
        self.residual = residual
        nn.init.zeros_(residual[-2].weight)
        nn.init.zeros_(residual[-2].bias)

    def forward(self, latent):
        base = (F.pixel_shuffle(latent[:, :12], 2) + 1) / 2
        enlarged = F.interpolate(base, scale_factor=4, mode="bilinear", align_corners=False)
        correction = (self.residual(latent[:, 12:]) - 0.5) * 0.5
        return (enlarged + correction).clamp(0, 1)


class PyramidCodec(TileCodec):
    def __init__(self):
        super().__init__(4)
        self.channels = 16
        self.encoder = PyramidEncoder(self.encoder)
        self.decoder = PyramidDecoder(self.decoder)


def build_model(channels, architecture="plain"):
    if architecture == "plain":
        return TileCodec(channels)
    if architecture == "pyramid" and channels == 16:
        return PyramidCodec()
    raise ValueError(f"Unknown configuration: {architecture}, {channels} channels")


def tiles(image):
    _, height, width = image.shape
    rows = (height + TILE_SIZE - 1) // TILE_SIZE
    columns = (width + TILE_SIZE - 1) // TILE_SIZE
    image = F.pad(
        image.unsqueeze(0),
        (0, columns * TILE_SIZE - width, 0, rows * TILE_SIZE - height),
        mode="replicate",
    )[0]
    return (
        image.reshape(3, rows, TILE_SIZE, columns, TILE_SIZE)
        .permute(1, 3, 0, 2, 4)
        .reshape(rows * columns, 3, TILE_SIZE, TILE_SIZE)
    )


def restore_tiles(blocks, height, width):
    rows = (height + TILE_SIZE - 1) // TILE_SIZE
    columns = (width + TILE_SIZE - 1) // TILE_SIZE
    return (
        blocks.reshape(rows, columns, 3, TILE_SIZE, TILE_SIZE)
        .permute(2, 0, 3, 1, 4)
        .reshape(3, rows * TILE_SIZE, columns * TILE_SIZE)[:, :height, :width]
    )
