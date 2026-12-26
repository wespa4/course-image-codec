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
