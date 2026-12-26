import unittest

import torch

from image_codec.codec import HEADER, MAGIC, VERSION, decode, encode, to_pil
from image_codec.model import LATENT_CHANNELS, PyramidCodec, TileCodec, fake_quantize, restore_tiles, tiles


class CodecTests(unittest.TestCase):
    def test_training_keeps_gradient_through_quantization(self):
        latent = torch.tensor([0.11, -0.75], requires_grad=True)
        quantized = fake_quantize(latent)
        quantized.sum().backward()
        torch.testing.assert_close(latent.grad, torch.ones_like(latent))
        torch.testing.assert_close(quantized.detach() * 127, (latent.detach() * 127).round())

    def test_padding_preserves_every_original_pixel(self):
        image = torch.rand(3, 63, 135)
        blocks = tiles(image)
        self.assertEqual(blocks.shape, (3, 3, 64, 64))
        torch.testing.assert_close(restore_tiles(blocks, 63, 135), image)

    def test_pyramid_keeps_base_and_residual_in_a_1024_value_code(self):
        model = PyramidCodec().eval()
        image = torch.rand(3, 64, 64)
        identifier = b"p" * 16
        with torch.inference_mode():
            self.assertEqual(model.encoder(image.unsqueeze(0)).shape, (1, 16, 8, 8))
            expected = model(image.unsqueeze(0))[0]
        torch.testing.assert_close(decode(encode(image, model, identifier), model, identifier), expected)

    def test_network_and_bitstream_agree_at_every_rate(self):
        identifier = b"a" * 16
        image = torch.rand(3, 66, 131)
        for channels in LATENT_CHANNELS:
            with self.subTest(channels=channels):
                model = TileCodec(channels).eval()
                stream = encode(image, model, identifier)
                restored = decode(stream, model, identifier)
                expected = restore_tiles(model(tiles(image)).detach(), 66, 131)
                torch.testing.assert_close(restored, expected)
                self.assertEqual(to_pil(restored).size, (131, 66))

    def test_decoder_rejects_mismatched_and_incomplete_files(self):
        model = TileCodec(4).eval()
        identifier = b"a" * 16
        stream = encode(torch.zeros(3, 64, 64), model, identifier)
        with self.assertRaises(ValueError):
            decode(stream, model, b"b" * 16)
        excessive_padding = HEADER.pack(MAGIC, VERSION, 4, 1, 16_777_216, identifier) + stream[HEADER.size:]
        for broken in (stream[:HEADER.size], stream[:-2], stream + b"x", excessive_padding):
            with self.subTest(length=len(broken)), self.assertRaises(ValueError):
                decode(broken, model, identifier)


if __name__ == "__main__":
    unittest.main()
