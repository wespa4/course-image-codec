import unittest

import torch

from image_codec.benchmark import image_quality, matched_rates


class BenchmarkTests(unittest.TestCase):
    def test_quality_detects_perfect_and_degraded_images(self):
        reference = torch.rand(3, 32, 32)
        perfect = image_quality(reference, reference)
        degraded = image_quality(reference, reference * 0.6)
        self.assertAlmostEqual(perfect[1], 1.0, places=5)
        self.assertGreater(perfect[0], degraded[0])
        self.assertGreater(perfect[1], degraded[1])

    def test_matched_rate_does_not_extrapolate(self):
        rows = [
            {"dataset": "sample", "method": "IC64", "setting": 256, "bpp": 0.7, "psnr": 26, "ssim": 0.85},
            {"dataset": "sample", "method": "JPEG", "bpp": 1.0, "psnr": 30, "ssim": 0.9},
            {"dataset": "sample", "method": "WebP", "bpp": 0.5, "psnr": 25, "ssim": 0.8},
            {"dataset": "sample", "method": "WebP", "bpp": 0.9, "psnr": 29, "ssim": 0.9},
        ]
        jpeg, webp = matched_rates(rows)
        self.assertIsNone(jpeg["baseline_psnr"])
        self.assertAlmostEqual(webp["baseline_psnr"], 27)
        self.assertAlmostEqual(webp["psnr_difference"], -1)


if __name__ == "__main__":
    unittest.main()
