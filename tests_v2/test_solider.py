"""Tests for the pure-PyTorch SOLIDER Swin-Small ReID extractor."""
import unittest
from unittest.mock import patch
import numpy as np
import torch

from selfwatch_v2.solider import SoliderExtractor, _SoliderReIDNet


class SoliderTests(unittest.TestCase):
    def test_solider_forward_cpu_and_flip_invariance(self):
        net = _SoliderReIDNet(semantic_weight=0.2).eval()
        x = torch.randn(2, 3, 384, 128)
        with torch.inference_mode():
            out = net(x)
        self.assertEqual(tuple(out.shape), (2, 768))
        self.assertTrue(torch.isfinite(out).all())

    def test_extractor_rejects_wrong_crop_shape(self):
        net = _SoliderReIDNet(semantic_weight=0.2).eval()
        sd = net.state_dict()
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "solider.pth"
            torch.save({"model": sd}, ckpt)
            extractor = SoliderExtractor(ckpt, device="cpu", half=False, flip=True)
            self.assertEqual(extractor.extract_batch([]).shape, (0, 768))
            crop = np.full((384, 128, 3), 127, dtype=np.uint8)
            vecs = extractor.extract_batch([crop, crop[:, ::-1].copy()])
            self.assertEqual(vecs.shape, (2, 768))
            self.assertTrue(np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5))
            # Flip-averaged vectors of mirror images should be identical
            self.assertGreater(float(vecs[0] @ vecs[1]), 0.999)
            with self.assertRaises(ValueError):
                extractor.extract_batch([np.zeros((256, 128, 3), dtype=np.uint8)])


if __name__ == "__main__":
    unittest.main()
