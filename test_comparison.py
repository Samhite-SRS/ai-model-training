"""Offline comparison checks. Test weights are synthetic, never deployed."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import torch
from torchvision import models

import camera


class ComparisonTest(unittest.TestCase):
    def test_comparison(self):
        photo = camera.ROOT / camera.SAMPLES['/sample/safety']
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'test.pth'
            net = models.resnet18(weights=None, num_classes=3)
            with torch.no_grad():
                net.fc.weight.zero_()
                net.fc.bias.copy_(torch.tensor([0., 4., 0.]))
            state = dict(architecture='resnet18', image_size=224,
                         class_to_idx={'no_eyewear': 0, 'safety_glasses': 1, 'regular_glasses': 2},
                         model_state_dict=net.state_dict())
            torch.save(state, path)
            with patch.object(camera, 'KAGGLE_PATH', path):
                engine = camera.Analyzer()
            result = engine.analyze(camera.decode(photo.read_bytes()))
            self.assertEqual(result['kaggle']['label'], 'safety_glasses')
            self.assertGreater(result['kaggle']['score'], .95)
            blank = engine.analyze(Image.new('RGB', (300, 300), 'gray'))
            self.assertEqual(blank['label'], 'review')
            self.assertNotIn('kaggle', blank)
            engine.kaggle = None
            fallback = engine.analyze(camera.decode(photo.read_bytes()))
            self.assertEqual(fallback['kaggle']['label'], 'error')
            self.assertEqual(fallback['label'], result['label'])
            self.assertEqual(fallback['box'], result['box'])
