"""Run with: python -m unittest discover -s experiments -p test_weight_partitions.py"""
from pathlib import Path
import shutil
import tempfile
import unittest

import torch

from models.inference import Predictor, ROOT, load_model


class WeightPartitionTests(unittest.TestCase):
    def test_partitioned_models_match_original_loading(self):
        for name in ('mini', 'small'):
            with self.subTest(model=name), tempfile.TemporaryDirectory() as temporary:
                directory = ROOT/name
                parts = sorted(directory.glob('model.safetensors.part-*'))
                self.assertGreater(len(parts), 1)
                for part in parts:
                    self.assertLess(part.stat().st_size, 50_000_000)
                    self.assertGreater(part.stat().st_size, 0)
                original = Path(temporary)
                with (original/'model.safetensors').open('wb') as output:
                    for part in parts:
                        output.write(part.read_bytes())
                shutil.copyfile(directory/'config.json', original/'config.json')
                predictor = Predictor(name, device='cpu')
                baseline = load_model(original).eval()
                inputs = predictor.tokenizer('The company declared a quarterly dividend.', return_tensors='pt')
                with torch.inference_mode():
                    torch.testing.assert_close(predictor.model(**inputs).logits,
                                               baseline(**inputs).logits, rtol=0, atol=0)
                result = predictor.predict('The company declared a quarterly dividend.')
                self.assertEqual(len(result['predictions']), 129)
                self.assertTrue(all(0 <= row['probability'] <= 1 for row in result['predictions']))

    def test_tiny_still_loads(self):
        result = Predictor('tiny', device='cpu').predict('The company appointed a new chief executive officer.')
        self.assertEqual(len(result['predictions']), 129)

    def test_missing_or_mixed_parts_fail_before_loading(self):
        cases = [
            ['model.safetensors.part-00001-of-00003', 'model.safetensors.part-00003-of-00003'],
            ['model.safetensors.part-00002-of-00002'],
            ['model.safetensors.part-00001-of-00002', 'model.safetensors.part-00002-of-00003'],
        ]
        for names in cases:
            with self.subTest(parts=names), tempfile.TemporaryDirectory() as temporary:
                for name in names:
                    (Path(temporary)/name).touch()
                with self.assertRaisesRegex(ValueError, 'Incomplete or inconsistent'):
                    load_model(temporary)

    def test_no_weights_has_clear_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(FileNotFoundError, 'No model weights'):
                load_model(temporary)


if __name__ == '__main__':
    unittest.main()
