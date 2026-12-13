import importlib.util
import unittest
from pathlib import Path

import numpy as np


class TrajectoryAUCTest(unittest.TestCase):
    def test_both_implementations(self):
        root = Path(__file__).resolve().parents[1] / 'code'
        for folder in ('basd', 'aarlc/ddxplus_code'):
            with self.subTest(folder=folder):
                spec = importlib.util.spec_from_file_location('metrics', root / folder / 'metrics.py')
                metrics = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(metrics)
                auc = metrics.kl_trajectory_auc
                self.assertEqual(auc([1], [0]), 0)
                np.testing.assert_allclose(
                    auc([[0, 1, 1], [1, 1, 0]], [[0, .25, 1], [1, .25, 0]]),
                    [.875, -.875],
                )
