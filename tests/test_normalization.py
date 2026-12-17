"""Numerical and validation tests for the standalone normalization module."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from src.core import normalization as norm


class NormalizationTests(unittest.TestCase):
    def setUp(self):
        self.cst = np.array([[1., 4.], [3., 4.]])
        self.flow = np.array([[1., -2.], [np.e, 0.], [np.e ** 2, 2.]])
        self.targets = np.array([[-1., np.exp(-3), -2.],
                                 [0., np.exp(-2), 0.],
                                 [1., np.exp(-1), 2.]])
        self.inputs = np.column_stack((self.cst[[0, 0, 1]], self.flow))
        self.stats = norm.fit(self.cst, self.flow, self.targets)

    def test_statistics_and_known_values(self):
        self.assertEqual(self.stats["inputs"]["CST"],
                         {"mean": [2., 4.], "std": [1., 1.]})
        self.assertAlmostEqual(self.stats["inputs"]["Re"]["mean"], 1.)
        self.assertAlmostEqual(self.stats["targets"]["CD"]["mean"], -2.)
        scale = np.sqrt(1.5)
        expected = np.array([[-scale] * 3, [0.] * 3, [scale] * 3])
        assert_allclose(norm.transform_targets(self.targets, self.stats), expected,
                        atol=1e-14)
        assert_allclose(norm.transform_inputs(self.inputs, self.stats),
                        [[-1., 0., -scale, -scale], [-1., 0., 0., 0.],
                         [1., 0., scale, scale]], atol=1e-14)

    def test_round_trip_shapes_and_no_mutation(self):
        stats_before = copy.deepcopy(self.stats)
        for values, forward, backward in (
            (self.inputs, norm.transform_inputs, norm.inverse_inputs),
            (self.targets, norm.transform_targets, norm.inverse_targets),
        ):
            for data in (values, values[0], values[:0], values[::-1]):
                original = data.copy()
                transformed = forward(data, self.stats)
                self.assertEqual(transformed.shape, data.shape)
                assert_allclose(backward(transformed, self.stats), data, atol=1e-14)
                assert_array_equal(data, original)
        self.assertEqual(self.stats, stats_before)

    def test_fit_does_not_mutate_training_data(self):
        arrays = (self.cst, self.flow, self.targets)
        originals = [array.copy() for array in arrays]
        norm.fit(*arrays)
        for actual, expected in zip(arrays, originals):
            assert_array_equal(actual, expected)

    def test_constant_columns_and_integer_data(self):
        stats = norm.fit(np.array([[2, 3]]), np.array([[100, 4]]),
                         np.array([[0, 1, -2]]))
        inputs = np.array([[2, 3, 100, 4], [3, 5, 200, 8]])
        assert_array_equal(norm.transform_inputs(inputs[:1], stats), [[0.] * 4])
        assert_allclose(norm.inverse_inputs(norm.transform_inputs(inputs, stats),
                                           stats), inputs)
        assert_allclose(norm.inverse_targets(np.zeros(3), stats), [0, 1, -2])

    def test_invalid_training_arrays(self):
        for cst, flow, targets in (
            (self.cst[0], self.flow, self.targets),
            (self.cst[:0], self.flow, self.targets),
            (self.cst, self.flow[:, :1], self.targets),
            (self.cst, self.flow, self.targets[:, :2]),
            (self.cst, self.flow[:1], self.targets),
            (self.cst, -self.flow, self.targets),
            (self.cst, self.flow, -self.targets),
        ):
            with self.subTest(shapes=(cst.shape, flow.shape, targets.shape)):
                with self.assertRaises(ValueError):
                    norm.fit(cst, flow, targets)

    def test_invalid_transform_data(self):
        for forward, data, index in (
            (norm.transform_inputs, self.inputs, -2),
            (norm.transform_targets, self.targets, 1),
        ):
            for value in (0., -1., np.nan, np.inf):
                invalid = data.copy()
                invalid[0, index] = value
                with self.assertRaises(ValueError):
                    forward(invalid, self.stats)
            for invalid in (data[:, :-1], data[None], np.array(1.)):
                with self.assertRaises(ValueError):
                    forward(invalid, self.stats)

    def test_json_round_trip_and_invalid_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "normalization.json"
            norm.save_stats(self.stats, path)
            loaded = norm.load_stats(path)
            self.assertEqual(loaded, self.stats)
            assert_allclose(norm.transform_inputs(self.inputs, loaded),
                            norm.transform_inputs(self.inputs, self.stats))
            for invalid in ({}, {"inputs": []}, None):
                path.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaises(ValueError):
                    norm.load_stats(path)
        for std in (0., -1., np.nan, np.inf, [1.]):
            invalid = copy.deepcopy(self.stats)
            invalid["targets"]["CD"]["std"] = std
            with self.assertRaises(ValueError):
                norm.inverse_targets(self.targets, invalid)

    def test_inverse_exponential_out_of_range(self):
        for value in (1e6, -1e6):
            with self.assertRaises(ValueError):
                norm.inverse_targets(np.array([0., value, 0.]), self.stats)
