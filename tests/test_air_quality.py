"""Các kiểm thử nhỏ chạy ngoại tuyến, không cần tải bộ dữ liệu."""

import unittest

import numpy as np
import pandas as pd

from air_quality.data import INPUTS, RAW, SENSORS, THRESHOLD, dataset, features, load_uci, target
from air_quality.experiment import TEST_START, classification_metrics, validation_folds
from predict import predict


def readings():
    times = pd.date_range("2004-09-30 23:00", periods=4, freq="h")
    df = pd.DataFrame(1.0, index=times, columns=INPUTS)
    df["CO(GT)"] = [2.6, 10, 30, 1]
    df["NO2(GT)"] = [113, 100, 20, 201]
    return df


class AirQualityTests(unittest.TestCase):
    @unittest.skipUnless(RAW.is_file(), "Chưa tải dữ liệu UCI")
    def test_uci_sample_counts(self):
        raw = load_uci()
        x, y = dataset(raw)
        self.assertEqual(len(raw), 9357)
        self.assertEqual(target(raw).count(), 7258)
        self.assertEqual(x.shape, (6941, 11))
        self.assertTrue(x.index.is_monotonic_increasing)
        self.assertEqual((x.index >= TEST_START).sum(), 1358)
        self.assertEqual(y.iloc[0], 57)

    def test_breakpoints_units_rounding_and_threshold(self):
        scores = target(readings())
        self.assertEqual(scores.tolist(), [57, 50, 100, 100])
        self.assertEqual((scores > THRESHOLD).tolist(), [True, False, True, True])

    def test_filter_invalid_label_and_sensor_outage(self):
        df = readings()
        df.loc[df.index[0], "CO(GT)"] = -200
        df.loc[df.index[1], "NO2(GT)"] = np.nan
        df.loc[df.index[2], SENSORS] = -200
        df.loc[df.index[3], SENSORS[0]] = -200
        x, y = dataset(df)
        self.assertEqual(y.tolist(), [100])
        self.assertTrue(pd.isna(x.iloc[0, 0]))

    def test_reference_measurements_do_not_enter_features(self):
        df = readings()
        original = features(df)
        df["NO2(GT)"] = 1000
        df["CO(GT)"] = 120
        df["NOx(GT)"] = 500
        pd.testing.assert_frame_equal(features(df), original)
        self.assertEqual(original.shape, (4, 11))

    def test_folds_are_chronological_and_before_test(self):
        times = pd.date_range("2004-09-01", "2005-02-28", freq="D")
        folds = validation_folds(times)
        self.assertEqual(len(folds), 4)
        for train, valid in folds:
            self.assertLess(times[train].max(), times[valid].min())
            self.assertLess(times[valid].max(), TEST_START)
        self.assertEqual(sum(len(v) for _, v in folds), 123)

    def test_metrics_have_positive_class_one(self):
        m = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], [0.2, 0.55, 0.8, 0.9])
        self.assertEqual([m[k] for k in ("tn", "fp", "fn", "tp")], [1, 1, 0, 2])
        self.assertAlmostEqual(m["balanced_accuracy"], 0.75)
        self.assertEqual(m["roc_auc"], 1.0)

    def test_reject_missing_column_or_all_sensors(self):
        with self.assertRaises(ValueError):
            predict(readings(), {})
        df = readings().rename_axis("timestamp").reset_index()
        df[SENSORS] = -200
        with self.assertRaises(ValueError):
            predict(df, {})


if __name__ == "__main__":
    unittest.main()
