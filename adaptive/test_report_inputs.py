"""CPU-only integration checks against the archived deployment evidence."""

import unittest

from . import report, six_report, two_report
from .dev import BASE
from .paired_results import hardware


class ArchivedReports(unittest.TestCase):
    def test_m04_does_not_read_the_unrelated_mirror_study(self):
        results = report.collect("m04")
        self.assertAlmostEqual(results["formal"][BASE]["AP"], 71.927, places=3)
        self.assertNotIn("mirror_loss", results["development"][BASE])

    def test_directional_selector_padding(self):
        doc = two_report.device()
        measured = doc["verified"]["cases"]["flip2"]["weights"]
        self.assertEqual(measured["selector_bytes"], 31836)
        self.assertEqual(measured["device_bytes"], 3364204)

    def test_six_mb_profiles_without_two_bit_weights(self):
        doc = hardware(six_report.bundle, six_report.options)
        self.assertEqual(len(doc["rows"]), 2 * len(six_report.options()))
        for entry in doc["verified"]["cases"].values():
            self.assertNotIn("2", entry["weights"]["counts_by_bits"])


if __name__ == "__main__":
    unittest.main()
