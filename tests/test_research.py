import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pinn_stability.analysis import headline, holm, penalized_error
from pinn_stability.archive import ROOT, core, rows, verify


class ResearchChecks(unittest.TestCase):
    def test_archive_integrity(self):
        self.assertEqual(verify()["non_smoke_runs"], 6451)

    def test_followup_records(self):
        for stage, count in [(49, 26), ("50a", 150), ("50b", 200), (51, 48)]:
            data = rows(stage)
            self.assertEqual(len(data), count)
            self.assertEqual(len({r["key"] for r in data}), count)
            if stage != 49:
                self.assertTrue(all(r["status"] == "OK" and r["steps"] == 5000 for r in data))

    def test_failure_penalty_and_holm(self):
        self.assertEqual(penalized_error({"status": "NON_FINITE", "rel_l2": float("nan")}), 10.0)
        self.assertEqual(penalized_error({"status": "EXCEPTION", "rel_l2": None}), 10.0)
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_raw_confirmatory_failures(self):
        p1 = [r for r in rows(40) if r["phase"] == "V_confirm" and
              r["pde"] == "burgers" and r["arm"] == "P1_paper_velocity_only"]
        self.assertEqual(len(p1), 10)
        self.assertEqual(sum(not math.isfinite(r["rel_l2"]) for r in p1), 6)

    def test_recomputed_headlines(self):
        with tempfile.TemporaryDirectory() as out:
            result = headline(out)
        self.assertEqual(sum(r["wins_first"] for r in result["comparisons"][:5]), 50)
        self.assertEqual(sum(r["wins_first"] for r in result["comparisons"][5:]), 0)
        self.assertTrue(all(r["p_holm"] < 0.05 for r in result["comparisons"]))
        self.assertEqual(result["law"]["n"], 105)
        self.assertAlmostEqual(result["law"]["slope"], 1.0138151821618382, places=10)

    def test_inverse_root_equation_parity(self):
        import torch
        torch.set_num_threads(1)
        self.assertLess(core().selftest_paper_soap(), 1e-10)

    def test_gating_and_adam_identity(self):
        core().selftest_gates()
        core().selftest_adam_moq()

    def test_positive_mode_stability_boundary(self):
        # Independently inspect the characteristic roots immediately below and
        # above the claimed boundary, including nonzero extrapolation.
        for beta in (0.9, 0.95):
            for mu in (0, 0.25, 0.85):
                threshold = 2 * (1 + beta) / ((1 - beta) * (1 + 2 * mu))
                def radius(c):
                    coefficient = 1 + beta - (1 - beta) * c * (1 + mu)
                    constant = beta - (1 - beta) * c * mu
                    return max(abs(np.roots([1, -coefficient, constant])))
                self.assertLess(radius(threshold * .999), 1)
                self.assertGreater(radius(threshold * 1.001), 1)


if __name__ == "__main__":
    unittest.main()
