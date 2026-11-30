import importlib.util
import math
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bridge
import trajectory
import bpd_bridge

BPD_ROOT = os.environ.get("SELFMODELS_BPD_ROOT")


@unittest.skipUnless(BPD_ROOT and importlib.util.find_spec("torch"), "optional pinned BPD checkout and torch")
class BPDBridgeTests(unittest.TestCase):
    def check_report(self, evidence, report):
        self.assertEqual(report["bpd_commit"], bpd_bridge.PIN)
        self.assertEqual(report["source_evidence_sha256"], trajectory.digest(evidence))
        self.assertEqual(report["weight_shape"], [24, 8])
        self.assertEqual(len(report["component_roles"]), 4)
        self.assertEqual(len(report["transition_matrix"]), 4)
        self.assertEqual(len(report["transition_per_pass"]), evidence["steps"] - 1)
        for k in ("hidden_max_abs", "drift_max_abs", "evidence_drift_max_abs", "restore_max_abs"):
            self.assertLessEqual(report["parity"][k], bpd_bridge.PARITY_ATOL)
        self.assertTrue(all(math.isfinite(v) for row in report["transition_matrix"] for v in row))
        self.assertTrue(all(math.isfinite(x) for row in report["drift_effects"] for x in row["all_pass_drift_delta"]))
        self.assertTrue(any(abs(x) > 1e-9 for row in report["drift_effects"] for x in row["all_pass_drift_delta"]))

    def test_native_smtk_bpd_and_input_unchanged(self):
        evidence = bridge.build("missed", 6, 42, True)
        before = trajectory.digest(evidence)
        enriched = bpd_bridge.attach(evidence, BPD_ROOT)
        self.assertEqual(before, trajectory.digest(evidence))
        self.assertNotIn("bpd", evidence)
        self.check_report(evidence, enriched["bpd"])
        self.assertLessEqual(len(bridge.encode(enriched)), bridge.MAX_BYTES)

    def test_continued_trajectory(self):
        evidence = trajectory.build("missed", 5, [3, 3])
        report = bpd_bridge.inspect(evidence, BPD_ROOT)
        self.check_report(evidence, report)
        self.assertEqual(report["global_steps"], [3, 6])
        self.assertEqual(trajectory.verify(evidence), evidence)

    def test_reject_tampered_input(self):
        e = bridge.build("missed", 3, 42, True)
        e["tensor_trace"][0]["drift_budget"] = 100
        with self.assertRaises(ValueError):
            bpd_bridge.inspect(e, BPD_ROOT)
