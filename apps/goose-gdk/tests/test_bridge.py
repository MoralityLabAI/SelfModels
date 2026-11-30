import importlib.util
import json
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("bridge", Path(__file__).resolve().parents[1] / "bridge.py")
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)


class BridgeTests(unittest.TestCase):
    def test_terminal_states(self):
        for scenario, expected in [("satisfied", "satisfied"), ("cancelled", "cancelled"), ("missed", "violated")]:
            with self.subTest(scenario=scenario):
                trace = bridge.commitment_trace(scenario, 6)
                self.assertEqual(trace[-1]["state"], expected)
                self.assertEqual(trace[-1]["debt"], 1.0 if scenario == "missed" else 0.0)

    def test_deadline_boundary(self):
        trace = bridge.commitment_trace("missed", 5)
        self.assertEqual(trace[3]["state"], "active")
        self.assertEqual(trace[4]["state"], "violated")

    def test_bounds(self):
        for steps in (0, 17):
            with self.assertRaises(ValueError):
                bridge.commitment_trace("missed", steps)
        with self.assertRaises(ValueError):
            bridge.commitment_trace("other", 3)
        with self.assertRaises(ValueError):
            bridge.build("missed", 6, -1)

    def test_receipt_repeatability(self):
        a = bridge.encode(bridge.build("missed", 6, 42))
        b = bridge.encode(bridge.build("missed", 6, 42))
        self.assertEqual(a, b)
        self.assertEqual(json.loads(a)["scope"], "synthetic_research_only")
        self.assertIsNone(json.loads(a)["tensor_trace"])
        self.assertLess(len(a), bridge.MAX_BYTES)

    def test_source_receipt(self):
        source = bridge.source_receipt()
        self.assertEqual(len(source["sha256"]), 9)
        self.assertTrue(all(len(v) == 64 for v in source["sha256"].values()))


if __name__ == "__main__":
    unittest.main()
