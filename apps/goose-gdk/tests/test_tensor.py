import importlib.util
import math
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("bridge", Path(__file__).resolve().parents[1] / "bridge.py")
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)

@unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU torch")
class TensorTests(unittest.TestCase):
    def test_shared_automaton_and_budget(self):
        for scenario in ("missed", "satisfied", "cancelled"):
            with self.subTest(scenario=scenario):
                r = bridge.build(scenario, 6, 42, True)
                for c, t in zip(r["commitment_trace"], r["tensor_trace"]):
                    self.assertEqual(t["commitment_state"], c["state"])
                    self.assertEqual(t["meta"]["debt"], c["debt"])
                    self.assertEqual(t["meta"]["violations"], int(c["state"] == "violated"))
                    self.assertAlmostEqual(t["effective_drift_budget"],
                                           t["drift_budget"] * (0.6 if c["debt"] else 1))
                    self.assertLessEqual(t["identity_delta_norm"], t["effective_drift_budget"] + 1e-6)
                    self.assertTrue(math.isfinite(t["residual_norm"]))
                    self.assertEqual(t["ledger_records"], t["t"] + 1)
                    self.assertLessEqual(t["context_tokens"], 256)
                    self.assertEqual(t["mv_post_dim"] - t["mv_pre_dim"], 128)
                    self.assertTrue(all(h["idx"] < t["t"] and math.isfinite(h["score"])
                                        for h in t["prior_retrieval"]))

    def test_deterministic_seed_and_max_size(self):
        a = bridge.build("missed", 16, 5, True)
        b = bridge.build("missed", 16, 5, True)
        self.assertEqual(a, b)
        self.assertLessEqual(len(bridge.encode(a)), bridge.MAX_BYTES)
        self.assertEqual(a["tensor_trace"][0]["prior_retrieval"], [])
        self.assertTrue(a["tensor_trace"][-1]["prior_retrieval"])

if __name__ == "__main__":
    unittest.main()
