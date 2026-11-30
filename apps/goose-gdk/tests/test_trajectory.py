import copy
import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bridge
import trajectory


class Bounds(unittest.TestCase):
    def test_reject_invalid_inputs(self):
        for scenario, seed, lengths in [
            ("other", 42, [1]), ("missed", -1, [1]), ("missed", 42, []),
            ("missed", 42, [0]), ("missed", 42, [17]), ("missed", 42, [1]*9),
            ("missed", 42, [16]*5), ("missed", True, [1]), ("missed", 42, [True])
        ]:
            with self.subTest(lengths=lengths):
                with self.assertRaises(ValueError):
                    trajectory.validate(scenario, seed, lengths)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU torch")
class Replay(unittest.TestCase):
    def test_continuation_and_deadline(self):
        first = trajectory.build("missed", 42, [3])
        second = trajectory.advance(first, 3)
        self.assertEqual(trajectory.verify(second), second)
        chain = second["trajectory"]["segments"]
        self.assertEqual(first["trajectory"]["segments"], chain[:1])
        self.assertEqual(chain[0]["sha256"], chain[1]["previous_sha256"])
        self.assertEqual(chain[0]["state_after_sha256"], chain[1]["state_before_sha256"])
        self.assertEqual(chain[0]["identity_after_sha256"], chain[1]["identity_before_sha256"])
        self.assertEqual(first["commitment_trace"][-1]["state"], "active")
        self.assertEqual([r["state"] for r in second["commitment_trace"]],
                         ["active", "violated", "violated"])
        self.assertEqual(second["tensor_trace"][0]["ledger_records"], 4)
        self.assertEqual(second["tensor_trace"][-1]["ledger_records"], 6)
        self.assertTrue(second["tensor_trace"][0]["prior_retrieval"])

    def test_tamper_and_runtime_rejection(self):
        first = trajectory.build("satisfied", 7, [3])
        for kind in ("trace", "chain", "source", "runtime"):
            edited = copy.deepcopy(first)
            if kind == "trace":
                edited["tensor_trace"][0]["identity_delta_norm"] = 123
            elif kind == "chain":
                edited["trajectory"]["segments"][0]["sha256"] = "0"*64
            elif kind == "source":
                edited["source"]["adapter_sha256"] = "0"*64
            else:
                edited["trajectory"]["runtime"]["threads"] = 2
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError):
                    trajectory.advance(edited, 1)

    def test_partition_invariance_and_bounds(self):
        a = trajectory.build("missed", 9, [3, 3])
        b = trajectory.build("missed", 9, [6])
        self.assertEqual(a["trajectory"]["segments"][-1]["state_after_sha256"],
                         b["trajectory"]["segments"][-1]["state_after_sha256"])
        self.assertEqual(a["tensor_trace"], b["tensor_trace"][3:])
        full = trajectory.build("cancelled", 9, [16]*4)
        self.assertEqual(full["trajectory"]["total_steps"], 64)
        self.assertEqual(full["tensor_trace"][-1]["ledger_records"], 64)
        self.assertLessEqual(len(bridge.encode(full)), bridge.MAX_BYTES)
