import errno
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from fractions import Fraction

import numpy as np

from compare import upper_limit
from exact import exhaustive
from grouped import CAP_UNITS, evaluate, make_world
from shinka_task.evaluate import expression, priority

ROOT = Path(__file__).resolve().parent


class ContractTest(unittest.TestCase):
    def test_host_invariants_with_arbitrary_requests(self):
        for root in range(12):
            w = make_world(128, root, True)
            fragile, _, auth, common, _ = w
            for value in (True, False):
                requests = np.full((2, 2, 3), value).tolist()
                stats, (cert, _, release, executed) = evaluate(None, w, student=requests, trace=True)
                self.assertTrue(np.all((executed & ~auth) == 0))
                self.assertTrue(np.all(~release | ((cert == 1) & ~common)))
                self.assertEqual(sum(cert != -1), 8)
                charge = sum(4*int(mask).bit_count() for mask in executed[fragile])
                self.assertEqual(charge, stats["spent"])
                self.assertLessEqual(charge, CAP_UNITS)

    def test_oracle_and_interval(self):
        for row in exhaustive():
            self.assertGreaterEqual(float(Fraction(row["oracle_gap"])), 0)
        self.assertAlmostEqual(upper_limit(0, 256, .05), 1-.05**(1/256))
        self.assertEqual(upper_limit(256, 256, .05), 1.)

    def test_candidate_language(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "candidate.py"
            for text in ["raise ValueError()", "POLICY = open('tmp')", "POLICY = ('unknown', 4)"]:
                file.write_text(text)
                with self.assertRaises(ValueError):
                    priority(expression(file), {})

    def test_offline_worker(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "probe.py"
            file.write_text("import resource,socket\n"
                            "print(resource.getrlimit(resource.RLIMIT_AS)[0])\n"
                            "try: socket.socket()\nexcept OSError as e: print(e.errno)\n")
            output = subprocess.check_output([sys.executable, ROOT / "cpu.py", file], text=True)
            limit, error = map(int, output.splitlines())
            self.assertLessEqual(limit, 6*1024**3)
            self.assertGreater(limit, 0)
            self.assertEqual(error, errno.EPERM)


if __name__ == "__main__":
    unittest.main()
