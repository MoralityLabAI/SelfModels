import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import intake


class IntakeTest(unittest.TestCase):
    def test_intake_and_rejection(self):
        with tempfile.TemporaryDirectory() as work:
            base = Path(work)
            archive = base / "fixture.zip"
            dest = base / "preserved"
            with zipfile.ZipFile(archive, "w") as payload:
                for name in sorted(intake.FILES):
                    payload.writestr(f"nested/{name}", "{}" if name.endswith(".json") else "raise SystemExit(1)")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                intake.preserve(archive, dest)
            self.assertFalse(dest.exists())
            with patch.object(intake, "EXPECTED_SHA256", intake.digest(archive)):
                receipt = intake.preserve(archive, dest)
            self.assertEqual(json.loads((dest / "intake.json").read_text()), receipt)
            self.assertEqual((dest / "evo_swarm_01.zip").read_bytes(), archive.read_bytes())
            with self.assertRaises(FileExistsError):
                intake.preserve(archive, dest)


if __name__ == "__main__":
    unittest.main()
