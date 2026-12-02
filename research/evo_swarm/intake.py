"""Verify and preserve the supplied EVO-SWARM-01 archive without running its code."""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

EXPECTED_SHA256 = "81834048f0fe0698410ef8c3c385f845418057e9fb6b7f951afbc15afae77284"
FILES = {
    "evo_swarm_pilot.py",
    "evo_swarm_pilot_results.json",
    "evo_swarm_risk.py",
    "evo_swarm_risk_results.json",
}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def preserve(archive, destination):
    if not archive.is_file():
        raise FileNotFoundError(f"Supply the original ZIP file: {archive}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Use a fresh destination: {destination}")
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        staged = Path(work) / "original"
        staged.mkdir()
        saved = staged / "evo_swarm_01.zip"
        shutil.copyfile(archive, saved)
        checksum = digest(saved)
        if checksum != EXPECTED_SHA256:
            raise ValueError(f"Archive SHA-256 mismatch: {checksum}")
        members = {}
        with zipfile.ZipFile(saved) as source:
            for entry in source.infolist():
                name = PurePosixPath(entry.filename).name
                if entry.is_dir() or name not in FILES:
                    continue
                if name in members:
                    raise ValueError(f"Duplicate expected member: {name}")
                target = staged / name
                with source.open(entry) as reader, target.open("xb") as writer:
                    shutil.copyfileobj(reader, writer)
                if name.endswith(".json"):
                    json.loads(target.read_bytes())
                members[name] = {"member": entry.filename, "sha256": digest(target)}
        if FILES != members.keys():
            raise ValueError(f"Missing members: {sorted(FILES - members.keys())}")
        receipt = {"archive_sha256": checksum, "members": members, "stage": "archive_verified"}
        (staged / "intake.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        staged.rename(destination)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(preserve(args.archive, args.destination), indent=2, sort_keys=True))
