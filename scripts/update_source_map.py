"""Refresh only explicitly named, tracked release files after a contributor edit."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def update(root, names, reason):
    target = root / "source-map.json"
    mapping = json.loads(target.read_text())
    files = mapping["files"]
    tracked = set(subprocess.check_output(["git", "ls-files", "-z"], cwd=root, text=True).split("\0"))
    if not reason.strip():
        raise ValueError("Describe the change")
    for name in names:
        if name not in tracked or name not in files or name.startswith("results/"):
            raise ValueError(f"Expected an existing, tracked release file outside results: {name}")
        item = files[name]
        if item.get("acquisition_source_sha256"):
            raise ValueError(f"Original acquisition file requires separate review: {name}")
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Expected a file within the checkout: {name}")
        data = path.read_bytes()
        item.update(snapshot_bytes=len(data), snapshot_sha256=hashlib.sha256(data).hexdigest(), change=reason.strip())
    target.write_text(json.dumps(mapping, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="File paths relative to the repository root")
    parser.add_argument("--reason", required=True)
    args = parser.parse_args()
    update(ROOT, args.paths, args.reason)
