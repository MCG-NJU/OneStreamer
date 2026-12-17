"""Check file fingerprints and replay XTuner's per-file sample-count arithmetic."""
import argparse
import json
from pathlib import Path

from prepare import ROOT, sha256


def check(items, target):
    total = 0
    for name, spec in items:
        actual = int(spec["valid"] * spec["sample_ratio"])
        if actual != spec["samples"] or not 0 < actual <= spec["valid"] <= spec["records"]:
            raise ValueError(f"Invalid count for {name}: {actual}")
        total += actual
    if total != target:
        raise ValueError(f"Expected {target} samples, got {total}")
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Also verify the original public JSONL files")
    args = parser.parse_args()
    recipe = json.loads((ROOT / "recipe.json").read_text(encoding="utf-8"))
    files, offline = recipe["files"], recipe["offline"]
    if len(files) != 133 or len(offline) != 40:
        raise ValueError("Unexpected number of files")
    for name, spec in files.items():
        if sha256(ROOT / "index" / (name + ".xz")) != spec["index_sha256"]:
            raise ValueError(f"Invalid index for {name}")
        if args.source and sha256(args.source / name) != spec["sha256"]:
            raise ValueError(f"Unexpected annotation file {name}")
    online = check(files.items(), 841259)
    extra = check(offline.items(), 150514)
    for group in sorted({name.split("/")[0] for name in files}):
        count = sum(spec["samples"] for name, spec in files.items() if name.startswith(group + "/"))
        print(f"{group}: {count:,}")
    print(f"Expected counts: OneStreamer-1M {online:,}, LLaVA-Video {extra:,}, mixed {online + extra:,}")


if __name__ == "__main__":
    main()
