"""Rebuild XTuner conversations from the pinned OneStreamer-1M snapshot."""
import argparse
import hashlib
import json
import lzma
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def restore(row, turns):
    """The index stores turn layout, visual windows, control tokens and loss flags."""
    assets = row.get("videos") or [row]
    answers = [node["text"] for node in row["timeline"] if "text" in node]

    def prompt(ref):
        return ref[0] + (row["prompts"][ref[1]]["text"] if len(ref) == 2 else "")

    def part(entry):
        kind, ref, params = entry
        if kind == "t":
            text = {"type": "text", "text": prompt(ref)}
            if params is not None:
                text["conversation_timestamps"] = params
            return text
        asset = assets[ref]
        key = {"v": "video_url", "i": "image_url"}[kind]
        info = dict(params, url=asset["video_path"])
        if "image_size" in asset:
            info["image_wh"] = asset["image_size"]
        return {"type": key, key: info}

    messages = []
    for kind, loss, value, *ref in turns:
        if kind == "a":
            role, content = "assistant", value + (answers[ref[0]] if ref else "")
        elif kind == "s":
            role, content = "system", row["system"][value]
        elif kind == "q":
            role, content = "user", prompt(value)
        elif kind == "u":
            role, content = "user", [part(item) for item in value]
        else:
            raise ValueError(f"Unknown turn {kind}")
        message = {"role": role, "content": content}
        if loss is not None:
            message["loss"] = loss
        messages.append(message)
    return {"id": row["id"], "messages": messages}


def convert(job):
    source, output, name, spec, media = job
    annotation = source / name
    index = ROOT / "index" / (name + ".xz")
    dest = output / name
    if sha256(annotation) != spec["sha256"] or sha256(index) != spec["index_sha256"]:
        raise ValueError(f"{name} differs from the pinned release or index")
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    count = 0
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        try:
            with annotation.open("rb") as data, lzma.open(index) as refs:
                for count, (line, ref) in enumerate(zip_longest(data, refs), 1):
                    if not line or not ref:
                        raise ValueError(f"Unpaired line {name}:{count}")
                    row = json.loads(line)
                    if media:
                        for asset in row.get("videos") or [row]:
                            path = media / asset["video_path"]
                            if asset["media_type"] == "sequence":
                                if not path.is_dir() or not any(path.iterdir()):
                                    raise FileNotFoundError(path)
                            elif not path.is_file():
                                raise FileNotFoundError(path)
                    record = restore(row, json.loads(ref))
                    tmp.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
            if count != spec["records"]:
                raise ValueError(f"Wrong line count for {name}")
            tmp.close()
            os.replace(tmp.name, dest)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="OneStreamer-1M snapshot")
    parser.add_argument("--output", type=Path, default=Path("outputs/onestreamer/annotations"))
    parser.add_argument("--check-media", type=Path, metavar="MEDIA_ROOT")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "recipe.json").read_text())
    files = manifest["files"]
    if {p.relative_to(args.source).as_posix() for p in args.source.rglob("*.jsonl")} != set(files):
        raise ValueError(f"Expected {len(files)} JSONLs from {manifest['revision']}")
    jobs = [(args.source, args.output, name, spec, args.check_media) for name, spec in files.items()]
    if any((args.output / name).exists() for name in files):
        raise FileExistsError("Use a fresh output directory to avoid overwriting existing annotations")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        total = sum(pool.map(convert, sorted(jobs, key=lambda j: -j[3]["records"])))
    print(f"Converted {len(files)} files, {total:,} records into {args.output}")


if __name__ == "__main__":
    main()
