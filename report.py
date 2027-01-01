"""Check the published CPU timings or summarize a fresh benchmark log."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
CASES = ("suffix", "dense", "generate", "mixed", "boundary")
LEGS = ("A1", "B1", "B2", "A2")
HEADER = (
    "| Run | Case | Base ms | Patch ms | Reduction | A1 vs B1 | A2 vs B2 |",
    "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
)
# Published records at 2aa9899. Pin all samples, even those outside the median.
ARCHIVE = {
    "prompt-1024.json": "6d9411cbb9e350a4ad5f116b047491c1ef227dd9c260cb04c463ada9aca15c46",
    "prompt-1536.json": "b7ce0798edca73b9b1aaef1abc38fa04461d50ed10466b4ba1ecdadcbcc5b618",
}


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def validate(data):
    if not isinstance(data, list) or len(data) != len(LEGS):
        raise ValueError("expected exactly four measurements (A1, B1, B2, A2)")
    for leg, record in zip(LEGS, data):
        if not isinstance(record, dict) or record.get("leg") != leg:
            raise ValueError(f"expected leg {leg} in A1, B1, B2, A2 order")
        for key in ("ns", "outputs"):
            values = record.get(key)
            if not isinstance(values, dict) or set(values) != set(CASES):
                raise ValueError(f"{leg} {key} must cover exactly {', '.join(CASES)}")
        for case in CASES:
            times = record["ns"][case]
            if (
                not isinstance(times, list)
                or len(times) != 7
                or any(type(t) is not int or t <= 0 for t in times)
            ):
                raise ValueError(f"{leg} {case} needs seven positive integer timings")
            digest = record["outputs"][case]
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError(f"{leg} {case} has an invalid output digest")
            if digest != data[0]["outputs"][case]:
                raise ValueError(f"{leg} {case} output differs from A1")


def reduction(before, after):
    return 100 * (median(before) - median(after)) / median(before)


def rows(label, data):
    validate(data)
    for case in CASES:
        a1, b1, b2, a2 = [d["ns"][case] for d in data]
        before, after = a1 + a2, b1 + b2
        yield (
            f"| {label} | {case} | {median(before) / 1e6:.1f} "
            f"| {median(after) / 1e6:.1f} | {reduction(before, after):.1f}% "
            f"| {reduction(a1, b1):.1f}% | {reduction(a2, b2):.1f}% |"
        )


def archived_table(root, *, check=False):
    results = root / "results"
    if {p.name for p in results.glob("prompt-*.json")} != set(ARCHIVE):
        raise ValueError("expected exactly prompt-1024.json and prompt-1536.json")
    table = list(HEADER)
    if check:
        patch = (root / "candidate.patch").read_bytes().replace(b"\r\n", b"\n")
        patch_digest = hashlib.sha256(patch).hexdigest()
    for name, checksum in ARCHIVE.items():
        path = results / name
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        record = json.loads(raw, object_pairs_hook=unique_keys)
        if not isinstance(record, dict):
            raise ValueError(f"{name} must be a JSON object")
        table.extend(rows(path.stem, record.get("measurements")))
        if check:
            if hashlib.sha256(raw).hexdigest() != checksum:
                raise ValueError(f"{name} differs from the published archive")
            if patch_digest != record.get("patch_sha256"):
                raise ValueError(f"candidate.patch does not match {name}")
    rendered = "\n".join(table)
    if check:
        blocks = (root / "README.md").read_text(encoding="utf-8").split("\n\n")
        if [b for b in blocks if b.startswith(HEADER[0])] != [rendered]:
            raise ValueError("README.md results differ from the computed table")
    return rendered


def log_table(path):
    # Accept raw bench.py output and timestamped GitHub Actions step logs.
    marker = re.compile(r"^(?:\d{4}-\d\d-\d\dT\S+ )?MEASURED ")
    data = []
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if match := marker.match(line):
                if len(data) == len(LEGS):
                    raise ValueError("more than one set of measurements in log")
                payload = line[match.end() :]
                data.append(json.loads(payload, object_pairs_hook=unique_keys))
    return "\n".join((*HEADER, *rows("rerun", data)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="verify archive, patch and README"
    )
    mode.add_argument("--log", type=Path, help="summarize one run from a local log")
    args = parser.parse_args()
    try:
        if args.log:
            table = log_table(args.log)
        else:
            table = archived_table(ROOT, check=args.check)
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        parser.error(str(exc))
    print("PASS: archived runs, patch and README table agree." if args.check else table)


if __name__ == "__main__":
    main()
