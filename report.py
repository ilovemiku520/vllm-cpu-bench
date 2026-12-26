"""Recompute the Markdown latency table from the recorded nanoseconds."""

import json
from pathlib import Path
from statistics import median


def reduction(before, after):
    return 100 * (median(before) - median(after)) / median(before)


def rows(path):
    data = json.loads(path.read_text(encoding="utf-8"))["measurements"]
    assert [d["leg"] for d in data] == ["A1", "B1", "B2", "A2"]
    assert all(d["outputs"] == data[0]["outputs"] for d in data)
    for case in ("suffix", "dense", "generate", "mixed", "boundary"):
        a1, b1, b2, a2 = [d["ns"][case] for d in data]
        for samples in (a1, b1, b2, a2):
            assert len(samples) == 7 and all(t > 0 for t in samples)
        before, after = a1 + a2, b1 + b2
        yield (
            f"| {path.stem} | {case} | {median(before) / 1e6:.1f} "
            f"| {median(after) / 1e6:.1f} | {reduction(before, after):.1f}% "
            f"| {reduction(a1, b1):.1f}% | {reduction(a2, b2):.1f}% |"
        )


if __name__ == "__main__":
    print("| Run | Case | Base ms | Patch ms | Reduction | A1 vs B1 | A2 vs B2 |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for path in sorted(Path(__file__).parent.glob("results/prompt-*.json")):
        for row in rows(path):
            print(row)
