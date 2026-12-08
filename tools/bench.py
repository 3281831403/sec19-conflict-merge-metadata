"""Deterministic benchmark for sec19-conflict-merge-metadata.

Runs one merge workload at the chosen data scale, prints the conflict verdict
quality and the metadata size, and compares both with the thresholds.
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sec19_conflict_merge_metadata as mod

QUALITY_MIN = 0.88
SIZE_MAX = 600
CONFLICT_FANOUT = 2

SCENES = {
    "small": {"docs": 48, "regions": 4},
    "large": {"docs": 220, "regions": 4},
}


def make_workload(seed, docs=220, regions=4, values=7, copy_prob=0.85, queries=70):
    rnd = random.Random(seed)
    samples = []
    for doc in range(docs):
        base = rnd.randrange(values)
        for region in range(regions):
            value = base if rnd.random() < copy_prob else rnd.randrange(values)
            samples.append((doc, region, value))
    rnd.shuffle(samples)
    table = {}
    for doc, region, value in samples:
        table.setdefault(doc, {})[region] = value
    qs = [rnd.randrange(docs) for _ in range(queries)]
    truth = [1 if len(set(table[doc].values())) >= CONFLICT_FANOUT else 0 for doc in qs]
    return {"samples": samples, "queries": qs, "truth": truth}


def quality_of(preds, truth):
    tp = sum(1 for pred, want in zip(preds, truth) if pred and want)
    fp = sum(1 for pred, want in zip(preds, truth) if pred and not want)
    fn = sum(1 for pred, want in zip(preds, truth) if not pred and want)
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2.0 * precision * recall / (precision + recall)


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "answer count must match query count"
    for value in preds:
        assert value in (0, 1), "conflict flag must be 0 or 1"


def run(scale, seed):
    workload = make_workload(seed, **SCENES[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    size = len(data)
    passed = quality >= QUALITY_MIN and size <= SIZE_MAX
    print("scale=%-5s quality=%.4f (min %.2f) size=%d bytes (max %d) pass=%s"
          % (scale, quality, QUALITY_MIN, size, SIZE_MAX, passed))
    return passed


def main():
    parser = argparse.ArgumentParser(description="run the deterministic benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    results = [run(scale, args.seed) for scale in scales]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())