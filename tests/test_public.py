"""Public acceptance tests for sec19-conflict-merge-metadata.

Every test builds its own deterministic workload, fits the planner, serializes
it, restores it and scores through the restored copy. Functional checks run
first; the two objectives are then asserted together: the conflict quality and
the serialized metadata size.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sec19_conflict_merge_metadata as mod

QUALITY_MIN = 0.88
SIZE_MAX = 600
CONFLICT_FANOUT = 2


def make_workload(seed, docs=220, regions=4, values=7, copy_prob=0.85, repeat=1, queries=70,
                  late_writes=0):
    rnd = random.Random(seed)
    samples = []
    for doc in range(docs):
        base = rnd.randrange(values)
        for region in range(regions):
            value = base if rnd.random() < copy_prob else rnd.randrange(values)
            samples.append((doc, region, value))
    for _ in range(late_writes):
        samples.append((rnd.randrange(docs), rnd.randrange(regions), rnd.randrange(values)))
    rnd.shuffle(samples)
    table = {}
    for doc, region, value in samples:
        table.setdefault(doc, {})[region] = value
    qs = [rnd.randrange(docs) for _ in range(queries)]
    if repeat > 1:
        qs = qs + qs[:15]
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


def check_functional():
    probe = {
        "samples": [(0, 0, 1), (0, 1, 1), (1, 0, 2), (1, 1, 5), (2, 0, 3), (2, 1, 3), (3, 0, 4)],
        "queries": [0, 1, 2, 3, 9],
        "truth": [0, 1, 0, 0, 0],
    }
    model = mod.fit(probe["samples"])
    preds = mod.score(mod.deserialize(mod.serialize(model)), probe["queries"])
    check_preds(preds, probe)
    assert preds == probe["truth"], f"canonical conflict verdicts wrong: {preds}"


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_conflict_verdicts_baseline():
    check_functional()
    assert_balanced(2901)


def test_three_regions_wide_value_space():
    check_functional()
    assert_balanced(2902, docs=200, regions=3, values=7, copy_prob=0.8)


def test_six_regions_disagree_often():
    check_functional()
    assert_balanced(2903, docs=220, regions=6, values=6, copy_prob=0.7)


def test_roundtrip_is_stable_and_deterministic():
    check_functional()
    workload = make_workload(2904, docs=200, regions=5, copy_prob=0.75)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored planner must score identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_late_writes_and_repeats():
    check_functional()
    assert_balanced(2905, docs=190, regions=4, values=6, copy_prob=0.65, repeat=2, late_writes=90)