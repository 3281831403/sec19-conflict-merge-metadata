"""Regional merge planner (initial implementation).

The planner keeps a bounded window of documents, storing the values reported by
up to four regions per document in a packed slot. Small document sets fit inside
the window and are merged exactly; larger sets leave most documents outside it.
"""

import struct

CONFLICT_FANOUT = 2
_CAPACITY = 64
_SLOTS = 4
_MAGIC = b"CF1"


def fit(samples):
    slots = {}
    order = []
    for doc, region, value in samples:
        doc = int(doc)
        region = int(region)
        value = (int(value) + 1) & 0x07
        if doc not in slots:
            if len(order) >= _CAPACITY:
                continue
            slots[doc] = [0] * _SLOTS
            order.append(doc)
        if region < _SLOTS:
            slots[doc][region] = value
    packed = []
    for doc in order:
        word = 0
        for slot, value in enumerate(slots[doc]):
            word |= value << (3 * slot)
        packed.append(word)
    return {"docs": order, "packed": packed}


def score(model, queries):
    table = dict(zip(model["docs"], model["packed"]))
    out = []
    for query in queries:
        word = table.get(int(query))
        if word is None:
            out.append(0)
            continue
        values = set()
        for slot in range(_SLOTS):
            value = (word >> (3 * slot)) & 0x07
            if value:
                values.add(value)
        out.append(1 if len(values) >= CONFLICT_FANOUT else 0)
    return out


def serialize(model):
    parts = [_MAGIC, struct.pack(">HB", CONFLICT_FANOUT, len(model["docs"]))]
    for doc, word in zip(model["docs"], model["packed"]):
        parts.append(struct.pack(">HH", doc, word))
    return b"".join(parts)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported merge metadata format")
    fanout, count = struct.unpack(">HB", data[3:6])
    docs = []
    packed = []
    offset = 6
    for _ in range(count):
        doc, word = struct.unpack(">HH", data[offset:offset + 4])
        docs.append(doc)
        packed.append(word)
        offset += 4
    return {"fanout": fanout, "docs": docs, "packed": packed}