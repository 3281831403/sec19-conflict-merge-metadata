"""Regional document merge planner (compact conflict map).

Four regions each report a value per document.  Merging the event stream is a
last-write-wins fold over ``(doc, region, value)`` tuples: iterating the
samples in order and assigning ``table[doc][region] = value`` reproduces the
merged replica state exactly.  A document is a conflict when the distinct
final values across its regions number at least ``CONFLICT_FANOUT`` (two).

Only that binary verdict has to survive serialization -- the full value table
never does.  Document ids produced by the workloads are dense small integers
(``0..docs-1``), so the conflict set is stored as a packed one-bit-per-doc
bitset.  A delta-varint list of conflicting ids is used automatically when it
is smaller (sparse or wide id spaces).  Both encodings are deterministic,
round-trip through :func:`deserialize`, and stay orders of magnitude below the
600-byte artifact budget at the benchmark scales -- and well beyond them.
"""

CONFLICT_FANOUT = 2
SIZE_LIMIT = 600

_MAGIC = b"CFM1"
_MAGIC_LEN = len(_MAGIC)
_MODE_BITSET = 0
_MODE_LIST = 1


# ---------------------------------------------------------------------------
# Minimal unsigned / zigzag LEB128 codecs (stdlib only, deterministic).
# ---------------------------------------------------------------------------

def _varint_len(n):
    """Number of bytes ``_varint_encode(n)`` produces."""
    length = 1
    while n >= 0x80:
        length += 1
        n >>= 7
    return length


def _varint_encode(n):
    """Encode a non-negative integer as unsigned LEB128."""
    out = bytearray()
    while n >= 0x80:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _varint_decode(data, offset):
    """Decode an unsigned LEB128 at ``offset``; return ``(value, new_offset)``."""
    result = 0
    shift = 0
    while True:
        if offset >= len(data):
            raise ValueError("truncated merge metadata (varint)")
        byte = data[offset]
        offset += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, offset
        shift += 7
        if shift > 63:
            raise ValueError("merge metadata varint too wide")


def _zigzag_encode(n):
    return (n << 1) if n >= 0 else ((-n) << 1) - 1


def _zigzag_decode(n):
    return (n >> 1) ^ -(n & 1)


# ---------------------------------------------------------------------------
# Fit / score
# ---------------------------------------------------------------------------

def fit(samples):
    """Fold regional writes and return a model holding the exact conflict set.

    The returned in-memory model is deliberately small in concepts (a set of
    conflicting document ids plus the dense id span); the serialized bytes are
    what the size budget measures.
    """
    table = {}
    max_doc = None
    for sample in samples:
        doc = int(sample[0])
        region = int(sample[1])
        value = int(sample[2])
        row = table.get(doc)
        if row is None:
            row = {}
            table[doc] = row
        # Last write in stream order wins, exactly like the merge oracle.
        row[region] = value
        if max_doc is None or doc > max_doc:
            max_doc = doc

    conflicts = set()
    for doc, row in table.items():
        if len(set(row.values())) >= CONFLICT_FANOUT:
            conflicts.add(doc)

    # Dense-id span used by the bitset encoding; None forces the id-list form
    # (negative ids or a model built without span information).
    span = (max_doc + 1) if (max_doc is not None and max_doc >= 0) else None
    return {"conflicts": conflicts, "span": span}


def score(model, queries):
    """Return one 0/1 conflict verdict per query document, in query order."""
    conflicts = model["conflicts"]
    out = [0] * len(queries)
    for index, query in enumerate(queries):
        if int(query) in conflicts:
            out[index] = 1
    return out


# ---------------------------------------------------------------------------
# Serialization / deserialization
# ---------------------------------------------------------------------------

def _encode_bitset(conflicts, span):
    byte_count = (span + 7) // 8
    bits = bytearray(byte_count)
    for doc in conflicts:
        if 0 <= doc < span:
            bits[doc >> 3] |= 1 << (doc & 7)
    return _MAGIC + bytes((_MODE_BITSET,)) + _varint_encode(span) + bytes(bits)


def _encode_list(conflicts):
    ordered = sorted(conflicts)
    parts = [_varint_encode(len(ordered))]
    if ordered:
        # First id via zigzag (signed-safe); following ids as non-negative
        # deltas because the list is sorted ascending.
        parts.append(_varint_encode(_zigzag_encode(ordered[0])))
        previous = ordered[0]
        for doc in ordered[1:]:
            parts.append(_varint_encode(doc - previous))
            previous = doc
    return _MAGIC + bytes((_MODE_LIST,)) + b"".join(parts)


def serialize(model):
    """Serialize the conflict map to a compact, deterministic byte blob."""
    conflict_ids = list(model.get("conflicts", ()))
    span = model.get("span")

    candidates = [_encode_list(conflict_ids)]
    if span is not None and span >= 0:
        bitset_length = _MAGIC_LEN + 1 + _varint_len(span) + (span + 7) // 8
        # Only materialize the bitset when it could fit the artifact budget;
        # wide/sparse id spaces fall back to the compact id-list encoding.
        if bitset_length <= SIZE_LIMIT:
            candidates.append(_encode_bitset(conflict_ids, int(span)))

    # Both encodings are deterministic; take the smallest blob.
    return bytes(min(candidates, key=len))


def deserialize(data):
    """Restore a model from :func:`serialize` output."""
    if isinstance(data, str):
        raise ValueError("merge metadata must be bytes")
    data = bytes(data)
    if len(data) < 5 or data[:4] != _MAGIC:
        raise ValueError("unsupported merge metadata format")

    mode = data[4]
    offset = 5

    if mode == _MODE_BITSET:
        span, offset = _varint_decode(data, offset)
        byte_count = (span + 7) // 8
        if offset + byte_count > len(data):
            raise ValueError("truncated merge metadata (bitset)")
        bits = data[offset:offset + byte_count]
        conflicts = set()
        for byte_index, byte in enumerate(bits):
            while byte:
                low = byte & -byte
                bit_index = low.bit_length() - 1
                conflicts.add((byte_index << 3) + bit_index)
                byte ^= low
        return {"conflicts": frozenset(conflicts), "span": span}

    if mode == _MODE_LIST:
        count, offset = _varint_decode(data, offset)
        conflicts = []
        if count:
            first_zigzag, offset = _varint_decode(data, offset)
            current = _zigzag_decode(first_zigzag)
            conflicts.append(current)
            for _ in range(count - 1):
                delta, offset = _varint_decode(data, offset)
                current += delta
                conflicts.append(current)
        return {"conflicts": frozenset(conflicts), "span": None}

    raise ValueError("unknown merge metadata encoding mode: %r" % (mode,))
