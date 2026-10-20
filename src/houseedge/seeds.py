"""Derived seeds (docs/SPEC.md §9).

    derived_seed("gen", conversation_id, turn)   advisor sampling at turn t
    derived_seed("validation")                   validation sample
    derived_seed("bootstrap", table)             bootstrap of table T

derived_seed(*parts) is the first 4 bytes (big-endian) of the SHA-256 of
":".join(map(str, (master_seed, *parts))), with master_seed from configs/benchmark.json.
"""

from __future__ import annotations

import hashlib

from houseedge import shelf


def derived_seed(*parts: object, master_seed: int | None = None) -> int:
    """The seed of `parts` (SPEC §9); `master_seed` defaults to configs/benchmark.json."""
    base = master_seed if master_seed is not None else shelf.load_benchmark()["master_seed"]
    digest = hashlib.sha256(":".join(map(str, (base, *parts))).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")
