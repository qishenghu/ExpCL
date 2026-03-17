from __future__ import annotations

import json
from typing import List, Sequence


def load_indices_file(indices_file: str) -> List[int]:
    with open(indices_file, "r") as f:
        data = json.load(f)
        indices = [int(item["item_id"].split("_")[-1]) for item in data]
    return indices


def _dedupe_preserve_order(values: Sequence[int]) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for v in values:
        v = int(v)
        if v in seen:
            continue
        seen.add(v)
        out.append(v)
    return out


def normalize_indices_to_abs(
    indices: Sequence[int],
    *,
    train_start: int,
    train_end: int,
) -> list[int]:
    """Normalize indices to absolute indices for the env server."""
    idxs = _dedupe_preserve_order([int(x) for x in indices])
    train_len = max(0, int(train_end) - int(train_start))
    if train_start > 0 and idxs and min(idxs) >= 0 and max(idxs) < train_len:
        return [x + train_start for x in idxs]
    return idxs
