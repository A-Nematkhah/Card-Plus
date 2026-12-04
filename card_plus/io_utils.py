"""Atomic publication of run artifacts."""

from __future__ import annotations

import math
import os
import pickle
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Union

PathLike = Union[str, Path]


@contextmanager
def atomic_output(path: PathLike):
    """Publish a binary stream to its target only after a successful write."""
    target = Path(path)
    stream = NamedTemporaryFile(
        mode="wb", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False
    )
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_bytes(path: PathLike, content: bytes) -> None:
    with atomic_output(path) as stream:
        stream.write(content)


def atomic_write_text(path: PathLike, content: str) -> None:
    atomic_write_bytes(path, content.encode("utf-8"))


def atomic_write_pickle(path: PathLike, payload: Any) -> None:
    with atomic_output(path) as stream:
        pickle.dump(payload, stream)


def json_safe(obj: Any) -> Any:
    """Replace NaN/Inf so serialized reports are valid JSON."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_safe(v) for v in obj]
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj
