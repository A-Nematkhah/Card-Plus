"""Atomic publication of run artifacts."""

from __future__ import annotations

import os
import pickle
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Union

PathLike = Union[str, Path]


@contextmanager
def _atomic_output(path: PathLike):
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
    with _atomic_output(path) as stream:
        stream.write(content)


def atomic_write_text(path: PathLike, content: str) -> None:
    atomic_write_bytes(path, content.encode("utf-8"))


def atomic_write_pickle(path: PathLike, payload: Any) -> None:
    with _atomic_output(path) as stream:
        pickle.dump(payload, stream)
