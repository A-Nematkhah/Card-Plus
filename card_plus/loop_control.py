"""Loop-boundary helpers: last train step is the real number of train rounds."""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Optional, Union

from card_plus.io_utils import atomic_write_pickle


def load_llm_response(args, llm_response_file_name):
    """Try to load a legacy benchmark Coder response."""
    path = os.path.join(args.log_path, llm_response_file_name)
    try:
        with open(path, "rb") as stream:
            return True, pickle.load(stream)
    except Exception as exc:
        print(f"{exc}")
        return False, {}


def write_run_pickle(path: Union[str, Path], payload: dict) -> None:
    """Publish a complete run artifact using an atomic same-directory rename."""
    atomic_write_pickle(path, payload)


def is_final_train_step(step: int, max_step: Optional[int]) -> bool:
    """True iff this train step is the last one and no Coder query follows."""
    if max_step is None:
        return False
    return int(step) >= int(max_step)
