"""Reserve headroom for Jev-Hybrid publication without deleting research evidence."""

from os import scandir
from pathlib import Path
from shutil import disk_usage


MiB = 1024**2


class StorageUnavailable(RuntimeError):
    """Insufficient estimated headroom for the next publication."""


def directory_bytes(path):
    total = 0
    with scandir(path) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                total += directory_bytes(entry.path)
            elif entry.is_file():
                total += entry.stat().st_size
    return total


def file_bytes(path):
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


class StorageGuard:
    def __init__(self, root, limit, *, free_margin=256*MiB):
        self.root = Path(root).resolve()
        self.limit = limit
        self.free_margin = free_margin
        self._checkpoint_reserve = 0
        self._checkpoint_prepared = False
        self._checkpoint_link = None
        self._used = None
        self._pending = None
        self._outputs = {}

    def _scan(self):
        self._used = directory_bytes(self.root)
        self._outputs = {path: file_bytes(path) for path in self._outputs}

    @property
    def checkpoint_reserve(self):
        return self._checkpoint_reserve

    @checkpoint_reserve.setter
    def checkpoint_reserve(self, value):
        self._checkpoint_reserve = value
        if value:
            self._checkpoint_prepared = False

    def _settle(self):
        if self._pending is not None:
            target, previous = self._pending
            self._used += file_bytes(target) - previous
            self._pending = None
        for target, previous in self._outputs.items():
            current = file_bytes(target)
            self._used += current - previous
            self._outputs[target] = current

    def _checkpoint_check(self, path):
        # Recorded workers check the checkpoints directory at segment start and
        # again immediately before publication. Only the latter reconciles.
        if path.name == "checkpoints" and self.checkpoint_reserve:
            if self._checkpoint_prepared:
                self._scan()
                link = path.parent / "checkpoint_link.json"
                self._checkpoint_link = (link, file_bytes(link))
            else:
                for csv in (path.parent / "optimization").glob("*/progress.csv"):
                    self._outputs.setdefault(csv, 0)
            self._checkpoint_prepared = True
        elif self._checkpoint_link is not None and path.parent.name == "checkpoints":
            link, previous = self._checkpoint_link
            self._used += directory_bytes(path) + file_bytes(link) - previous
            self._checkpoint_link = None
        else:
            self._scan()

    def check(self, path=None, bytes_to_stage=0, *, hold_checkpoint=True, refresh=False):
        path = Path(path).resolve() if path is not None else self.root
        if not path.is_relative_to(self.root):
            raise ValueError("Publication lies outside the hybrid run directory")
        requested = bytes_to_stage + (self.checkpoint_reserve if hold_checkpoint else 0)
        self._settle()
        if self._used is None:
            if path.name.startswith("seed_"):
                outputs = [path / "report.json", path.parent / f"{path.name}_training.log",
                           *(path / "optimization").glob("*/progress.csv")]
                self._outputs = dict.fromkeys(outputs, 0)
            self._scan()
        elif refresh:
            self._checkpoint_check(path)
        used = self._used
        free = disk_usage(self.root).free
        if used + requested > self.limit or free < requested + self.free_margin:
            raise StorageUnavailable(f"Hybrid disk guard stopped before publishing {path.name}: "
                                     f"{used} used, {requested} staging allowance, {free} free, "
                                     f"{self.limit} run limit, {self.free_margin} free margin (bytes)")
        if bytes_to_stage:
            # Publishing is synchronous. Count the committed file at the next
            # check, keeping the staging bound only for the admission decision.
            self._pending = (path, file_bytes(path))
        return self.limit - used


def checkpoint_bytes(model):
    """Conservatively allow full allocated replay arrays, metadata and model staging."""
    replay = model.replay_buffer
    buffers = ("observations", "next_observations", "actions", "rewards", "dones", "timeouts")
    raw = sum(getattr(getattr(replay, key, None), "nbytes", 0) for key in buffers)
    # Gzip can expand. The fixed allowance includes policy, optimizer, simulator
    # state, RNG sidecar and atomic link staging for the supported H10 defaults.
    return raw + raw//100 + 64*MiB
