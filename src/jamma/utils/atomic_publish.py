"""Publish a file atomically: write a sibling temp, then rename onto the target.

Every writer that overwrites an existing artifact needs this. ``np.save`` and
``np.savetxt`` both truncate their target on open, so a write that fails partway
leaves a partial file where a valid one was. Writing to a sibling and renaming
means a reader sees either the old file or the new one, never a splice.

The guarantee is visibility, not durability: ``os.replace`` is atomic with
respect to concurrent readers, but nothing here fsyncs, so a power cut can still
land the rename without the data blocks behind it. That is a deliberate
trade — these artifacts reach 100k x 100k, and an fsync on every publish costs
more than the failure mode is worth. Callers that need power-loss durability
must fsync themselves.
"""

from __future__ import annotations

import contextlib
import os
import re
import uuid
from collections.abc import Generator, Sequence
from pathlib import Path
from types import TracebackType

from loguru import logger

_NAME_MAX = 255


class AtomicOutput:
    """Own a sibling temp until publication, discard, or explicit retention.

    This is the ordinary non-durable publish protocol: callers own opening and
    writing the temp file, while this context owns replacement and cleanup. It
    deliberately does not fsync; durable commit markers such as eigen generation
    manifests fsync the temp themselves before it is published.

    ``retain`` transfers the temp to a recovery artifact. If its rename fails,
    the original temp survives context exit at the path returned to the caller.
    After ``discard`` it keeps nothing and returns None.
    """

    def __init__(self, path: Path, *, suffix: str = "") -> None:
        self.path = path
        self.temp_path = publish_temp_path(path, suffix=suffix)
        self._finished = False

    def __enter__(self) -> Path:
        return self.temp_path

    def retain(self, recovery_path: Path) -> Path | None:
        """Keep the output, returning its actual path even when rename fails.

        Returns None when the temp was already discarded, so there is nothing
        left to keep.
        """
        if self._finished:
            return None
        self._finished = True
        try:
            return self.temp_path.replace(recovery_path)
        except OSError as error:
            logger.warning(f"Could not move partial output to {recovery_path}: {error}")
            return self.temp_path

    def discard(self) -> None:
        """Discard an unsuccessful write without permitting later publication."""
        self._finished = True
        unlink_quietly(self.temp_path)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self._finished:
            return
        try:
            if exc_type is None:
                self.temp_path.replace(self.path)
        finally:
            self.discard()


def publish_temp_path(path: Path, *, suffix: str = "") -> Path:
    """Build a unique sibling temp path for an atomic publish onto ``path``.

    A sibling is guaranteed to be on the same filesystem, which os.replace()
    needs to be atomic. The pid and uuid keep concurrent writers off each
    other's temp file. The leading dot hides it from a casual listing.

    Args:
        path: The destination the temp file will be renamed onto.
        suffix: Extension to append, for writers that add one themselves.
            ``np.save`` appends ``.npy`` when it is absent, so the .npy callers
            pass it explicitly and the stem is used in its place.

    Returns:
        A path beside ``path`` that no concurrent writer will pick. The stem
        is shortened when needed so that a temp nested inside a staged temp
        still fits the 255-byte filename limit.
    """
    stem = path.stem if suffix else path.name
    tail = f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}{suffix}"
    room = _NAME_MAX - len(os.fsencode(f".{tail}"))
    while stem and len(os.fsencode(stem)) > room:
        stem = stem[:-1]
    return path.parent / f".{stem}{tail}"


def unlink_quietly(path: str | Path) -> None:
    """Unlink a file, ignoring absence and logging any other OS error.

    The cleanup idiom every temp file needs on a failure path: a missing file is
    fine (already cleaned), any other OSError is warned but not raised, so
    cleanup never masks the real error it is unwinding from. Logger calls are
    guarded because this can run from a finalizer during interpreter shutdown
    when loguru may already be torn down.
    """
    try:
        Path(path).unlink()
    except FileNotFoundError:
        pass
    except OSError as e:
        with contextlib.suppress(Exception):
            logger.warning(f"Failed to clean up temp file {path}: {e}")


class OutputBatch:
    """Stage a file family and publish it whole or not at all.

    Each rename is atomic, but a concurrent reader can still observe different
    generations across fixed filenames until the commit finishes. After any
    exception during publication, interrupts included, each target that
    existed before is restored or kept as a hidden backup beside it. A backup
    is a hard link; where the filesystem has none, the previous file is
    renamed aside just before its replacement, so its name is briefly absent
    but nothing is copied. A failed restoration names its backup in the
    exception, and an interrupt that leaves backups behind logs each one.
    """

    def __init__(self) -> None:
        self._staged: dict[Path, Path] = {}

    def __enter__(self) -> OutputBatch:
        return self

    def stage(self, path: Path) -> Path:
        """Reserve a unique sibling while retaining the writer's suffix."""
        if path in self._staged:
            raise ValueError(f"Duplicate output path {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_dir():
            raise IsADirectoryError(path)
        temp = publish_temp_path(path, suffix=path.suffix)
        _warn_about_leftovers(path)
        self._staged[path] = temp
        return temp

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        try:
            if exc_type is None:
                self._commit()
        finally:
            for temp in self._staged.values():
                unlink_quietly(temp)

    def _commit(self) -> None:
        for target, temp in self._staged.items():
            if not temp.is_file():
                raise FileNotFoundError(temp)
            if target.is_dir():
                raise IsADirectoryError(target)
        backups: dict[Path, Path] = {}
        changed: list[Path] = []
        settled = False
        try:
            for target, temp in self._staged.items():
                existed = os.path.lexists(target)
                if existed:
                    backups[target] = publish_temp_path(target)
                changed.append(target)
                if existed:
                    _set_aside(target, backups[target])
                temp.replace(target)
            settled = True
        except BaseException as error:
            for target in reversed(changed):
                saved = backups.get(target)
                try:
                    _restore(target, saved)
                except OSError as failure:
                    error.add_note(
                        f"Rollback failed for {target}, backup {saved}: {failure}"
                    )
                    backups.pop(target, None)
            settled = True
            raise
        finally:
            try:
                while settled and backups:
                    target = next(reversed(backups))
                    unlink_quietly(backups[target])
                    del backups[target]
            finally:
                kept = [str(b) for b in backups.values() if os.path.lexists(b)]
                if kept:
                    logger.warning(
                        "Publication interrupted; previous outputs kept at: "
                        + ", ".join(kept)
                    )


def _warn_about_leftovers(path: Path) -> None:
    """Name the hidden files an interrupted or concurrent run left beside ``path``.

    They are never deleted: a killed run leaves staged output, but an
    interrupted rollback can leave the only copy of a previous output. A
    concurrent run can remove them during the scan, so a failed scan is
    skipped rather than allowed to abort this run.
    """
    try:
        leftovers = sorted(
            p for p in path.parent.iterdir() if _left_beside(path, p.name)
        )
        size_gb = sum(p.lstat().st_size for p in leftovers) / 1e9
    except OSError:
        return
    if not leftovers:
        return
    logger.warning(
        f"{len(leftovers)} hidden file(s) beside {path.name} "
        f"({size_gb:.1f} GB) are left from an interrupted or concurrent run: "
        + ", ".join(p.name for p in leftovers)
        + f". JAMMA never reads them. One may hold an earlier {path.name}; "
        "delete them once they are not needed."
    )


def _left_beside(path: Path, name: str) -> bool:
    """Whether ``name`` is a staged temp, writer temp or backup of ``path``."""
    bare = name.lstrip(".")
    if bare == name:
        return False
    temp = r"\.tmp\.\d+\.[0-9a-f]{8}"
    staged = rf"{re.escape(path.stem)}{temp}(?:{temp})?{re.escape(path.suffix)}"
    return re.match(staged, bare) is not None or bare.startswith(f"{path.name}.tmp.")


def _set_aside(target: Path, backup: Path) -> None:
    """Keep ``target`` reachable at ``backup`` without copying its bytes."""
    try:
        os.link(target, backup, follow_symlinks=False)
    except (OSError, NotImplementedError):
        target.replace(backup)


def _restore(target: Path, backup: Path | None) -> None:
    """Undo one target's publication; a backup that was never made is a no-op.

    Renaming a hard link onto the same file succeeds without removing the
    source name, so the backup name is unlinked afterwards.
    """
    if backup is None:
        target.unlink(missing_ok=True)
    elif os.path.lexists(backup):
        backup.replace(target)
        unlink_quietly(backup)


@contextlib.contextmanager
def staged_outputs(paths: Sequence[Path]) -> Generator[dict[Path, Path]]:
    """Stage a family before opening writers. Single files publish directly."""
    if len(paths) <= 1:
        yield {path: path for path in paths}
        return
    with OutputBatch() as batch:
        yield {path: batch.stage(path) for path in paths}
