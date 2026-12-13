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
import errno
import hashlib
import os
import re
import uuid
from collections.abc import Generator, Sequence
from pathlib import Path
from types import TracebackType

from loguru import logger

_NAME_MAX = 255
_TEMP_OVERHEAD = len("..tmp.4294967295.01234567")
_TEMP_ID = r"\.tmp\.[0-9]+\.[0-9a-f]{8}"
_LINK_UNAVAILABLE = {
    errno.EPERM,
    errno.EACCES,
    errno.EMLINK,
    errno.ENOSYS,
    errno.ENOTSUP,
    errno.EOPNOTSUPP,
    errno.EXDEV,
    errno.EINVAL,
}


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


def _family_base(path: Path) -> Path:
    """Reserve room for both the stage and its writer before adding either ID.

    Truncating a nested name can cut off the first ID and the suffix. A
    stable digest keeps even two long names with identical prefixes distinct
    and lets the next run identify all three kinds of recovery file.
    """
    name = os.fsencode(path.name)
    limit = _NAME_MAX - 2 * _TEMP_OVERHEAD
    if len(name) <= limit:
        return path
    short = "jamma-" + hashlib.blake2s(name, digest_size=12).hexdigest()
    if len(os.fsencode(short + path.suffix)) <= limit:
        short += path.suffix
    return path.with_name(short)


def _entry_exists(path: Path) -> bool:
    """Include dangling symlinks and propagate errors other than absence."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    return True


class OutputBatch:
    """Stage a file family and roll back handled publication failures.

    Each rename is atomic, but a concurrent reader can still observe different
    generations across fixed filenames until the commit finishes. A handled
    exception during replacement triggers rollback. A backup is a hard link
    where supported. Otherwise moving the original aside briefly removes its
    name. Failed restorations identify the affected paths. Once replacement
    finishes, an interrupt during cleanup leaves the new family published.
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
        base = _family_base(path)
        temp = publish_temp_path(base, suffix=base.suffix)
        _warn_about_leftovers(path, base)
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
        """Register each original before either rename can be interrupted.

        Only a completed commit discards backups wholesale. Rollback consumes
        each backup as it restores it. Interrupts in either path leave the
        outstanding entries available for recovery diagnostics.
        """
        for target, temp in self._staged.items():
            if not temp.is_file():
                raise FileNotFoundError(temp)
            if target.is_dir():
                raise IsADirectoryError(target)
        undo: dict[Path, Path | None] = {}
        try:
            for target, temp in self._staged.items():
                _save_original(target, undo)
                temp.replace(target)
        except BaseException as error:
            for target in reversed(undo):
                saved = undo[target]
                try:
                    _restore(target, saved, self._staged[target])
                except OSError as failure:
                    action = f"restore from {saved}" if saved else "remove new file"
                    note = f"Rollback failed for {target} ({action}): {failure}"
                    error.add_note(note)
                    logger.warning(note)
            undo.clear()
            raise
        else:
            for backup in reversed(undo.values()):
                if backup is not None:
                    unlink_quietly(backup)
            undo.clear()
        finally:
            _warn_kept_backups(undo)


def _warn_kept_backups(undo: dict[Path, Path | None]) -> None:
    """Name survivors even when an interrupt prevents attaching error notes."""
    for target, backup in undo.items():
        if backup is None:
            continue
        try:
            if _entry_exists(backup):
                logger.warning(f"Previous output for {target} kept at {backup}")
        except OSError as failure:
            logger.warning(f"Check backup {backup} for {target}: {failure}")


def _recovery_pattern(base: Path) -> str:
    """Match complete names of stages, backups and nested text or NumPy temps."""
    stem, suffix = re.escape(base.stem), re.escape(base.suffix)
    stage = f"{stem}{_TEMP_ID}{suffix}"
    backup = f"{re.escape(base.name)}{_TEMP_ID}"
    binary = f"{stem}{_TEMP_ID}{_TEMP_ID}{suffix}"
    return rf"\.(?:{stage}|{backup}|\.{stage}{_TEMP_ID}|\.{binary})"


def _warn_about_leftovers(path: Path, base: Path) -> None:
    """Name the hidden files an interrupted or concurrent run left beside ``path``.

    They are never deleted: a killed run leaves staged output, but an
    interrupted rollback can leave the only copy of a previous output. A
    concurrent run can remove a file during the scan. Skip only that file.
    Older writers used the full name whenever one identifier still fit.
    """
    pattern = _recovery_pattern(base)
    if base != path:
        pattern += "|" + _recovery_pattern(path)
    matches = re.compile(pattern).fullmatch
    leftovers = []
    size = 0
    try:
        for candidate in path.parent.iterdir():
            if matches(candidate.name):
                try:
                    size += candidate.lstat().st_size
                except OSError:
                    continue
                leftovers.append(candidate.name)
    except OSError:
        return
    if not leftovers:
        return
    logger.warning(
        f"{len(leftovers)} hidden file(s) beside {path.name} "
        f"({size / 1e9:.1f} GB) are left from an interrupted or concurrent run: "
        + ", ".join(sorted(leftovers))
        + f". One may hold an earlier {path.name}. Check before removing any files."
    )


def _save_original(target: Path, undo: dict[Path, Path | None]) -> None:
    """Preserve an existing entry without copying or claiming a foreign file."""
    if not _entry_exists(target):
        undo[target] = None
        return
    backup = publish_temp_path(_family_base(target))
    undo[target] = backup
    try:
        os.link(target, backup, follow_symlinks=False)
        return
    except FileExistsError:
        del undo[target]
        raise
    except NotImplementedError:
        pass
    except OSError as failure:
        if failure.errno not in _LINK_UNAVAILABLE:
            raise
    if _entry_exists(backup):
        del undo[target]
        raise FileExistsError(backup)
    target.replace(backup)


def _restore(target: Path, backup: Path | None, stage: Path) -> None:
    """Undo one publication, including an interruption during backup creation.

    For a new output, a remaining stage means this writer never published
    the target. If both original and stage are still in place, a backup may never
    have been made. Once either moved, a missing backup is a recovery error.
    Renaming a hard link onto the same file succeeds without removing the
    source name, so the backup name is unlinked afterwards.
    """
    if backup is None:
        if not _entry_exists(stage):
            target.unlink(missing_ok=True)
        return
    try:
        backup.replace(target)
    except FileNotFoundError:
        if _entry_exists(stage) and _entry_exists(target):
            return
        raise
    unlink_quietly(backup)


@contextlib.contextmanager
def staged_outputs(paths: Sequence[Path]) -> Generator[dict[Path, Path]]:
    """Stage a family before opening writers. Single files publish directly."""
    if len(paths) <= 1:
        yield {path: path for path in paths}
        return
    with OutputBatch() as batch:
        yield {path: batch.stage(path) for path in paths}
