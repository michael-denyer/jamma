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
import stat
import uuid
from collections.abc import Generator, Sequence
from dataclasses import dataclass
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

    ``retain`` transfers the temp to a recovery artifact. If the rename
    reports an error, check which name still identifies the writer's file.
    After ``discard`` it keeps nothing and returns None.
    """

    def __init__(self, path: Path, *, suffix: str = "") -> None:
        self.path = path
        self.temp_path = publish_temp_path(path, suffix=suffix)
        self._finished = False

    def __enter__(self) -> Path:
        _require_unused(self.temp_path)
        return self.temp_path

    def retain(self, recovery_path: Path | None = None) -> Path | None:
        """Keep the output, returning its actual path even when rename fails.

        Omit the destination to leave uncertain bytes at the temporary name.
        Return None if the temp was discarded or its location cannot be verified.
        """
        if self._finished:
            return None
        self._finished = True
        try:
            temp = _TrackedFile.capture(self.temp_path)
        except OSError:
            return None
        if recovery_path is None:
            return temp.path
        try:
            return temp.path.replace(recovery_path)
        except OSError as error:
            logger.warning(
                f"Rename from {temp.path} to {recovery_path} reported {error}"
            )
            for path in (temp.path, recovery_path):
                with contextlib.suppress(OSError):
                    if os.path.samestat(temp.identity, os.lstat(path)):
                        return path
            return None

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
        if exc_type is not None:
            self.discard()
            return
        self._finished = True
        temp = _TrackedFile.capture(self.temp_path)
        try:
            self.temp_path.replace(self.path)
        except BaseException:
            temp.discard()
            raise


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


def _entry(path: Path) -> os.stat_result | None:
    """Include dangling symlinks and propagate errors other than absence."""
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


def _may_exist(path: Path) -> bool:
    """Count an entry that cannot be read as present, so a warning names it."""
    try:
        return _entry(path) is not None
    except OSError:
        return True


def _require_unused(path: Path) -> None:
    if _entry(path) is not None:
        raise FileExistsError(path)


@dataclass(frozen=True, slots=True)
class _TrackedFile:
    """A stage or backup whose name can outlive or change its owner."""

    path: Path
    identity: os.stat_result

    @classmethod
    def capture(cls, path: Path) -> _TrackedFile:
        """Report a file that cannot be identified for publication or cleanup."""
        try:
            return cls(path, os.lstat(path))
        except OSError as error:
            logger.warning(f"Could not identify temporary output at {path}: {error}")
            raise

    def verify(self) -> None:
        if not os.path.samestat(self.identity, os.lstat(self.path)):
            raise FileExistsError(f"File changed at {self.path}, leaving it alone")

    def discard(self) -> None:
        try:
            self.verify()
        except FileNotFoundError:
            return
        except OSError as error:
            logger.warning(f"Could not clean up {self.path}: {error}")
        else:
            unlink_quietly(self.path)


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
        _require_unused(temp)
        self._staged[path] = temp
        return temp

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        ready: dict[Path, _TrackedFile] = {}
        try:
            if exc_type is not None:
                return
            for target, temp in self._staged.items():
                stage = _TrackedFile.capture(temp)
                if not stat.S_ISREG(stage.identity.st_mode):
                    raise OSError(f"Expected a regular staged file at {temp}")
                if target.is_dir():
                    raise IsADirectoryError(target)
                ready[target] = stage
            self._commit(ready)
        finally:
            try:
                for target, temp in self._staged.items():
                    if target in ready:
                        ready[target].discard()
                    else:
                        unlink_quietly(temp)
            except BaseException:
                kept = [str(p) for p in self._staged.values() if _may_exist(p)]
                if kept:
                    logger.warning(f"Cleanup interrupted. Check {', '.join(kept)}")
                raise

    @staticmethod
    def _commit(ready: dict[Path, _TrackedFile]) -> None:
        """Register each original before either rename can be interrupted.

        Only a completed commit discards backups wholesale. Rollback consumes
        each backup as it restores it. Interrupts in either path leave the
        outstanding entries available for recovery diagnostics.
        """
        undo: dict[Path, _TrackedFile | None] = {}
        committed = False
        try:
            for target, stage in ready.items():
                stage.verify()
                _save_original(target, undo)
                stage.path.replace(target)
        except BaseException as error:
            for target, saved in reversed(undo.items()):
                try:
                    _restore(target, saved, ready[target])
                except OSError as failure:
                    action = (
                        f"restore from {saved.path}" if saved else "remove new file"
                    )
                    note = f"Rollback failed for {target} ({action}): {failure}"
                    error.add_note(note)
                    logger.warning(note)
            undo.clear()
            raise
        else:
            committed = True
            for backup in reversed(undo.values()):
                if backup is not None:
                    backup.discard()
            undo.clear()
        finally:
            _warn_unsettled_outputs(undo, committed=committed)


def _warn_unsettled_outputs(
    undo: dict[Path, _TrackedFile | None], *, committed: bool
) -> None:
    """Identify unfinished work even if an interrupt prevents error notes.

    A missing backup is expected once the commit finished, or once rollback
    restored it. Otherwise the target lost its previous output.
    """
    for target, backup in undo.items():
        if backup is None:
            logger.warning(f"Publication interrupted. Check new output at {target}")
            continue
        try:
            backup.verify()
        except FileNotFoundError:
            if committed:
                continue
            try:
                current = _entry(target)
            except OSError as failure:
                logger.warning(f"Could not confirm {target} was restored: {failure}")
                continue
            if current is None or not os.path.samestat(current, backup.identity):
                logger.warning(
                    f"Previous output for {target} was not restored; "
                    f"its backup {backup.path} is gone"
                )
        except OSError as failure:
            logger.warning(f"Check backup {backup.path} for {target}: {failure}")
        else:
            logger.warning(f"Previous output for {target} kept at {backup.path}")


def _recovery_pattern(base: Path) -> str:
    """Match the complete names of stages, backups and nested writer temps.

    A nested temp ends in its ID or in the target's own suffix, as a NumPy
    writer's does for a .npy target.
    """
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
                except FileNotFoundError:
                    continue
                except OSError:
                    pass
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


def _save_original(target: Path, undo: dict[Path, _TrackedFile | None]) -> None:
    """Back up the directory entry without copying its contents.

    A link can succeed even if an interrupt prevents its return. Record the
    original identity first. If links are unavailable, claim a fresh name
    exclusively before registering the move so a collision cannot be undone
    as though it were our own link. A failure before that registration names
    any file left at the backup name.
    """
    original = _entry(target)
    if original is None:
        undo[target] = None
        return
    backup = _TrackedFile(publish_temp_path(_family_base(target)), original)
    undo[target] = backup
    try:
        os.link(target, backup.path, follow_symlinks=False)
        return
    except FileExistsError:
        del undo[target]
        raise
    except NotImplementedError:
        pass
    except OSError as failure:
        if failure.errno not in _LINK_UNAVAILABLE:
            raise

    reservation = None
    try:
        del undo[target]
        with backup.path.open("xb") as handle:
            reservation = _TrackedFile(backup.path, os.fstat(handle.fileno()))
        undo[target] = backup
        target.replace(backup.path)
    except BaseException:
        if reservation is not None:
            reservation.discard()
        elif _may_exist(backup.path):
            logger.warning(f"Check {backup.path}, left while backing up {target}")
        raise


def _restore(target: Path, backup: _TrackedFile | None, stage: _TrackedFile) -> None:
    """Undo only a change this publisher made.

    If the original never moved, only a redundant hard link needs cleanup.
    Otherwise a surviving target must be the staged file before we can
    replace or remove it.
    """
    current = _entry(target)
    if current is not None:
        if backup is not None and os.path.samestat(current, backup.identity):
            backup.discard()
            return
        if not os.path.samestat(current, stage.identity):
            raise FileExistsError(f"File changed at {target}, leaving it alone")
    if backup is not None:
        backup.verify()
        backup.path.replace(target)
    elif current is not None:
        target.unlink()


@contextlib.contextmanager
def staged_outputs(paths: Sequence[Path]) -> Generator[dict[Path, Path]]:
    """Stage a family before opening writers. Single files publish directly."""
    if len(paths) <= 1:
        yield {path: path for path in paths}
        return
    with OutputBatch() as batch:
        yield {path: batch.stage(path) for path in paths}
