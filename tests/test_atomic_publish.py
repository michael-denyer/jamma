"""Tests for the shared atomic-publish primitives.

These pin the two properties callers depend on and that a rename would
otherwise silently break: the temp path is a sibling of the destination (so
os.replace is atomic), and it is unique per writer (so concurrent publishers
do not clobber each other). Assertions are on structure, never on the exact
generated name.
"""

from __future__ import annotations

import errno
import os
import shutil
from pathlib import Path

import pytest

from jamma.utils.atomic_publish import (
    AtomicOutput,
    OutputBatch,
    publish_temp_path,
    unlink_quietly,
)
from tests.assoc_writer_helpers import _captured_warnings


@pytest.mark.tier0
class TestPublishTempPath:
    """publish_temp_path builds a unique sibling of its destination."""

    def test_temp_is_sibling_of_destination(self) -> None:
        """os.replace() is only atomic within one filesystem, so stay beside."""
        target = Path("/data/run/result.cXX.txt")
        assert publish_temp_path(target).parent == target.parent

    def test_temp_differs_from_destination(self) -> None:
        """A temp equal to the target would make the write non-atomic."""
        target = Path("/data/run/result.cXX.txt")
        assert publish_temp_path(target) != target

    def test_temp_is_unique_per_call(self) -> None:
        """Two writers publishing one destination must not share a temp file."""
        target = Path("/data/run/result.cXX.txt")
        names = {publish_temp_path(target).name for _ in range(100)}
        assert len(names) == 100

    def test_temp_carries_pid(self) -> None:
        """The pid narrows a stray temp to the process that abandoned it."""
        target = Path("/data/run/result.cXX.txt")
        assert f".{os.getpid()}." in publish_temp_path(target).name

    def test_nested_temp_names_fit_the_filename_limit(self) -> None:
        """A writer's own temp inside a staged temp must still be a legal name."""
        target = Path("/data/run") / ("p" * 238 + ".assoc.txt")
        staged = publish_temp_path(target, suffix=".txt")
        nested = publish_temp_path(staged)
        assert len(os.fsencode(staged.name)) <= 255
        assert len(os.fsencode(nested.name)) <= 255
        assert staged.suffix == ".txt"
        assert staged.parent == target.parent

    def test_a_suffix_too_long_for_any_stem_still_returns(self) -> None:
        """No stem can fit, so the name is left for the OS to reject."""
        suffix = "." + "s" * 240
        staged = publish_temp_path(Path("/data/run") / f"x{suffix}", suffix=suffix)
        assert staged.parent == Path("/data/run")
        assert staged.suffix == suffix

    def test_temp_is_hidden(self) -> None:
        """A dotted name keeps an in-flight publish out of a casual listing."""
        assert publish_temp_path(Path("/data/run/result.txt")).name.startswith(".")

    def test_suffix_is_appended_when_requested(self) -> None:
        """np.save appends .npy when absent, so .npy callers ask for it here."""
        tmp = publish_temp_path(Path("/data/run/result.eigenD.npy"), suffix=".npy")
        assert tmp.suffix == ".npy"

    def test_suffix_replaces_the_destination_extension(self) -> None:
        """With a suffix the stem is used, so the extension is not doubled."""
        tmp = publish_temp_path(Path("/data/run/result.eigenD.npy"), suffix=".npy")
        assert not tmp.name.endswith(".npy.npy")
        assert "result.eigenD" in tmp.name

    def test_without_suffix_the_full_name_is_kept(self) -> None:
        """Text callers keep the whole name so the temp is traceable."""
        tmp = publish_temp_path(Path("/data/run/result.cXX.txt"))
        assert "result.cXX.txt" in tmp.name


@pytest.mark.tier0
class TestUnlinkQuietly:
    """unlink_quietly removes a file without raising on a failure path."""

    def test_removes_an_existing_file(self, tmp_path: Path) -> None:
        target = tmp_path / "leftover.tmp"
        target.write_text("x")

        unlink_quietly(target)

        assert not target.exists()

    def test_absent_file_is_not_an_error(self, tmp_path: Path) -> None:
        """Cleanup runs on paths that may never have been created."""
        unlink_quietly(tmp_path / "never-created.tmp")

    def test_does_not_raise_when_removal_fails(self, tmp_path: Path) -> None:
        """Cleanup must never mask the real error it is unwinding from.

        A directory raises OSError (not FileNotFoundError) from Path.unlink,
        which is the branch that has to stay quiet.
        """
        blocked = tmp_path / "a-directory"
        blocked.mkdir()

        unlink_quietly(blocked)

        assert blocked.exists()

    def test_accepts_a_string_path(self, tmp_path: Path) -> None:
        """Callers pass raw memmap/chunk path strings straight through."""
        target = tmp_path / "leftover.tmp"
        target.write_text("x")

        unlink_quietly(str(target))

        assert not target.exists()


@pytest.mark.tier0
class TestAtomicOutput:
    """AtomicOutput owns the ordinary publish and cleanup lifecycle."""

    def test_success_publishes_bytes_and_removes_temp(self, tmp_path: Path) -> None:
        target = tmp_path / "result.txt"
        with AtomicOutput(target) as tmp_path_for_write:
            tmp_path_for_write.write_text("new contents")
            assert not target.exists()

        assert target.read_text() == "new contents"
        assert not list(tmp_path.glob(".result.txt.tmp.*"))

    def test_writer_failure_preserves_existing_target(self, tmp_path: Path) -> None:
        target = tmp_path / "result.txt"
        target.write_text("old contents")

        with pytest.raises(RuntimeError, match="injected write failure"):
            with AtomicOutput(target) as tmp_path_for_write:
                tmp_path_for_write.write_text("partial")
                raise RuntimeError("injected write failure")

        assert target.read_text() == "old contents"
        assert not list(tmp_path.glob(".result.txt.tmp.*"))

    def test_keyboard_interrupt_cleans_temp(self, tmp_path: Path) -> None:
        target = tmp_path / "result.txt"

        with pytest.raises(KeyboardInterrupt):
            with AtomicOutput(target) as tmp_path_for_write:
                tmp_path_for_write.write_text("partial")
                raise KeyboardInterrupt

        assert not target.exists()
        assert not list(tmp_path.glob(".result.txt.tmp.*"))

    def test_replace_failure_preserves_existing_target_and_cleans_temp(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "result.txt"
        target.write_text("old contents")

        def raise_on_replace(self: Path, target: object) -> None:
            raise OSError("injected replace failure")

        monkeypatch.setattr(Path, "replace", raise_on_replace)

        with pytest.raises(OSError, match="injected replace failure"):
            with AtomicOutput(target) as tmp_path_for_write:
                tmp_path_for_write.write_text("new contents")

        assert target.read_text() == "old contents"
        assert not list(tmp_path.glob(".result.txt.tmp.*"))

    def test_suffix_is_used_for_numpy_style_writers(self, tmp_path: Path) -> None:
        target = tmp_path / "result.eigenD.npy"
        with AtomicOutput(target, suffix=".npy") as tmp_path_for_write:
            assert tmp_path_for_write.suffix == ".npy"
            tmp_path_for_write.write_bytes(b"binary")

        assert target.read_bytes() == b"binary"
        assert not list(tmp_path.glob(".result.eigenD.tmp.*.npy"))

    def test_existing_temp_is_never_opened_for_overwrite(self, tmp_path: Path) -> None:
        target = tmp_path / "result.txt"
        output = AtomicOutput(target)
        output.temp_path.write_text("other run")
        with pytest.raises(FileExistsError), output as temp:
            temp.write_text("new")
        assert output.temp_path.read_text() == "other run"
        assert not target.exists()

    @pytest.mark.parametrize("interrupted", [False, True])
    def test_cleanup_does_not_remove_reused_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupted: bool
    ) -> None:
        target = tmp_path / "result.txt"
        original = Path.replace

        def replace(source, dest):
            result = original(source, dest)
            source.write_text("other run")
            if interrupted:
                raise KeyboardInterrupt
            return result

        monkeypatch.setattr(Path, "replace", replace)
        output = AtomicOutput(target)
        try:
            with output as temp:
                temp.write_text("new")
        except KeyboardInterrupt:
            assert interrupted
        assert target.read_text() == "new"
        assert output.temp_path.read_text() == "other run"

    def test_partial_rename_can_succeed_before_an_io_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        partial = tmp_path / "result.txt.partial"
        original = Path.replace

        def replace(source, target):
            original(source, target)
            raise OSError(errno.EIO, "lost rename acknowledgement")

        monkeypatch.setattr(Path, "replace", replace)
        output = AtomicOutput(tmp_path / "result.txt")
        with output as temp:
            temp.write_text("recoverable")
            retained = output.retain(partial)
        assert retained == partial
        assert partial.read_text() == "recoverable"
        assert not temp.exists()

    def test_temp_stat_error_names_the_unpublished_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "result.txt"
        target.write_text("old")
        lstat = os.lstat

        def inaccessible(path, *args, **kwargs):
            if path == temp:
                raise PermissionError("cannot stat temp")
            return lstat(path, *args, **kwargs)

        with _captured_warnings() as messages, pytest.raises(PermissionError):
            with AtomicOutput(target) as temp:
                temp.write_text("new")
                monkeypatch.setattr(os, "lstat", inaccessible)
        assert target.read_text() == "old"
        assert temp.read_text() == "new"
        assert any(str(temp) in m for m in messages)


def _family(folder: Path, *, existing: bool) -> list[Path]:
    targets = [folder / f"t{i}.txt" for i in range(3)]
    if existing:
        for target in targets:
            target.write_text("old")
    return targets


def _publish(targets: list[Path]) -> None:
    with OutputBatch() as batch:
        for target in targets:
            batch.stage(target).write_text("new")


def _hidden(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.name.startswith("."))


def _original_survives(target: Path) -> bool:
    """The previous contents are still on disk, at the target or in a backup."""
    candidates = [target, *target.parent.glob(f".{target.name}.tmp.*")]
    return any(p.is_file() and p.read_text() == "old" for p in candidates)


def _kept_backups_are_named(folder: Path, report: str) -> bool:
    """Every hidden file that still holds a previous output appears in ``report``."""
    kept = [p for p in folder.iterdir() if p.name.startswith(".")]
    return all(p.name in report for p in kept if p.read_text() == "old")


def _is_staged(source: Path) -> bool:
    """Staged temps keep the target's suffix; backups end in their uuid."""
    return source.suffix == ".txt"


@pytest.mark.tier0
class TestOutputBatch:
    """A handled failure rolls back a family or identifies recovery paths."""

    @pytest.mark.parametrize("existing", [False, True])
    @pytest.mark.parametrize("after_rename", [False, True])
    def test_interrupted_publication_rolls_the_family_back(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        existing: bool,
        after_rename: bool,
    ) -> None:
        targets = _family(tmp_path, existing=existing)
        original = Path.replace

        def replace(source: Path, target: Path) -> Path:
            interrupt = target == targets[1] and _is_staged(source)
            if interrupt and not after_rename:
                raise KeyboardInterrupt
            result = original(source, target)
            if interrupt:
                raise KeyboardInterrupt
            return result

        monkeypatch.setattr(Path, "replace", replace)
        with pytest.raises(KeyboardInterrupt):
            _publish(targets)
        for target in targets:
            if existing:
                assert target.read_text() == "old"
            else:
                assert not target.exists()
        assert _hidden(tmp_path) == []

    def test_interrupted_rollback_keeps_every_original(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        targets = _family(tmp_path, existing=True)
        original = Path.replace

        def replace(source: Path, target: Path) -> Path:
            if _is_staged(source) and target == targets[2]:
                raise OSError("third publish fails")
            if not _is_staged(source) and target == targets[1]:
                raise KeyboardInterrupt
            return original(source, target)

        monkeypatch.setattr(Path, "replace", replace)
        with _captured_warnings() as messages, pytest.raises(KeyboardInterrupt):
            _publish(targets)
        assert all(_original_survives(target) for target in targets)
        assert _kept_backups_are_named(tmp_path, "\n".join(messages))
        assert not any(str(targets[2]) in m for m in messages)

    def test_a_restore_that_cannot_be_checked_is_not_reported_as_lost(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        targets = _family(tmp_path, existing=True)
        replace, lstat = Path.replace, os.lstat
        interrupted = False

        def interrupt(source: Path, target: Path) -> Path:
            nonlocal interrupted
            if _is_staged(source) and target == targets[2]:
                raise OSError("third publish fails")
            if not _is_staged(source) and target == targets[1]:
                interrupted = True
                raise KeyboardInterrupt
            return replace(source, target)

        def unreadable(path, *args, **kwargs):
            if interrupted and Path(path) == targets[2]:
                raise PermissionError(errno.EACCES, "denied", str(path))
            return lstat(path, *args, **kwargs)

        monkeypatch.setattr(Path, "replace", interrupt)
        monkeypatch.setattr(os, "lstat", unreadable)
        with _captured_warnings() as messages, pytest.raises(KeyboardInterrupt):
            _publish(targets)
        assert targets[2].read_text() == "old"
        reports = [m for m in messages if str(targets[2]) in m]
        assert reports
        assert not any("not restored" in m for m in reports)

    def test_a_failed_restore_stays_named_when_its_note_is_interrupted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class NoteInterrupted(OSError):
            def add_note(self, note: str) -> None:
                raise KeyboardInterrupt

        targets = _family(tmp_path, existing=True)
        original = Path.replace

        def replace(source: Path, target: Path) -> Path:
            if _is_staged(source) and target == targets[2]:
                raise NoteInterrupted("third publish fails")
            if not _is_staged(source) and target == targets[1]:
                raise OSError("restore fails")
            return original(source, target)

        monkeypatch.setattr(Path, "replace", replace)
        with _captured_warnings() as messages, pytest.raises(KeyboardInterrupt):
            _publish(targets)
        assert all(_original_survives(target) for target in targets)
        assert _kept_backups_are_named(tmp_path, "\n".join(messages))

    def test_an_interrupt_while_discarding_backups_names_the_rest(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        targets = _family(tmp_path, existing=True)
        original = Path.unlink

        def unlink(path: Path, missing_ok: bool = False) -> None:
            if path.name.startswith(".t1.txt.tmp."):
                raise KeyboardInterrupt
            original(path, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", unlink)
        with _captured_warnings() as messages, pytest.raises(KeyboardInterrupt):
            _publish(targets)
        assert [target.read_text() for target in targets] == ["new"] * 3
        assert _kept_backups_are_named(tmp_path, "\n".join(messages))
        assert not any(str(targets[2]) in m for m in messages)

    @pytest.mark.parametrize("publish_fails", [False, True])
    @pytest.mark.parametrize(
        "link_error", sorted({errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP})
    )
    def test_republishing_without_hard_links_needs_no_copies(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        publish_fails: bool,
        link_error: int,
    ) -> None:
        targets = _family(tmp_path, existing=True)
        original = Path.replace

        def no_link(*args: object, **kwargs: object) -> None:
            raise OSError(link_error, "hard links unsupported")

        def no_space(*args: object, **kwargs: object) -> None:
            raise OSError(errno.ENOSPC, "no space for a copy")

        def replace(source: Path, target: Path) -> Path:
            if publish_fails and _is_staged(source) and target == targets[2]:
                raise OSError("third publish fails")
            return original(source, target)

        monkeypatch.setattr(os, "link", no_link)
        monkeypatch.setattr(shutil, "copy2", no_space)
        monkeypatch.setattr(Path, "replace", replace)
        if publish_fails:
            with pytest.raises(OSError, match="third publish fails"):
                _publish(targets)
        else:
            _publish(targets)
        expected = "old" if publish_fails else "new"
        assert [target.read_text() for target in targets] == [expected] * 3
        assert _hidden(tmp_path) == []

    def test_staging_names_leftovers_without_deleting_them(
        self, tmp_path: Path
    ) -> None:
        target = tmp_path / "result.loco.cXX.chr1.npy"
        leftovers = [
            tmp_path / ".result.loco.cXX.chr1.tmp.11.aaaaaaaa.npy",
            tmp_path / "..result.loco.cXX.chr1.tmp.11.aaaaaaaa.tmp.11.bbbbbbbb.npy",
            tmp_path / ".result.loco.cXX.chr1.npy.tmp.12.cccccccc",
        ]
        unrelated = [
            tmp_path / ".result.loco.cXX.chr10.tmp.11.dddddddd.npy",
            tmp_path / ".result.loco.cXX.chr1.tmp.11.eeeeeeee.txt",
        ]
        for path in [*leftovers, *unrelated]:
            path.write_bytes(b"x")
        with _captured_warnings() as messages, OutputBatch() as batch:
            batch.stage(target).write_bytes(b"new")
        assert len(messages) == 1
        assert all(path.name in messages[0] for path in leftovers)
        assert not any(path.name in messages[0] for path in unrelated)
        assert all(path.exists() for path in [*leftovers, *unrelated])
        assert target.read_bytes() == b"new"

    def test_a_leftover_removed_during_the_scan_does_not_abort_staging(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "result.loco.cXX.chr1.npy"
        (tmp_path / ".result.loco.cXX.chr1.tmp.11.aaaaaaaa.npy").write_bytes(b"x")
        real_lstat = Path.lstat

        def vanished(path: Path) -> os.stat_result:
            if ".tmp.11." in path.name:
                raise FileNotFoundError(path)
            return real_lstat(path)

        monkeypatch.setattr(Path, "lstat", vanished)
        with OutputBatch() as batch:
            batch.stage(target).write_bytes(b"new")
        assert target.read_bytes() == b"new"

    @pytest.mark.parametrize(
        ("name", "writer_suffix"),
        [
            ("result.pheno1.assoc.txt", ""),
            ("result.loco.cXX.chr1.txt", ""),
            ("result.loco.cXX.chr1.npy", ".npy"),
        ],
    )
    def test_staging_names_every_temp_a_killed_writer_leaves(
        self, tmp_path: Path, name: str, writer_suffix: str
    ) -> None:
        target = tmp_path / name
        staged = publish_temp_path(target, suffix=target.suffix)
        nested = publish_temp_path(staged, suffix=writer_suffix)
        backup = publish_temp_path(target)
        for path in (staged, nested, backup):
            path.write_bytes(b"x")
        with _captured_warnings() as messages, OutputBatch() as batch:
            batch.stage(target).write_bytes(b"new")
        assert len(messages) == 1
        assert all(p.name in messages[0] for p in (staged, nested, backup))

    @pytest.mark.parametrize("phase", ["publish", "rollback"])
    def test_unreadable_metadata_never_costs_the_original(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
    ) -> None:
        targets = _family(tmp_path, existing=True)
        real_lstat, real_replace = os.lstat, Path.replace
        rolling_back = False

        def lstat(path, *args, **kwargs):
            if phase == "publish" and path == targets[0]:
                raise OSError(errno.EIO, "cannot stat target")
            if (
                phase == "rollback"
                and rolling_back
                and Path(path).name.startswith(".t0.txt.tmp.")
            ):
                raise OSError(errno.EIO, "cannot stat backup")
            return real_lstat(path, *args, **kwargs)

        def replace(source, target):
            nonlocal rolling_back
            if target == targets[1] and _is_staged(source):
                rolling_back = True
                raise OSError("second publish fails")
            return real_replace(source, target)

        with monkeypatch.context() as patch, _captured_warnings() as messages:
            patch.setattr(os, "lstat", lstat)
            patch.setattr(Path, "replace", replace)
            with pytest.raises(OSError) as caught:
                _publish(targets)
        assert all(_original_survives(target) for target in targets)
        report = messages + getattr(caught.value, "__notes__", [])
        assert _kept_backups_are_named(tmp_path, "\n".join(report))

    def test_backup_collision_protects_both_originals(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        targets = _family(tmp_path, existing=True)
        original = os.link

        def link(source, backup, **kwargs):
            if source == targets[1]:
                backup.write_bytes(b"another run")
            return original(source, backup, **kwargs)

        monkeypatch.setattr(os, "link", link)
        with pytest.raises(FileExistsError):
            _publish(targets)
        assert [p.read_text() for p in targets] == ["old"] * 3
        assert [(tmp_path / name).read_bytes() for name in _hidden(tmp_path)] == [
            b"another run"
        ]

    @pytest.mark.parametrize("after_link", [False, True])
    def test_backup_io_error_aborts_publication(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, after_link: bool
    ) -> None:
        targets = _family(tmp_path, existing=True)
        original = os.link

        def link(source, backup, **kwargs):
            if source != targets[1] or after_link:
                original(source, backup, **kwargs)
            if source == targets[1]:
                raise OSError(errno.EIO, "backup failed")

        monkeypatch.setattr(os, "link", link)
        with pytest.raises(OSError, match="backup failed"):
            _publish(targets)
        assert [p.read_text() for p in targets] == ["old"] * 3
        assert _hidden(tmp_path) == []

    @pytest.mark.parametrize(
        "name", [".study.txt", "p" * 246 + ".txt", "界" * 83 + ".npy"]
    )
    def test_recovery_recognises_long_and_hidden_targets(
        self, tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / name
        target.write_text("previous")
        original = Path.unlink

        def interrupt_cleanup(path, *args, **kwargs):
            if path.is_file() and path.read_text() == "previous":
                raise KeyboardInterrupt
            original(path, *args, **kwargs)

        with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
            patch.setattr(Path, "unlink", interrupt_cleanup)
            _publish([target])
        (backup,) = (p for p in tmp_path.iterdir() if p != target)
        staged = OutputBatch().stage(target)
        nested = AtomicOutput(
            staged, suffix=".npy" if target.suffix == ".npy" else ""
        ).temp_path
        for path in (staged, nested):
            assert len(os.fsencode(path.name)) <= 255
            path.write_text("abandoned")
        with _captured_warnings() as messages:
            _publish([target])
        assert len(messages) == 1
        assert all(p.name in messages[0] for p in (backup, staged, nested))
        assert backup.read_text() == "previous"
        assert staged.read_text() == nested.read_text() == "abandoned"

    def test_recovery_still_names_unshortened_files_from_an_earlier_run(
        self, tmp_path: Path
    ) -> None:
        name = "p" * 216
        target = tmp_path / f"{name}.txt"
        stage = tmp_path / f".{name}.tmp.42.01234567.txt"
        backup = tmp_path / f".{name}.txt.tmp.42.89abcdef"
        other = tmp_path / f".{name}x.txt.tmp.42.89abcdef"
        for path in (stage, backup, other):
            path.write_text("keep")
        with _captured_warnings() as messages:
            _publish([target])
        assert len(messages) == 1
        assert stage.name in messages[0]
        assert backup.name in messages[0]
        assert other.name not in messages[0]
        assert all(p.read_text() == "keep" for p in (stage, backup, other))

    @pytest.mark.parametrize("race", [True, False])
    def test_scan_ignores_lookalikes_and_names_surviving_backup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, race: bool
    ) -> None:
        target = tmp_path / "out.txt"
        backup = publish_temp_path(target)
        vanished = publish_temp_path(target, suffix=target.suffix)
        other = [
            tmp_path / ".out.tmp.99.aaaaaaaa.txt.gz",
            tmp_path / ".out.txt.tmp.notes",
            tmp_path / "..out.tmp.99.bbbbbbbb.txt",
        ]
        for path in [backup, *other]:
            path.write_text("keep")
        if race:
            vanished.write_text("active")
        lstat = Path.lstat

        def concurrent_cleanup(path):
            if path == vanished:
                path.unlink(missing_ok=True)
            return lstat(path)

        monkeypatch.setattr(Path, "lstat", concurrent_cleanup)
        with _captured_warnings() as messages:
            _publish([target])
        assert len(messages) == 1
        assert backup.name in messages[0]
        assert all(p.name not in messages[0] for p in [vanished, *other])
        assert all(p.read_text() == "keep" for p in [backup, *other])

    def test_missing_backup_is_reported_and_rollback_continues(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        targets = _family(tmp_path, existing=True)
        original = Path.replace

        def replace(source, target):
            if target == targets[2] and _is_staged(source):
                (lost,) = tmp_path.glob(".t1.txt.tmp.*")
                lost.unlink()
                raise OSError("third publish fails")
            return original(source, target)

        monkeypatch.setattr(Path, "replace", replace)
        with pytest.raises(OSError, match="third publish fails") as caught:
            _publish(targets)
        assert targets[0].read_text() == targets[2].read_text() == "old"
        assert any(str(targets[1]) in n for n in getattr(caught.value, "__notes__", []))

    def test_unpublished_target_created_elsewhere_is_not_removed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        targets = _family(tmp_path, existing=False)
        original = Path.replace

        def replace(source, target):
            if target == targets[1]:
                target.write_text("another writer")
                raise KeyboardInterrupt
            return original(source, target)

        monkeypatch.setattr(Path, "replace", replace)
        with pytest.raises(KeyboardInterrupt):
            _publish(targets)
        assert list(tmp_path.iterdir()) == [targets[1]]
        assert targets[1].read_text() == "another writer"

    @pytest.mark.parametrize(
        "failure", [OSError(errno.EIO, "link failed"), KeyboardInterrupt()]
    )
    def test_uncertain_link_does_not_restore_a_foreign_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: BaseException
    ) -> None:
        """A failed link need not report EEXIST when its destination is occupied."""
        targets = _family(tmp_path, existing=True)
        original = os.link

        def link(source, backup, **kwargs):
            if source == targets[1]:
                backup.write_bytes(b"other run")
                raise failure
            original(source, backup, **kwargs)

        monkeypatch.setattr(os, "link", link)
        with pytest.raises(type(failure)):
            _publish(targets)
        assert [p.read_text() for p in targets] == ["old"] * 3
        assert [(tmp_path / name).read_bytes() for name in _hidden(tmp_path)] == [
            b"other run"
        ]

    @pytest.mark.parametrize("rollback", [False, True])
    def test_reused_backup_name_is_never_consumed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rollback: bool
    ) -> None:
        targets = _family(tmp_path, existing=True)
        original = Path.replace

        def replace(source, target):
            if target == targets[1] and _is_staged(source):
                (backup,) = tmp_path.glob(".t0.txt.tmp.*")
                original(backup, tmp_path / "moved")
                backup.write_text("other run")
                if rollback:
                    raise OSError("publish failed")
            return original(source, target)

        monkeypatch.setattr(Path, "replace", replace)
        with _captured_warnings() as messages:
            if rollback:
                with pytest.raises(OSError, match="publish failed") as caught:
                    _publish(targets)
                assert any(
                    str(targets[0]) in n for n in getattr(caught.value, "__notes__", [])
                )
            else:
                _publish(targets)
        assert targets[0].read_text() == "new"
        assert (tmp_path / "moved").read_text() == "old"
        (survivor,) = tmp_path.glob(".t0.txt.tmp.*")
        assert survivor.read_text() == "other run"
        assert any(str(survivor) in m for m in messages)

    def test_interrupted_publish_does_not_remove_a_replacement_from_elsewhere(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        targets = _family(tmp_path, existing=False)
        other = tmp_path / "another"
        other.write_text("other run")
        original = Path.replace

        def replace(source, target):
            if target == targets[2]:
                original(other, targets[0])
                raise KeyboardInterrupt
            return original(source, target)

        monkeypatch.setattr(Path, "replace", replace)
        with _captured_warnings() as messages, pytest.raises(KeyboardInterrupt):
            _publish(targets)
        assert list(tmp_path.iterdir()) == [targets[0]]
        assert targets[0].read_text() == "other run"
        assert any(str(targets[0]) in m for m in messages)

    @pytest.mark.parametrize("existing", [False, True])
    def test_reused_stage_survives_cleanup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing: bool
    ) -> None:
        targets = _family(tmp_path, existing=existing)
        original = Path.replace
        reused = tmp_path / "replacement"
        reused.write_text("other run")

        def replace(source, target):
            result = original(source, target)
            if target == targets[0] and _is_staged(source):
                original(reused, source)
            if target == targets[1] and _is_staged(source):
                raise KeyboardInterrupt
            return result

        monkeypatch.setattr(Path, "replace", replace)
        with pytest.raises(KeyboardInterrupt):
            _publish(targets)
        assert [p.read_text() for p in targets if p.exists()] == (
            ["old"] * 3 if existing else []
        )
        assert [(tmp_path / name).read_text() for name in _hidden(tmp_path)] == [
            "other run"
        ]

    def test_unreadable_collision_on_filesystem_without_links(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        targets = _family(tmp_path, existing=True)
        lstat = os.lstat

        def no_link(source, backup, **kwargs):
            if source == targets[1]:
                backup.write_text("other run")
            raise OSError(errno.ENOTSUP, "links unavailable")

        def inaccessible(path, *args, **kwargs):
            if Path(path).name.startswith(".t1.txt.tmp."):
                raise PermissionError("cannot stat backup")
            return lstat(path, *args, **kwargs)

        with monkeypatch.context() as patch, pytest.raises(OSError):
            patch.setattr(os, "link", no_link)
            patch.setattr(os, "lstat", inaccessible)
            _publish(targets)
        assert [p.read_text() for p in targets] == ["old"] * 3
        assert [(tmp_path / name).read_text() for name in _hidden(tmp_path)] == [
            "other run"
        ]

    def test_interrupted_removal_names_new_files_still_published(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        targets = _family(tmp_path, existing=False)
        replace, unlink = Path.replace, Path.unlink

        def fail_last(source, target):
            if target == targets[2]:
                raise OSError("last publish failed")
            return replace(source, target)

        def interrupt(path, **kwargs):
            if path == targets[1]:
                raise KeyboardInterrupt
            unlink(path, **kwargs)

        monkeypatch.setattr(Path, "replace", fail_last)
        monkeypatch.setattr(Path, "unlink", interrupt)
        with _captured_warnings() as messages, pytest.raises(KeyboardInterrupt):
            _publish(targets)
        for target in targets[:2]:
            assert target.read_text() == "new"
            assert any(str(target) in m for m in messages)

    def test_fallback_collision_preserves_an_existing_link_to_the_original(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        targets = _family(tmp_path, existing=True)
        link = os.link

        def unavailable(source, backup, **kwargs):
            if source == targets[1]:
                link(source, backup, **kwargs)
            raise OSError(errno.EPERM, "cannot link")

        monkeypatch.setattr(os, "link", unavailable)
        with pytest.raises(FileExistsError):
            _publish(targets)
        assert [p.read_text() for p in targets] == ["old"] * 3
        (backup,) = tmp_path.glob(".t1.txt.tmp.*")
        assert backup.samefile(targets[1])

    @pytest.mark.parametrize(
        "failure", [KeyboardInterrupt(), OSError(errno.EIO, "fstat failed")]
    )
    def test_a_reservation_left_by_a_failed_backup_is_named(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: BaseException
    ) -> None:
        targets = _family(tmp_path, existing=True)

        def no_link(*args, **kwargs):
            raise OSError(errno.EPERM, "cannot link")

        def fstat(fd: int) -> os.stat_result:
            raise failure

        monkeypatch.setattr(os, "link", no_link)
        monkeypatch.setattr(os, "fstat", fstat)
        with _captured_warnings() as messages, pytest.raises(type(failure)):
            _publish(targets)
        (reservation,) = _hidden(tmp_path)
        assert [p.read_text() for p in targets] == ["old"] * 3
        assert any(reservation in m for m in messages)

    def test_a_link_made_before_an_interrupt_is_named(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        targets = _family(tmp_path, existing=True)
        link, open_ = os.link, Path.open

        def reported_after_the_fact(source, backup, **kwargs):
            link(source, backup, **kwargs)
            raise OSError(errno.EPERM, "cannot link")

        def interrupted(path: Path, mode: str = "r", *args, **kwargs):
            if mode == "xb":
                raise KeyboardInterrupt
            return open_(path, mode, *args, **kwargs)

        monkeypatch.setattr(os, "link", reported_after_the_fact)
        monkeypatch.setattr(Path, "open", interrupted)
        with _captured_warnings() as messages, pytest.raises(KeyboardInterrupt):
            _publish(targets)
        (backup,) = _hidden(tmp_path)
        assert (tmp_path / backup).samefile(targets[0])
        assert any(backup in m for m in messages)

    def test_a_leftover_that_cannot_be_read_is_still_named(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "result.loco.cXX.chr1.npy"
        leftover = tmp_path / ".result.loco.cXX.chr1.tmp.11.aaaaaaaa.npy"
        leftover.write_bytes(b"x")
        real_lstat = Path.lstat

        def unreadable(path: Path) -> os.stat_result:
            if path == leftover:
                raise PermissionError(errno.EACCES, "denied", str(path))
            return real_lstat(path)

        monkeypatch.setattr(Path, "lstat", unreadable)
        with _captured_warnings() as messages, OutputBatch() as batch:
            batch.stage(target).write_bytes(b"new")
        assert any(leftover.name in m for m in messages)

    def test_a_target_whose_backup_vanished_during_rollback_is_named(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        targets = _family(tmp_path, existing=True)[:2]
        replace = Path.replace

        def interrupted(source: Path, target: Path) -> Path:
            if not _is_staged(source):
                (first_backup,) = tmp_path.glob(f".{targets[0].name}.tmp.*")
                first_backup.unlink()
                raise KeyboardInterrupt
            result = replace(source, target)
            if target == targets[1]:
                raise KeyboardInterrupt
            return result

        monkeypatch.setattr(Path, "replace", interrupted)
        with _captured_warnings() as messages, pytest.raises(KeyboardInterrupt):
            _publish(targets)
        assert targets[0].read_text() == "new"
        assert any(str(targets[0]) in m for m in messages)

    def test_stages_left_by_an_interrupted_cleanup_are_named(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        targets = _family(tmp_path, existing=True)[:2]

        def interrupted(path: Path, missing_ok: bool = False) -> None:
            raise KeyboardInterrupt

        with _captured_warnings() as messages, pytest.raises(KeyboardInterrupt):
            with OutputBatch() as batch:
                for target in targets:
                    batch.stage(target).write_text("new")
                monkeypatch.setattr(Path, "unlink", interrupted)
                raise ValueError("body fails")
        stages = _hidden(tmp_path)
        assert len(stages) == 2
        assert all(any(name in m for m in messages) for name in stages)
