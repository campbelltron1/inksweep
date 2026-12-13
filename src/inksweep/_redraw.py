"""Keep previous ensemble files intact while decoding maps and publishing a redraw."""
import os
import shutil
import stat
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import mkdtemp


def _backup(target: Path, previous: Path) -> Path | None:
    try:
        mode = target.lstat().st_mode
    except FileNotFoundError:
        return None
    backup = previous / target.name
    if stat.S_ISLNK(mode):
        backup.symlink_to(target.readlink())
    elif stat.S_ISREG(mode):
        # Replacing a name leaves the old inode intact. Avoid copying large TIFFs.
        try:
            backup.hardlink_to(target)
        except OSError:
            shutil.copy2(target, backup)
    else:
        raise OSError(f"Cannot replace non-file output: {target}")
    return backup


def _input_version(path: Path) -> tuple[int, int, int, int, int] | None:
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _file_id(path: Path) -> tuple[int, int] | None:
    # Backing up a hard link can change ctime without changing the linked file.
    version = _input_version(path)
    return version[:2] if version is not None else None


def _publish(out: Path, roots: dict[str, Path], retained: set[Path], readers: list[Path]) -> None:
    # A reader TIFF may point into the output tree even when its directory is separate.
    links = {}
    for directory in readers:
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_symlink() and entry.name.lower().endswith(".tif"):
                    path = Path(entry.path)
                    links[path] = _file_id(path)

    # Finish every backup before changing the first live directory entry.
    pending = []
    for subdir, root in roots.items():
        previous = root / "previous"
        previous.mkdir()
        for path in (root / subdir).iterdir():
            target = out / subdir / path.name
            if path.is_dir() or target.is_dir():
                raise IsADirectoryError(str(target))
            pending.append((path, target, _backup(target, previous)))

    created = []
    attempted = []
    try:
        for subdir in roots:
            target_dir = out / subdir
            # A blind-only depth can need both ensemble/ and ensemble/blind/.
            missing = []
            for parent in (target_dir, *target_dir.parents):
                if parent.is_dir():
                    break
                missing.append(parent)
            for directory in reversed(missing):
                directory.mkdir()
                created.append(directory)
        for path, target, backup in sorted(pending, key=lambda item: item[1].name == "stats.json"):
            attempted.append((path, target, backup, path.lstat()))
            path.replace(target)

        # Check actual lookups while the backups are still available. This catches
        # link chains and dangling links that began resolving during publication.
        for source, original in links.items():
            if _file_id(source) != original:
                raise ValueError(f"redraw outputs overlap a linked reader map: {source}")
    except (OSError, KeyboardInterrupt, ValueError) as error:
        for path, target, backup, staged in reversed(attempted):
            try:
                # An interrupt can arrive on either side of the rename. Only
                # undo our own replacement, never a later writer's file.
                try:
                    path.lstat()
                except FileNotFoundError:
                    pass
                else:
                    continue
                if not os.path.samestat(target.lstat(), staged):
                    raise OSError("destination changed after publication")
                if backup is None:
                    target.unlink()
                else:
                    backup.replace(target)
            except (OSError, KeyboardInterrupt) as failure:
                if backup is None:
                    error.add_note(f"Could not remove {target}: {failure}")
                else:
                    retained.add(backup.parent.parent)
                    error.add_note(f"Could not restore {target} from {backup}: {failure}")
        for directory in reversed(created):
            try:
                directory.rmdir()
            except OSError as failure:
                error.add_note(f"Could not remove {directory}: {failure}")
        raise


@contextmanager
def staged_outputs(out: Path, readers: list[Path], inputs: list[Path]) -> Iterator[Callable[[str], Path]]:
    """Yield a temporary root per output directory, then publish with stats.json last."""
    with ExitStack() as stack:
        roots: dict[str, Path] = {}
        retained: set[Path] = set()

        def cleanup(root: Path) -> None:
            if root not in retained:
                shutil.rmtree(root)

        def stage(subdir: str) -> Path:
            if subdir not in roots:
                # Even blind/ may be a separate mount. Don't create missing
                # output directories until all maps have been processed.
                parent = out / subdir
                while not parent.is_dir():
                    if parent.exists() or parent.is_symlink() or parent == parent.parent:
                        raise NotADirectoryError(str(parent))
                    parent = parent.parent
                root = Path(mkdtemp(prefix=".redraw-", dir=parent))
                stack.callback(cleanup, root)
                roots[subdir] = root
            return roots[subdir]

        # Statistics and output can read the same map in separate passes.
        before = {path: _input_version(path) for path in inputs}
        yield stage
        for path, version in before.items():
            if _input_version(path) != version:
                raise ValueError(f"{path}: reader input changed during redraw. Retry after writes finish")
        _publish(out, roots, retained, readers)
