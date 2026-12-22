"""Path checks shared by benchmark reports and reference exports."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence
from unicodedata import normalize


def resolve_path(path: Path, *, parents: set[Path], entries: set[Path] | None = None) -> Path:
    """Record the directory entries used to reach a path, including intermediate symlinks."""
    following: set[Path] = set()

    def resolve_parts(directory: Path, parts: tuple[str, ...]) -> Path:
        for part in parts:
            parents.add(directory)
            if part == "..":
                directory = directory.parent
                continue
            candidate = directory / part
            if entries is not None:
                entries.add(candidate)
            if not candidate.is_symlink():
                directory = candidate
                continue
            if candidate in following:
                raise ValueError(f"symlink loop in path: {path}")
            following.add(candidate)
            target = directory / candidate.readlink()
            directory = resolve_parts(Path(target.anchor), target.parts[1:])
            following.remove(candidate)
        return directory

    # Record directories traversed inside symlink targets as well as the final
    # ancestors. Cleanup of one of those directories can break another output.
    absolute = path.absolute()
    resolved = resolve_parts(Path(absolute.anchor), absolute.parts[1:])
    return resolved


def future_entries_alias(entry: Path, destination: Path) -> bool:
    # Mirror the missing suffixes on the destination filesystem. The existing
    # directories can have different spellings or be reached through symlinks.
    def split_missing(path: Path) -> tuple[Path, Path]:
        directory = path.parent
        while not directory.is_dir():
            directory = directory.parent
        return directory, path.relative_to(directory)

    entry_base, entry_suffix = split_missing(entry)
    dest_base, dest_suffix = split_missing(destination)
    if len(entry_suffix.parts) != len(dest_suffix.parts) or not entry_base.samefile(dest_base):
        return False
    with TemporaryDirectory(prefix=".publication-", dir=dest_base) as probe:
        (Path(probe) / entry_suffix).mkdir(parents=True)
        return (Path(probe) / dest_suffix).is_dir()


def check_publication(outputs: Sequence[Path], source: Path, description: str, *,
                      operation: str, include_missing: bool = False) -> None:
    """Reject a rename that would replace an entry needed to access the source."""
    if not outputs:
        return
    entries: set[Path] = set()
    resolve_path(source, parents=set(), entries=entries)
    # Only matching entry names need a filesystem lookup. Keep every occurrence
    # along the link chain, including the same name in different directories.
    by_name: dict[str, list[Path]] = {}
    for entry in entries:
        by_name.setdefault(normalize("NFD", entry.name).casefold(), []).append(entry)
    for output in outputs:
        matches = by_name.get(normalize("NFD", output.name).casefold())
        if not matches:
            continue
        # Atomic publication replaces the final entry itself, including a symlink.
        destination = output.parent.resolve() / output.name
        for entry in matches:
            try:
                if entry.parent != destination.parent and not entry.parent.samefile(destination.parent):
                    continue
                if entry.name != destination.name:
                    entry_info, destination_info = entry.lstat(), destination.lstat()
                    if (entry_info.st_dev, entry_info.st_ino) != (destination_info.st_dev, destination_info.st_ino):
                        continue
                    names = {path.name for path in destination.parent.iterdir()}
                    if entry.name in names and destination.name in names:
                        continue  # Distinct hard links on a case-sensitive filesystem.
            except FileNotFoundError:
                if not include_missing or not future_entries_alias(entry, destination):
                    continue
            raise ValueError(f"{operation} would replace {description}: {output}")
