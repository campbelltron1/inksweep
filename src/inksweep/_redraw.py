"""Keep previous ensemble files intact while decoding maps and encoding a redraw."""
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def staged_outputs(out: Path) -> Iterator[Callable[[str], Path]]:
    """Yield a temporary root per output directory, then publish with stats.json last."""
    with ExitStack() as stack:
        roots: dict[str, Path] = {}

        def stage(subdir: str) -> Path:
            if subdir not in roots:
                # Even blind/ may be a separate mount. Don't create missing
                # output directories until all maps have been processed.
                parent = out / subdir
                while not parent.is_dir():
                    if parent.exists() or parent.is_symlink() or parent == parent.parent:
                        raise NotADirectoryError(str(parent))
                    parent = parent.parent
                tmp = TemporaryDirectory(prefix=".redraw-", dir=parent)
                roots[subdir] = Path(stack.enter_context(tmp))
            return roots[subdir]

        yield stage

        pending = []
        for subdir, root in roots.items():
            for path in (root / subdir).iterdir():
                target = out / subdir / path.name
                if path.is_dir() or target.is_dir():
                    raise IsADirectoryError(str(target))
                pending.append((path, target))
        for subdir in roots:
            (out / subdir).mkdir(parents=True, exist_ok=True)
        for path, target in sorted(pending, key=lambda pair: pair[1].name == "stats.json"):
            path.replace(target)
