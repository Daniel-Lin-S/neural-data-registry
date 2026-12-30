from __future__ import annotations

import errno
import fcntl
import os
import re
import shutil
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from neural_data_registry.config import Settings, get_settings

EXECUTE_PERMISSION_BITS = stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
REFERENCE_DIRECTORY_PUBLIC_MODE = stat.S_IROTH | stat.S_IXOTH
REFERENCE_FILE_PUBLIC_MODE = stat.S_IROTH
ROOT_USER_ID = 0
IGNORED_ACL_ERROR_NUMBERS = {
    errno.ENODATA,
    errno.ENOTSUP,
    errno.EOPNOTSUPP,
}
MANAGED_DIRECTORY_MODE = 0o755
MANAGED_EXECUTABLE_FILE_MODE = 0o755
MANAGED_FILE_MODE = 0o644
POSIX_ACL_NAMES = (
    "system.posix_acl_access",
    "system.posix_acl_default",
)


class IngestionConflictError(RuntimeError):
    pass

def ensure_layout(config: Settings | None = None) -> None:
    """Initialize shared registry directories and single-volume storage.

    Extra volumes are prepared on demand so reads and lock acquisition
    remain independent of the current write volume.

    Parameters
    ----------
    config : Settings or None, optional
        Registry configuration.
    """
    config = config or get_settings()
    for path in (
        config.registry_dir,
        config.logs_dir,
        config.ingestion_lock_dir,
        config.health_cooldown_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)
    if not config.storage_roots and not config.storage_mount:
        ensure_write_layout(config)


def ensure_write_layout(config: Settings) -> None:
    """Prepare payload directories only on the selected storage volume.

    Parameters
    ----------
    config : Settings
        Registry settings shared by the intake and staging processes.

    Raises
    ------
    RuntimeError
        If the required mount is absent or a directory redirects writes.
    """
    if config.storage_mount and not Path(config.storage_mount).is_mount():
        raise RuntimeError(
            f"Required storage mount is unavailable: {config.storage_mount}"
        )
    for path in (
        config.datasets_dir,
        config.incoming_dir,
        config.quarantine_dir,
    ):
        if path.resolve() != path:
            raise RuntimeError(f"Refusing redirected storage path: {path}")
        path.mkdir(parents=True, exist_ok=True)


def _excluded_subfolder_set(
    excluded_subfolders: tuple[str, ...] | list[str],
) -> set[Path]:
    """Return validated dataset-relative subfolder paths."""
    excluded: set[Path] = set()
    for value in excluded_subfolders:
        candidate = Path(value)
        if (
            not value
            or candidate == Path(".")
            or candidate.is_absolute()
            or any(part in {"", ".", ".."} for part in value.split("/"))
        ):
            raise ValueError(
                "Excluded subfolders must be non-empty relative paths "
                f"without '.' or '..': {value!r}"
            )
        excluded.add(candidate)
    return excluded


def directory_size(
    path: Path,
    excluded_subfolders: tuple[str, ...] | list[str] = (),
) -> int:
    """Return logical file bytes below *path*, counting each inode once.

    ``Path.stat`` follows file symlinks, which lets a DataLad checkout count
    annexed content as payload. Tracking the resolved device/inode prevents
    that content from being counted again through both its working-tree link
    and its ``.git/annex/objects`` path. Dangling links are not payload.
    Excluded subfolder paths are relative to *path* and are not traversed.
    """
    excluded = _excluded_subfolder_set(excluded_subfolders)
    total = 0
    seen: set[tuple[int, int]] = set()

    def raise_walk_error(error: OSError) -> None:
        raise error

    for current_root, directory_names, file_names in os.walk(
        path,
        topdown=True,
        followlinks=False,
        onerror=raise_walk_error,
    ):
        current = Path(current_root)
        relative_root = current.relative_to(path)
        directory_names[:] = [
            name
            for name in directory_names
            if relative_root / name not in excluded
        ]
        for name in (*directory_names, *file_names):
            item = current / name
            try:
                item_stat = item.stat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(item_stat.st_mode):
                continue
            identity = (item_stat.st_dev, item_stat.st_ino)
            if identity in seen:
                continue
            seen.add(identity)
            total += item_stat.st_size
    return total


def _remove_posix_acls(path: Path) -> None:
    """Remove access rules that could override public-read-only modes."""
    for acl_name in POSIX_ACL_NAMES:
        try:
            os.removexattr(
                path,
                acl_name,
                follow_symlinks=False,
            )
        except OSError as exc:
            if exc.errno not in IGNORED_ACL_ERROR_NUMBERS:
                raise


def _normalize_managed_entry(
    path: Path,
    entry_mode: int,
    owner_uid: int | None,
    owner_gid: int | None,
) -> None:
    """Apply managed ownership and access to one filesystem entry."""
    if owner_uid is not None and owner_gid is not None:
        os.chown(
            path,
            owner_uid,
            owner_gid,
            follow_symlinks=False,
        )
    if stat.S_ISLNK(entry_mode):
        return
    _remove_posix_acls(path)
    if stat.S_ISDIR(entry_mode):
        mode = MANAGED_DIRECTORY_MODE
    elif entry_mode & EXECUTE_PERMISSION_BITS:
        mode = MANAGED_EXECUTABLE_FILE_MODE
    else:
        mode = MANAGED_FILE_MODE
    os.chmod(path, mode, follow_symlinks=False)


def _resolve_dataset_root(path: Path) -> Path:
    """Resolve one non-symbolic-link dataset directory.

    Parameters
    ----------
    path : pathlib.Path
        Dataset directory to resolve.

    Returns
    -------
    pathlib.Path
        Resolved dataset directory.

    Raises
    ------
    ValueError
        If the path is a symbolic link, cannot be resolved, or is not a
        directory.
    """
    requested_path = path.expanduser()
    if requested_path.is_symlink():
        raise ValueError(
            "Dataset root must not be a symbolic link: "
            f"{requested_path.absolute()}"
        )
    if not requested_path.exists():
        raise ValueError(
            f"Dataset root is not a directory: {requested_path.absolute()}"
        )
    try:
        root = requested_path.resolve(strict=True)
    except OSError as exc:
        raise ValueError(
            "Dataset root could not be resolved: "
            f"{requested_path.absolute()}"
        ) from exc
    if not root.is_dir():
        raise ValueError(f"Dataset root must be a directory: {root}")
    return root


def _iter_dataset_entries(
    path: Path,
    excluded_subfolders: tuple[str, ...] | list[str] = (),
) -> Iterator[tuple[Path, os.stat_result]]:
    """Yield dataset entries without following symbolic links."""
    excluded = _excluded_subfolder_set(excluded_subfolders)
    pending = [path]
    while pending:
        current = pending.pop()
        current_stat = current.lstat()
        yield current, current_stat
        with os.scandir(current) as entries:
            for entry in entries:
                entry_path = Path(entry.path)
                if entry_path.relative_to(path) in excluded:
                    continue
                entry_stat = entry.stat(follow_symlinks=False)
                if stat.S_ISDIR(entry_stat.st_mode):
                    pending.append(entry_path)
                else:
                    yield entry_path, entry_stat


def _reference_public_mode(entry_mode: int) -> int | None:
    """Return the mode that publishes one reference entry."""
    if stat.S_ISLNK(entry_mode):
        return None
    current_mode = stat.S_IMODE(entry_mode)
    if stat.S_ISDIR(entry_mode):
        return current_mode | REFERENCE_DIRECTORY_PUBLIC_MODE
    return current_mode | REFERENCE_FILE_PUBLIC_MODE


def _validate_reference_publication_access(
    root: Path,
    excluded_subfolders: tuple[str, ...] | list[str] = (),
) -> None:
    """Reject a reference whose public permissions cannot be changed."""
    effective_uid = os.geteuid()
    for entry_path, entry_stat in _iter_dataset_entries(
        root,
        excluded_subfolders,
    ):
        public_mode = _reference_public_mode(entry_stat.st_mode)
        if public_mode is None:
            continue
        if public_mode == stat.S_IMODE(entry_stat.st_mode):
            continue
        if effective_uid in (ROOT_USER_ID, entry_stat.st_uid):
            continue
        raise PermissionError(
            errno.EPERM,
            "Reference publication requires changing public permissions, "
            "but the effective user does not own this entry",
            str(entry_path),
        )


def normalize_reference_dataset_access(
    path: Path,
    excluded_subfolders: tuple[str, ...] | list[str] = (),
) -> None:
    """Publish a reference tree without changing ownership or existing rights.

    Directories gain missing other-read and other-execute permissions. Files
    gain missing other-read permission. Owner and group bits, POSIX ACLs, and
    symbolic links are preserved. Already-public external trees can register
    read-only without modification.

    Parameters
    ----------
    path : pathlib.Path
        Referenced dataset directory.
    excluded_subfolders : sequence of str, optional
        Dataset-relative directories to leave untouched.

    Raises
    ------
    ValueError
        If the dataset root is invalid.
    PermissionError
        If publication requires changing an entry not owned by the effective
        user.
    OSError
        If an entry cannot be inspected or its permissions cannot be updated.
    """
    root = _resolve_dataset_root(path)
    _validate_reference_publication_access(root, excluded_subfolders)
    for entry_path, entry_stat in _iter_dataset_entries(
        root,
        excluded_subfolders,
    ):
        public_mode = _reference_public_mode(entry_stat.st_mode)
        if public_mode is None:
            continue
        if public_mode == stat.S_IMODE(entry_stat.st_mode):
            continue
        os.chmod(entry_path, public_mode, follow_symlinks=False)


def normalize_managed_dataset_access(
    path: Path,
    *,
    owner_uid: int | None = None,
    owner_gid: int | None = None,
    progress_callback: Callable[[int, Path], None] | None = None,
) -> None:
    """Make one dataset tree publicly readable.

    The traversal is limited to path and never follows symbolic links.
    Directories become mode 0755. Regular and special files become mode 0644,
    except files that already have an executable bit become mode 0755.
    Extended and default POSIX ACLs are removed. Optional ownership is applied
    for managed storage without following links.

    Parameters
    ----------
    path : pathlib.Path
        Dataset directory to normalize.
    owner_uid : int or None, optional
        Service account UID, by default None.
    owner_gid : int or None, optional
        Service account GID, by default None.
    progress_callback : callable or None, optional
        Receives the normalized entry count and absolute entry path, by
        default None.

    Raises
    ------
    ValueError
        If ownership is incomplete or path is not a real directory.
    OSError
        If an entry cannot be inspected or updated.
    """
    if (owner_uid is None) != (owner_gid is None):
        raise ValueError(
            "Managed ownership requires both owner_uid and owner_gid"
        )
    root = _resolve_dataset_root(path)

    normalized_count = 0

    def report_progress(entry_path: Path) -> None:
        nonlocal normalized_count
        normalized_count += 1
        if progress_callback is not None:
            progress_callback(normalized_count, entry_path)

    for entry_path, entry_stat in _iter_dataset_entries(root):
        _normalize_managed_entry(
            entry_path,
            entry_stat.st_mode,
            owner_uid,
            owner_gid,
        )
        report_progress(entry_path)


def restore_dataset_ownership(
    path: Path,
    owner_uid: int,
    owner_gid: int,
) -> None:
    """Return a dataset tree to one Unix account without following links.

    Parameters
    ----------
    path : pathlib.Path
        Dataset directory whose ownership will be restored.
    owner_uid : int
        UID that will own every entry.
    owner_gid : int
        GID that will own every entry.

    Raises
    ------
    ValueError
        If the dataset root is invalid.
    OSError
        If an entry cannot be inspected or updated.

    Notes
    -----
    Existing modes are retained. Managed ingestion may have removed prior
    ACLs, so registrations created before access snapshots exist cannot
    recover those ACLs.
    """
    root = _resolve_dataset_root(path)
    for entry_path, _ in _iter_dataset_entries(root):
        os.chown(
            entry_path,
            owner_uid,
            owner_gid,
            follow_symlinks=False,
        )


def safe_component(value: str) -> str: return re.sub(r"[^a-zA-Z0-9._-]+", "-", value).strip(".-").lower() or "dataset"

@contextmanager
def ingestion_lock(key: str, config: Settings | None = None):
    config = config or get_settings()
    ensure_layout(config); path = config.ingestion_lock_dir / f"{safe_component(key)}.lock"
    try: os.mkdir(path)
    except FileExistsError as exc: raise IngestionConflictError(f"An ingestion for {key!r} is already running") from exc
    try: yield
    finally: shutil.rmtree(path, ignore_errors=True)


@contextmanager
def process_lock(key: str, config: Settings | None = None):
    """Try to hold a process-safe registry lock without blocking."""
    config = config or get_settings()
    ensure_layout(config)
    path = config.ingestion_lock_dir / f"{safe_component(key)}.process.lock"
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def dataset_destination(dataset_id: str, name: str, version: str, config: Settings | None = None) -> Path:
    """Build the managed storage path for a dataset without creating it."""
    config = config or get_settings()
    return config.datasets_dir / f"{safe_component(name)}-{safe_component(version)}-{dataset_id}"
def _copy_ignore_callback(
    source: Path,
    excluded: set[Path],
) -> Callable[[str, list[str]], set[str]]:
    """Build a copytree callback that prunes selected relative directories."""
    def ignore(current: str, names: list[str]) -> set[str]:
        relative = Path(current).relative_to(source)
        return {name for name in names if relative / name in excluded}

    return ignore


def copy_into_managed_storage(
    source: Path,
    destination: Path,
    excluded_subfolders: tuple[str, ...] | list[str] = (),
) -> None:
    """Copy a source directory into managed storage, preserving the source."""
    if destination.exists():
        raise IngestionConflictError(
            f"Managed destination already exists: {destination}"
        )
    if not source.is_dir():
        raise ValueError(f"Source must be an existing directory: {source}")
    excluded = _excluded_subfolder_set(excluded_subfolders)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        source,
        destination,
        ignore=_copy_ignore_callback(source, excluded),
    )


def move_into_managed_storage(
    source: Path,
    destination: Path,
    excluded_subfolders: tuple[str, ...] | list[str] = (),
) -> None:
    """Move selected source entries into managed storage."""
    if destination.exists():
        raise IngestionConflictError(
            f"Managed destination already exists: {destination}"
        )
    if not source.is_dir():
        raise ValueError(f"Source must be an existing directory: {source}")
    excluded = _excluded_subfolder_set(excluded_subfolders)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not excluded:
        shutil.move(str(source), str(destination))
        return
    destination.mkdir()
    visited_directories = []
    for current, directory_names, file_names in os.walk(source, topdown=True):
        current_path = Path(current)
        visited_directories.append(current_path)
        relative = current_path.relative_to(source)
        kept_directories = []
        for name in directory_names:
            relative_child = relative / name
            if relative_child in excluded:
                continue
            source_child = current_path / name
            target = destination / relative_child
            if source_child.is_symlink():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(source_child), str(target))
                continue
            target.mkdir(parents=True, exist_ok=True)
            kept_directories.append(name)
        directory_names[:] = kept_directories
        for name in file_names:
            relative_file = relative / name
            if relative_file in excluded:
                continue
            target = destination / relative_file
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(current_path / name), str(target))
    for current_path in reversed(visited_directories):
        if current_path == source:
            continue
        try:
            current_path.rmdir()
        except OSError:
            pass
    try:
        source.rmdir()
    except OSError:
        pass
