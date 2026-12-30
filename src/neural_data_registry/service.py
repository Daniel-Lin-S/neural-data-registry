from __future__ import annotations
from contextlib import contextmanager
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from typing import Sequence
import json, re
import warnings
from pathlib import Path
from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session, selectinload
from urllib.parse import parse_qs, urlparse
from neural_data_registry.config import Settings, get_settings
from neural_data_registry.db.models import Dataset, DatasetAlias, IngestionJob
from neural_data_registry.db.session import create_database, get_session_factory
from neural_data_registry.enums import DatasetStatus, JobStatus, Modality, Provider, StorageMode, normalize_modalities
from neural_data_registry.provider import (
    check_download_connectivity as provider_connectivity_check,
    download_from_url,
    provider_for_url,
)
from neural_data_registry.storage import (
    copy_into_managed_storage,
    dataset_destination,
    directory_size,
    ensure_layout,
    ensure_write_layout,
    ingestion_lock,
    move_into_managed_storage,
    normalize_managed_dataset_access,
    normalize_reference_dataset_access,
    restore_dataset_ownership,
    safe_component,
)


CANONICAL_NAME_ALIAS_KIND = "name"
USER_NAME_ALIAS_KIND = "name_alias"
NAME_ALIAS_KINDS = (CANONICAL_NAME_ALIAS_KIND, USER_NAME_ALIAS_KIND)
URL_ALIAS_KIND = "url"
PATH_ALIAS_KIND = "path"

UNKNOWN_SIZE_BYTES = 0
_SIZE_NOT_MEASURED = object()
DANDI_VERSION_PATTERN = re.compile(
    r"/(?:dandi\.[0-9]+|dandiset/[0-9]+|versions)/"
    r"([0-9]+(?:\.[0-9]+)+)(?=/|$)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LocalIngestionRequest:
    """Normalized metadata for one local ingestion request."""

    source: Path
    name: str
    provider: Provider
    source_reference: str
    version: str
    modalities: tuple[str, ...]
    storage_mode: StorageMode
    has_remote_url: bool
    name_aliases: tuple[str, ...]
    excluded_subfolders: tuple[str, ...] = ()


def _remote_url_identity(url: str | None) -> tuple[str, str, int | None, str] | None:
    """Return the segment-bound identity for a remote dataset URL."""
    if not url:
        return None
    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if not scheme or not host or scheme == "file":
        return None
    if (scheme, port) in (("http", 80), ("https", 443)):
        port = None
    segments = [segment for segment in parsed.path.split("/") if segment]
    if not segments:
        return None
    return scheme, host, port, segments[0]


def _urls_match_dataset(url: str | None, candidate: str | None) -> bool:
    """Return whether two URL spellings identify the same dataset segment."""
    if url == candidate:
        return True
    identity = _remote_url_identity(url)
    candidate_identity = _remote_url_identity(candidate)
    return identity is not None and identity == candidate_identity


def _matches_url_identifier(item: Dataset, url: str) -> bool:
    """Match canonical remote URLs and URL aliases, but exact local paths."""
    if _urls_match_dataset(url, item.source_url):
        return True
    return any(
        (alias.kind == "url" and _urls_match_dataset(url, alias.value))
        or (alias.kind == "path" and alias.value == url)
        for alias in item.aliases
    )


def _append_ingestion_log(path: Path, message: str) -> None:
    """Append one timestamped ingestion event to a persistent workspace log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    with path.open("a", encoding="utf-8") as stream:
        stream.write(f"{timestamp} {message}\n")



def session(config: Settings | None = None) -> Session:
    """Open a session for the configured SQL database.

    Parameters
    ----------
    config : Settings or None, optional
        Registry configuration.

    Returns
    -------
    sqlalchemy.orm.Session
        Caller-owned database session.
    """
    config = config or get_settings()
    create_database(config)
    return get_session_factory(config.resolved_database_url)()
def find_datasets(db: Session, query: str | None = None, url: str | None = None, modality: str | None = None, provider: str | None = None, *, show_all: bool = False) -> list[Dataset]:
    """Return registered datasets matching the supplied filters."""
    stmt = select(Dataset).options(selectinload(Dataset.aliases)).order_by(Dataset.created_at.desc())
    if not show_all:
        stmt = stmt.where(
            Dataset.status.notin_(
                (
                    DatasetStatus.MISSING,
                    DatasetStatus.BROKEN,
                    DatasetStatus.UNREGISTERED,
                )
            )
        )
    if query:
        needle = f"%{query}%"
        stmt = stmt.outerjoin(DatasetAlias).where(
            or_(
                Dataset.name.ilike(needle),
                and_(DatasetAlias.kind.in_(NAME_ALIAS_KINDS), DatasetAlias.value.ilike(needle)),
            )
        )
    if modality:
        stmt = stmt.where(Dataset.modalities.ilike(f"%{modality}%"))
    if provider:
        provider_value = Provider(provider).name if isinstance(provider, str) else provider
        stmt = stmt.where(Dataset.provider == provider_value)
    items = list(db.scalars(stmt.distinct()))
    return [item for item in items if _matches_url_identifier(item, url)] if url else items


def resolve_dataset(db: Session, identifier: str | None = None, *, name: str | None = None, url: str | None = None) -> Dataset | None:
    """Resolve one dataset by its unique ID, canonical name, alias, or source URL."""
    values = [value for value in (identifier, name, url) if value]
    if len(values) != 1:
        raise ValueError("Provide exactly one dataset id, name, or URL")
    value = values[0]
    url_lookup = url or (identifier if identifier and _remote_url_identity(identifier) else None)
    if url_lookup:
        matches = find_datasets(db, url=url_lookup, show_all=True)
    elif identifier:
        conditions = [
            Dataset.id == value,
            func.lower(Dataset.name) == value.casefold(),
            Dataset.source_url == value,
            and_(DatasetAlias.kind.in_(NAME_ALIAS_KINDS), func.lower(DatasetAlias.value) == value.casefold()),
            and_(DatasetAlias.kind.in_(("url", "path")), DatasetAlias.value == value),
        ]
    elif name:
        conditions = [
            func.lower(Dataset.name) == value.casefold(),
            and_(DatasetAlias.kind.in_(NAME_ALIAS_KINDS), func.lower(DatasetAlias.value) == value.casefold()),
        ]
    else:
        conditions = [
            Dataset.id == value,
            func.lower(Dataset.name) == value.casefold(),
            Dataset.source_url == value,
            and_(DatasetAlias.kind.in_(NAME_ALIAS_KINDS), func.lower(DatasetAlias.value) == value.casefold()),
            and_(DatasetAlias.kind.in_(("url", "path")), DatasetAlias.value == value),
        ]
    if not url_lookup:
        stmt = (
            select(Dataset)
            .options(selectinload(Dataset.aliases))
            .outerjoin(DatasetAlias)
            .where(or_(*conditions))
            .distinct()
        )
        matches = list(db.scalars(stmt))
    if len(matches) > 1:
        raise ValueError(f"Dataset identifier is ambiguous: {value}")
    return matches[0] if matches else None


class DatasetConflictError(RuntimeError):
    """Raised when a dataset name or source identity is already registered."""


class DatasetNotFoundError(LookupError):
    """Raised when an operation targets an unregistered dataset ID."""




def _raise_dataset_conflict(existing: Dataset, identity: str) -> None:
    raise DatasetConflictError(
        f"Ingestion rejected: dataset {identity} is already registered as "
        f"{existing.id} ({existing.name} {existing.version}). "
        f"Existing storage path: {existing.storage_path}"
    )


def _normalize_name_aliases(
    aliases: Sequence[str], canonical_name: str | None = None
) -> list[str]:
    """Normalize user-provided aliases while retaining their display spelling."""
    normalized: list[str] = []
    seen: set[str] = set()
    canonical = canonical_name.casefold() if canonical_name else None
    for raw_alias in aliases:
        alias = raw_alias.strip()
        if not alias:
            raise ValueError("Dataset aliases must be non-empty")
        key = alias.casefold()
        if key == canonical or key in seen:
            continue
        seen.add(key)
        normalized.append(alias)
    return normalized


def _name_alias_owner(db: Session, alias: str) -> Dataset | None:
    """Return a dataset owning an identity which a user name alias cannot reuse."""
    return db.scalar(
        select(Dataset)
        .outerjoin(DatasetAlias)
        .where(
            or_(
                Dataset.id == alias,
                func.lower(Dataset.name) == alias.casefold(),
                Dataset.source_url == alias,
                and_(
                    DatasetAlias.kind.in_(NAME_ALIAS_KINDS),
                    func.lower(DatasetAlias.value) == alias.casefold(),
                ),
                and_(
                    DatasetAlias.kind.in_(("url", "path")),
                    DatasetAlias.value == alias,
                ),
            )
        )
        .order_by(Dataset.created_at.desc())
    )


def _raise_if_name_aliases_conflict(
    db: Session, aliases: Sequence[str], *, dataset_id: str | None = None
) -> None:
    for alias in aliases:
        owner = _name_alias_owner(db, alias)
        if owner is not None and owner.id != dataset_id:
            _raise_dataset_conflict(owner, f"name alias {alias!r}")


def _raise_if_dataset_identity_conflicts(
    db: Session,
    name: str,
    source_reference: str | None,
    name_aliases: Sequence[str] = (),
) -> None:
    """Reject registered identities before dataset processing."""
    conditions = [
        func.lower(Dataset.name) == name.casefold(),
        and_(
            DatasetAlias.kind.in_(NAME_ALIAS_KINDS),
            func.lower(DatasetAlias.value) == name.casefold(),
        ),
    ]
    if source_reference is not None:
        conditions.extend(
            [
                Dataset.source_url == source_reference,
                and_(
                    DatasetAlias.kind.in_(("url", "path")),
                    DatasetAlias.value == source_reference,
                ),
            ]
        )
    existing = db.scalar(
        select(Dataset)
        .outerjoin(DatasetAlias)
        .where(or_(*conditions))
        .order_by(Dataset.created_at.desc())
    )
    if existing is None:
        _raise_if_name_aliases_conflict(db, name_aliases)
        return
    name_match = existing.name.casefold() == name.casefold() or db.scalar(
        select(DatasetAlias.id).where(
            DatasetAlias.dataset_id == existing.id,
            DatasetAlias.kind.in_(NAME_ALIAS_KINDS),
            func.lower(DatasetAlias.value) == name.casefold(),
        )
    ) is not None
    _raise_dataset_conflict(existing, "name" if name_match else "source URL/path")


def add_name_aliases(
    identifier: str, aliases: Sequence[str], config: Settings | None = None
) -> Dataset:
    """Append searchable aliases without replacing registered metadata."""
    config = config or get_settings()
    requested_aliases = _normalize_name_aliases(aliases)
    if not requested_aliases:
        raise ValueError("Provide at least one non-empty dataset alias")
    with ingestion_lock("registry-intake", config):
        create_database(config)
        db = get_session_factory(config.resolved_database_url)()
        try:
            item = resolve_dataset(db, identifier)
            if item is None:
                raise ValueError("No dataset matched the supplied ID, name, alias, or URL")
            aliases_to_add = _normalize_name_aliases(requested_aliases, item.name)
            _raise_if_name_aliases_conflict(db, aliases_to_add, dataset_id=item.id)
            existing_aliases = {
                row.value.casefold()
                for row in item.aliases
                if row.kind == USER_NAME_ALIAS_KIND
            }
            for alias in aliases_to_add:
                if alias.casefold() not in existing_aliases:
                    item.aliases.append(
                        DatasetAlias(kind=USER_NAME_ALIAS_KIND, value=alias)
                    )
            db.commit()
            db.refresh(item)
            list(item.aliases)
            return item
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()


def _has_remote_source_url(item: Dataset) -> bool:
    """Return whether the dataset already has a canonical remote URL."""
    return bool(
        item.source_url
        and urlparse(item.source_url).scheme not in ("", "file")
    )


def _raise_if_source_reference_conflicts(
    db: Session, source_reference: str, *, dataset_id: str
) -> None:
    """Reject a source URL/path already reserved by another dataset."""
    existing = db.scalar(
        select(Dataset)
        .outerjoin(DatasetAlias)
        .where(
            Dataset.id != dataset_id,
            or_(
                Dataset.source_url == source_reference,
                and_(
                    DatasetAlias.kind.in_(("url", "path")),
                    DatasetAlias.value == source_reference,
                ),
            ),
        )
        .order_by(Dataset.created_at.desc())
    )
    if existing is not None:
        _raise_dataset_conflict(existing, "source URL/path")


def _replace_scalar_metadata(
    item: Dataset,
    field: str,
    value: str | Provider,
    *,
    missing: bool,
    force_replace: bool,
) -> None:
    """Fill one scalar value, requiring force before replacing it."""
    current = getattr(item, field)
    if current == value:
        return
    if not missing and not force_replace:
        display_current = current.value if isinstance(current, Enum) else current
        raise ValueError(
            f"Dataset {field.replace('_', ' ')} is already set to "
            f"{display_current!r}; use --force-replace to change it"
        )
    setattr(item, field, value)


def update_dataset_metadata(
    identifier: str,
    *,
    url: str | None = None,
    provider: Provider | str | None = None,
    version: str | None = None,
    modalities: Sequence[str | Modality] = (),
    replace_modalities: bool = False,
    aliases: Sequence[str] = (),
    force_replace: bool = False,
    config: Settings | None = None,
) -> Dataset:
    """Update registered metadata without changing files or identity.

    URLs can be added only to datasets without a canonical remote URL. Provider
    and version may replace non-missing values only with ``force_replace``.
    Modalities append unless ``replace_modalities`` explicitly replaces
    the full nonempty list. Aliases are append-only.
    """
    if not any((
        url is not None, provider is not None, version is not None,
        modalities, aliases, replace_modalities,
    )):
        raise ValueError("Provide at least one metadata field to update")
    config = config or get_settings()
    normalized_aliases = _normalize_name_aliases(aliases)
    normalized_modalities = normalize_modalities(modalities)
    if replace_modalities and not normalized_modalities:
        raise ValueError(
            "At least one modality is required when replacing modalities"
        )
    normalized_url = url.strip() if url is not None else None
    if normalized_url == "":
        raise ValueError("Source URL cannot be blank")
    normalized_version = version.strip() if version is not None else None
    if normalized_version == "":
        raise ValueError("Version cannot be blank")
    requested_provider = Provider(provider) if provider is not None else None
    detected_provider = provider_for_url(normalized_url) if normalized_url else None
    if (
        requested_provider is not None
        and detected_provider is not None
        and requested_provider is not detected_provider
    ):
        raise ValueError(
            "Provider conflicts with the supplied URL; source URLs determine provider"
        )

    with ingestion_lock("registry-intake", config):
        ensure_layout(config)
        create_database(config)
        db = get_session_factory(config.resolved_database_url)()
        try:
            item = resolve_dataset(db, identifier)
            if item is None:
                raise DatasetNotFoundError(
                    f"No dataset matched the supplied ID, name, alias, or URL: {identifier}"
                )

            if normalized_url is not None:
                if _has_remote_source_url(item) and item.source_url != normalized_url:
                    raise ValueError(
                        "Dataset source URL is already set and cannot be replaced"
                    )
                if item.source_url != normalized_url:
                    _raise_if_source_reference_conflicts(
                        db, normalized_url, dataset_id=item.id
                    )
                    item.source_url = normalized_url
                    if not any(
                        alias.kind == "url" and alias.value == normalized_url
                        for alias in item.aliases
                    ):
                        item.aliases.append(
                            DatasetAlias(kind="url", value=normalized_url)
                        )

            effective_provider = detected_provider or requested_provider
            if effective_provider is not None:
                _replace_scalar_metadata(
                    item,
                    "provider",
                    effective_provider,
                    missing=item.provider is Provider.OTHER,
                    force_replace=force_replace,
                )
            if normalized_version is not None:
                _replace_scalar_metadata(
                    item,
                    "version",
                    normalized_version,
                    missing=item.version == "unknown",
                    force_replace=force_replace,
                )

            current_modalities = set()
            if not replace_modalities:
                current_modalities = set(
                    filter(None, item.modalities.split(","))
                )
            current_modalities.update(normalized_modalities)
            item.modalities = ",".join(sorted(current_modalities))
            aliases_to_add = _normalize_name_aliases(normalized_aliases, item.name)
            _raise_if_name_aliases_conflict(db, aliases_to_add, dataset_id=item.id)
            existing_aliases = {
                alias.value.casefold()
                for alias in item.aliases
                if alias.kind == USER_NAME_ALIAS_KIND
            }
            for alias in aliases_to_add:
                if alias.casefold() not in existing_aliases:
                    item.aliases.append(DatasetAlias(kind=USER_NAME_ALIAS_KIND, value=alias))

            db.commit()
            db.refresh(item)
            list(item.aliases)
            (config.registry_dir / f"{item.id}.json").write_text(
                json.dumps(dataset_dict(item), indent=2), encoding="utf-8"
            )
            return item
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()



def _figshare_identity(value: str | None) -> str | None:
    """Return the article identity shared by Figshare landing and API URLs."""
    if not value:
        return None
    parsed = urlparse(value)
    host = parsed.hostname or ""
    if not (host == "figshare.com" or host.endswith(".figshare.com")):
        return None
    match = re.fullmatch(
        r"/(?:v2/)?articles/(?:[A-Za-z_]+/[^/]+/)?"
        r"([0-9]+)(?:/(?:versions/)?[0-9]+)?/?",
        parsed.path,
    )
    return str(int(match[1])) if match else None


@contextmanager
def external_download_intake(
    name: str,
    url: str,
    destination: Path,
    config: Settings,
) -> Iterator[None]:
    """Guard a standalone transfer using the registry's shared preflight.

    Parameters
    ----------
    name : str
        Canonical dataset name, normally the destination basename.
    url : str
        Canonical source URL or public Figshare article ID.
    destination : pathlib.Path
        Absolute output directory, also checked as a registered identity.
    config : Settings
        Registry database and lock configuration.

    Yields
    ------
    None
        The caller may perform network and file work while holding the
        registry intake lock. No dataset or ingestion job is registered.
    """
    if not name.strip() or not destination.is_absolute():
        raise ValueError("Expected a dataset name and absolute destination.")
    if url.isascii() and url.isdigit():
        url = f"https://api.figshare.com/v2/articles/{int(url)}"
    references = (url, str(destination.resolve()))
    for reference in references:
        _preflight_dataset_identity(name, reference, config)
    with ingestion_lock("registry-intake", config):
        for reference in references:
            _preflight_dataset_identity(name, reference, config)
        yield


def _preflight_dataset_identity(
    name: str,
    source_reference: str | None,
    config: Settings,
    name_aliases: Sequence[str] = (),
) -> None:
    """Check registry identity before provider, workspace, or dataset-file work."""
    create_database(config)
    db = get_session_factory(config.resolved_database_url)()
    try:
        _raise_if_dataset_identity_conflicts(
            db, name, source_reference, name_aliases
        )
        figshare_id = _figshare_identity(source_reference)
        if figshare_id is not None or (
            source_reference and source_reference.startswith("/")
        ):
            for item in db.scalars(
                select(Dataset).options(selectinload(Dataset.aliases))
            ):
                references = [item.source_url] + [
                    alias.value for alias in item.aliases
                    if alias.kind in (URL_ALIAS_KIND, PATH_ALIAS_KIND)
                ]
                if figshare_id is not None and any(
                    _figshare_identity(value) == figshare_id
                    for value in references
                ):
                    _raise_dataset_conflict(item, "Figshare article")
                if figshare_id is None and item.storage_path and (
                    Path(item.storage_path).resolve()
                    == Path(source_reference).resolve()
                ):
                    _raise_dataset_conflict(item, "storage path")
    finally:
        db.close()



def prepare_local_ingestion_request(
    source: Path,
    name: str,
    provider: Provider,
    url: str | None,
    version: str | None,
    modalities: Sequence[str | Modality],
    storage_mode: StorageMode,
    name_aliases: Sequence[str],
    excluded_subfolders: Sequence[str] = (),
) -> LocalIngestionRequest:
    """Normalize a local ingestion request without reading dataset contents."""
    normalized_name = name.strip()
    if not normalized_name:
        raise ValueError("A non-empty dataset name is required")
    normalized_aliases = tuple(
        _normalize_name_aliases(name_aliases, normalized_name)
    )
    resolved_source = source.expanduser().resolve()
    has_remote_url = url is not None
    if url:
        provider = provider_for_url(url)
        if version is None:
            version = infer_url_version(url)
    normalized_version = version or "unknown"
    source_reference = url or resolved_source.as_uri()
    return LocalIngestionRequest(
        source=resolved_source,
        name=normalized_name,
        provider=provider,
        source_reference=source_reference,
        version=normalized_version,
        modalities=tuple(normalize_modalities(modalities)),
        storage_mode=StorageMode(storage_mode),
        has_remote_url=has_remote_url,
        name_aliases=normalized_aliases,
        excluded_subfolders=tuple(excluded_subfolders),
    )


def preflight_local_ingestion_request(
    request: LocalIngestionRequest,
    config: Settings,
) -> None:
    """Reject a duplicate normalized local ingestion request."""
    _preflight_dataset_identity(
        request.name,
        request.source_reference,
        config,
        request.name_aliases,
    )


def _ingest_local_locked(
    request: LocalIngestionRequest,
    config: Settings,
    *,
    prepared_source: Path | None = None,
    source_prevalidated: bool = False,
    prepared_access_normalized: bool = False,
    size_bytes: int | None | object = _SIZE_NOT_MEASURED,
) -> Dataset:
    """Ingest a normalized request while the intake lock is held."""
    ensure_layout(config)
    create_database(config)
    db = get_session_factory(config.resolved_database_url)()
    managed_path: Path | None = None
    database_committed = False
    try:
        _raise_if_dataset_identity_conflicts(
            db,
            request.name,
            request.source_reference,
            request.name_aliases,
        )
        if prepared_source is not None and not prepared_source.is_dir():
            raise ValueError(
                "Prepared source is not an existing directory: "
                f"{prepared_source}"
            )
        if prepared_access_normalized and prepared_source is None:
            raise ValueError(
                "Prepared access can be normalized only when a prepared "
                "source is supplied"
            )
        if (
            prepared_source is None
            and not source_prevalidated
            and not request.source.is_dir()
        ):
            raise ValueError(
                f"Local source is not a directory: {request.source}"
            )
        if request.storage_mode is not StorageMode.REFERENCE:
            ensure_write_layout(config)
        item = Dataset(
            name=request.name,
            provider=request.provider,
            source_url=request.source_reference,
            version=request.version,
            modalities=",".join(request.modalities),
            storage_mode=request.storage_mode,
            status=DatasetStatus.INGESTING,
        )
        db.add(item)
        db.flush()
        job = IngestionJob(
            dataset_id=item.id,
            mode="local",
            status=JobStatus.RUNNING,
        )
        db.add(job)
        item.aliases.extend(
            [
                DatasetAlias(
                    kind="url" if request.has_remote_url else "path",
                    value=request.source_reference,
                ),
                DatasetAlias(
                    kind=CANONICAL_NAME_ALIAS_KIND,
                    value=request.name,
                ),
                *[
                    DatasetAlias(kind=USER_NAME_ALIAS_KIND, value=alias)
                    for alias in request.name_aliases
                ],
            ]
        )
        if request.storage_mode is StorageMode.REFERENCE:
            if prepared_source is not None:
                raise ValueError(
                    "Reference ingestion does not accept a prepared source"
                )
            managed_path = request.source
        else:
            managed_path = dataset_destination(
                item.id,
                request.name,
                request.version,
                config,
            )
            if prepared_source is not None:
                move_into_managed_storage(prepared_source, managed_path)
            elif request.storage_mode is StorageMode.MOVE:
                move_into_managed_storage(
                    request.source,
                    managed_path,
                    request.excluded_subfolders,
                )
            elif request.storage_mode is StorageMode.COPY:
                copy_into_managed_storage(
                    request.source,
                    managed_path,
                    request.excluded_subfolders,
                )
            else:
                raise ValueError(
                    f"Unsupported storage mode: {request.storage_mode}"
                )
            if not prepared_access_normalized:
                normalize_managed_dataset_access(managed_path)
        item.storage_path = str(managed_path)
        if size_bytes is _SIZE_NOT_MEASURED:
            if request.excluded_subfolders:
                item.size_bytes = directory_size(
                    managed_path,
                    request.excluded_subfolders,
                )
            else:
                item.size_bytes = directory_size(managed_path)
            item.size_bytes_known = True
        elif size_bytes is None:
            item.size_bytes = UNKNOWN_SIZE_BYTES
            item.size_bytes_known = False
        else:
            measured_size = int(size_bytes)
            if measured_size < 0:
                raise ValueError(
                    f"Dataset size must be non-negative, got {measured_size}"
                )
            item.size_bytes = measured_size
            item.size_bytes_known = True
        item.status = DatasetStatus.AVAILABLE
        job.status = JobStatus.SUCCEEDED
        db.commit()
        database_committed = True
        db.refresh(item)
        manifest_path = config.registry_dir / f"{item.id}.json"
        manifest_path.write_text(
            json.dumps(dataset_dict(item), indent=2),
            encoding="utf-8",
        )
        return item
    except Exception as exc:
        db.rollback()
        if (
            prepared_source is not None
            and managed_path is not None
            and not database_committed
            and managed_path.exists()
            and not prepared_source.exists()
        ):
            try:
                move_into_managed_storage(managed_path, prepared_source)
            except Exception as restore_exc:
                raise RuntimeError(
                    "Registry update failed before commit and prepared data "
                    f"could not be restored to {prepared_source}; data remains "
                    f"at {managed_path}: {restore_exc}"
                ) from exc
        raise
    finally:
        db.close()


def commit_local_ingestion_request(
    request: LocalIngestionRequest,
    config: Settings,
    *,
    prepared_source: Path | None = None,
    source_prevalidated: bool = False,
    prepared_access_normalized: bool = False,
    size_bytes: int | None | object = _SIZE_NOT_MEASURED,
) -> Dataset:
    """Commit a prepared request while the caller holds the intake lock."""
    ensure_layout(config)
    log_name = safe_component(request.name)
    log_version = safe_component(request.version)
    log_path = config.logs_dir / f"ingest-{log_name}-{log_version}.log"
    _append_ingestion_log(
        log_path,
        "START "
        f"provider={request.provider.value} "
        f"version={request.version} source={request.source}",
    )
    try:
        item = _ingest_local_locked(
            request,
            config,
            prepared_source=prepared_source,
            source_prevalidated=source_prevalidated,
            prepared_access_normalized=prepared_access_normalized,
            size_bytes=size_bytes,
        )
    except Exception as exc:
        _append_ingestion_log(
            log_path,
            f"FAILED {type(exc).__name__}: {exc}",
        )
        raise
    _append_ingestion_log(
        log_path,
        f"SUCCEEDED dataset_id={item.id} storage_path={item.storage_path}",
    )
    return item

def validate_privileged_source(
    source: Path,
    config: Settings,
) -> Path:
    """Validate a source accepted by protected local ingestion.

    Parameters
    ----------
    source : pathlib.Path
        Caller-supplied dataset directory.
    config : neural_data_registry.config.Settings
        Registry settings defining managed storage and allowed source roots.

    Returns
    -------
    pathlib.Path
        Existing, resolved source directory below an allowed source root.

    Raises
    ------
    ValueError
        If the source is missing, not a directory, outside an allowed root, or
        within managed storage other than the incoming workspace.
    """
    try:
        resolved_source = source.expanduser().resolve()
    except OSError as exc:
        raise ValueError(
            f"Unable to resolve protected ingestion source path: {source}"
        ) from exc
    if not resolved_source.is_dir():
        raise ValueError(
            "Protected ingestion source must be an existing directory: "
            f"{resolved_source}"
        )
    roots = config.managed_roots
    metadata = config.data_root.expanduser().resolve()
    for root in (*roots, metadata):
        if root in roots and root / "incoming" in resolved_source.parents:
            return resolved_source
        if (
            resolved_source.is_relative_to(root)
            or resolved_source in root.parents
        ):
            raise ValueError(
                "Protected ingestion source must not be inside managed "
                f"storage except for its incoming workspace: {root}"
            )
    if any(
        resolved_source.is_relative_to(root)
        for root in config.privileged_source_root_paths
    ):
        return resolved_source
    allowed_roots = ", ".join(
        str(root) for root in config.privileged_source_root_paths
    )
    raise ValueError(
        "Protected ingestion source must resolve below an allowed root: "
        f"{allowed_roots}"
    )



def ingest_local(
    source: Path,
    name: str,
    provider: Provider,
    url: str | None,
    version: str | None,
    modalities: Sequence[str | Modality],
    config: Settings | None = None,
    storage_mode: StorageMode = StorageMode.REFERENCE,
    *,
    name_aliases: Sequence[str] = (),
    excluded_subfolders: Sequence[str] = (),
) -> Dataset:
    """Register a local dataset after identity preflight and under intake lock."""
    config = config or get_settings()
    request = prepare_local_ingestion_request(
        source,
        name,
        provider,
        url,
        version,
        modalities,
        storage_mode,
        name_aliases,
        excluded_subfolders,
    )
    preflight_local_ingestion_request(request, config)
    if config.privileged_ingest_only:
        validated_source = validate_privileged_source(request.source, config)
        request = replace(request, source=validated_source)
    with ingestion_lock("registry-intake", config):
        preflight_local_ingestion_request(request, config)
        if request.storage_mode is StorageMode.REFERENCE:
            try:
                if request.excluded_subfolders:
                    normalize_reference_dataset_access(
                        request.source,
                        request.excluded_subfolders,
                    )
                else:
                    normalize_reference_dataset_access(request.source)
            except OSError as exc:
                failed_path = exc.filename or str(request.source)
                raise RuntimeError(
                    "Could not make reference dataset publicly readable at "
                    f"{failed_path}: {exc}"
                ) from exc
        return commit_local_ingestion_request(request, config)

def transition_reference_storage(
    dataset_id: str,
    storage_mode: StorageMode,
    config: Settings | None = None,
) -> Dataset:
    """Move or copy a referenced dataset into registry-managed storage."""
    if storage_mode not in (StorageMode.MOVE, StorageMode.COPY):
        raise ValueError("Storage transition mode must be 'move' or 'copy'")

    config = config or get_settings()
    with ingestion_lock("registry-intake", config):
        ensure_layout(config)
        create_database(config)
        db = get_session_factory(config.resolved_database_url)()
        try:
            item = db.get(Dataset, dataset_id)
            if item is None:
                raise DatasetNotFoundError(f"Dataset not found: {dataset_id}")
            if item.storage_mode is not StorageMode.REFERENCE:
                raise DatasetConflictError(
                    "Storage transition rejected: only datasets in reference "
                    f"mode can transition (current mode: {item.storage_mode.value})"
                )
            if item.storage_path is None:
                raise ValueError("Referenced dataset has no storage path")

            source = Path(item.storage_path)
            if not source.is_dir():
                raise ValueError(
                    f"Referenced dataset path is not an existing directory: {source}"
                )
            ensure_write_layout(config)
            destination = dataset_destination(
                item.id, item.name, item.version, config
            )
            job = IngestionJob(
                dataset_id=item.id,
                mode=f"storage-transition-{storage_mode.value}",
                status=JobStatus.RUNNING,
            )
            db.add(job)

            if storage_mode is StorageMode.MOVE:
                move_into_managed_storage(source, destination)
            else:
                copy_into_managed_storage(source, destination)
            normalize_managed_dataset_access(destination)

            item.storage_path = str(destination)
            item.storage_mode = storage_mode
            item.size_bytes = directory_size(destination)
            item.size_bytes_known = True
            job.status = JobStatus.SUCCEEDED
            db.commit()
            db.refresh(item)
            list(item.aliases)
            (config.registry_dir / f"{item.id}.json").write_text(
                json.dumps(dataset_dict(item), indent=2), encoding="utf-8"
            )
            return item
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()


def unregister_moved_dataset(
    identifier: str,
    restore_to: Path,
    owner_uid: int,
    owner_gid: int,
    config: Settings | None = None,
    *,
    managed_owner_uid: int | None = None,
    managed_owner_gid: int | None = None,
) -> Dataset:
    """Restore a moved dataset and retain an inactive audit record.

    Parameters
    ----------
    identifier : str
        Dataset ID, canonical name, alias, or source URL.
    restore_to : pathlib.Path
        Absolute destination for the restored dataset directory.
    owner_uid : int
        UID that will own the restored tree.
    owner_gid : int
        GID that will own the restored tree.
    config : Settings or None, optional
        Registry configuration, by default None.
    managed_owner_uid : int or None, optional
        UID restored if the database update must be rolled back.
    managed_owner_gid : int or None, optional
        GID restored if the database update must be rolled back.

    Returns
    -------
    Dataset
        Preserved registry row in the unregistered state.

    Raises
    ------
    DatasetNotFoundError
        If no dataset matches the supplied identifier.
    DatasetConflictError
        If the record is not an active move registration.
    ValueError
        If either filesystem path is unsafe or unavailable.
    """
    if (managed_owner_uid is None) != (managed_owner_gid is None):
        raise ValueError(
            "Managed rollback ownership requires both UID and GID"
        )
    config = config or get_settings()
    destination = restore_to.expanduser()
    if not destination.is_absolute():
        raise ValueError(
            f"Restore destination must be an absolute path: {destination}"
        )
    destination = destination.resolve(strict=False)
    if destination.exists():
        raise ValueError(
            f"Restore destination already exists: {destination}"
        )
    if not destination.parent.is_dir():
        raise ValueError(
            "Restore destination parent is not an existing directory: "
            f"{destination.parent}"
        )

    with ingestion_lock("registry-intake", config):
        ensure_layout(config)
        create_database(config)
        db = get_session_factory(config.resolved_database_url)()
        source: Path | None = None
        moved = False
        try:
            item = resolve_dataset(db, identifier)
            if item is None:
                raise DatasetNotFoundError(
                    "No dataset matched the supplied ID, name, alias, or URL"
                )
            if item.status is DatasetStatus.UNREGISTERED:
                raise DatasetConflictError(
                    f"Dataset is already unregistered: {item.id}"
                )
            if item.storage_mode is not StorageMode.MOVE:
                raise DatasetConflictError(
                    "Only a dataset registered with storage mode 'move' can "
                    "be restored by unregister"
                )
            if item.storage_path is None:
                raise ValueError("Registered dataset has no storage path")
            source = Path(item.storage_path).expanduser().resolve()
            if not config.contains_dataset(source):
                raise ValueError(
                    "Registered move source is outside managed dataset "
                    f"storage: {source}"
                )
            if not source.is_dir():
                raise ValueError(
                    f"Registered dataset path is not a directory: {source}"
                )

            job = IngestionJob(
                dataset_id=item.id,
                mode="unregister-restore",
                status=JobStatus.RUNNING,
                message=f"Restoring dataset to {destination}",
            )
            db.add(job)
            move_into_managed_storage(source, destination)
            moved = True
            restore_dataset_ownership(destination, owner_uid, owner_gid)

            item.status = DatasetStatus.UNREGISTERED
            item.storage_path = str(destination)
            item.storage_mode = StorageMode.REFERENCE
            job.status = JobStatus.SUCCEEDED
            job.message = f"Dataset restored to {destination}"
            db.commit()
            db.refresh(item)
            list(item.aliases)
            (config.registry_dir / f"{item.id}.json").write_text(
                json.dumps(dataset_dict(item), indent=2),
                encoding="utf-8",
            )
            return item
        except Exception as exc:
            db.rollback()
            if moved and source is not None and destination.exists():
                try:
                    move_into_managed_storage(destination, source)
                    if managed_owner_uid is not None:
                        normalize_managed_dataset_access(
                            source,
                            owner_uid=managed_owner_uid,
                            owner_gid=managed_owner_gid,
                        )
                except Exception as restore_exc:
                    raise RuntimeError(
                        "Unregistration failed and the dataset could not be "
                        f"returned to {source}; data remains at "
                        f"{destination}: {restore_exc}"
                    ) from exc
            raise
        finally:
            db.close()


def _set_reregistered_size(
    item: Dataset,
    path: Path,
    size_bytes: int | None | object,
) -> None:
    """Set one reactivated dataset's known or unknown logical size."""
    if size_bytes is _SIZE_NOT_MEASURED:
        item.size_bytes = directory_size(path)
        item.size_bytes_known = True
        return
    if size_bytes is None:
        item.size_bytes = UNKNOWN_SIZE_BYTES
        item.size_bytes_known = False
        return
    measured_size = int(size_bytes)
    if measured_size < 0:
        raise ValueError(
            f"Dataset size must be non-negative, got {measured_size}"
        )
    item.size_bytes = measured_size
    item.size_bytes_known = True


def commit_reregistration(
    identifier: str,
    config: Settings,
    *,
    prepared_source: Path | None = None,
    prepared_access_normalized: bool = False,
    size_bytes: int | None | object = _SIZE_NOT_MEASURED,
    managed_owner_uid: int | None = None,
    managed_owner_gid: int | None = None,
    restore_owner_uid: int | None = None,
    restore_owner_gid: int | None = None,
) -> Dataset:
    """Reactivate an unregistered move record while holding the intake lock.

    Parameters
    ----------
    identifier : str
        Dataset ID, canonical name, alias, or source URL.
    config : Settings
        Registry configuration.
    prepared_source : pathlib.Path or None, optional
        Caller-staged source below the incoming workspace, by default None.
    prepared_access_normalized : bool, optional
        Whether the staged tree already has managed ownership and modes.
    size_bytes : int, None, or object, optional
        Caller-measured logical size, unknown size marker, or an internal
        sentinel requesting a service-side measurement.
    managed_owner_uid : int or None, optional
        Service-account UID for managed storage.
    managed_owner_gid : int or None, optional
        Service-account GID for managed storage.
    restore_owner_uid : int or None, optional
        Caller UID used only when a direct move must be rolled back.
    restore_owner_gid : int or None, optional
        Caller GID used only when a direct move must be rolled back.

    Returns
    -------
    Dataset
        Reactivated registry row.
    """
    if (managed_owner_uid is None) != (managed_owner_gid is None):
        raise ValueError(
            "Managed ownership requires both UID and GID"
        )
    if (restore_owner_uid is None) != (restore_owner_gid is None):
        raise ValueError(
            "Restore ownership requires both UID and GID"
        )
    if prepared_access_normalized and prepared_source is None:
        raise ValueError(
            "Prepared access can be normalized only when a prepared source "
            "is supplied"
        )

    ensure_layout(config)
    create_database(config)
    db = get_session_factory(config.resolved_database_url)()
    source: Path | None = None
    destination: Path | None = None
    moved = False
    try:
        item = resolve_dataset(db, identifier)
        if item is None:
            raise DatasetNotFoundError(
                "No dataset matched the supplied ID, name, alias, or URL"
            )
        if item.status is not DatasetStatus.UNREGISTERED:
            raise DatasetConflictError(
                "Only an unregistered dataset can be re-registered"
            )
        if item.storage_mode is not StorageMode.REFERENCE:
            raise DatasetConflictError(
                "Unregistered dataset must reference its restored source"
            )
        if item.storage_path is None:
            raise ValueError("Unregistered dataset has no restored source path")
        source = Path(item.storage_path).expanduser().resolve()
        if config.contains_dataset(source):
            raise ValueError(
                "Unregistered dataset source must be outside managed storage: "
                f"{source}"
            )
        if prepared_source is None and not source.is_dir():
            raise ValueError(
                f"Unregistered dataset source is not a directory: {source}"
            )
        if prepared_source is not None and not prepared_source.is_dir():
            raise ValueError(
                "Prepared re-registration source is not a directory: "
                f"{prepared_source}"
            )
        ensure_write_layout(config)
        destination = dataset_destination(
            item.id,
            item.name,
            item.version,
            config,
        )
        if destination.exists():
            raise DatasetConflictError(
                f"Managed destination already exists: {destination}"
            )

        job = IngestionJob(
            dataset_id=item.id,
            mode="reregister-move",
            status=JobStatus.RUNNING,
            message=f"Re-registering dataset from {source}",
        )
        db.add(job)
        move_into_managed_storage(prepared_source or source, destination)
        moved = True
        if not prepared_access_normalized:
            normalize_managed_dataset_access(
                destination,
                owner_uid=managed_owner_uid,
                owner_gid=managed_owner_gid,
            )

        item.status = DatasetStatus.AVAILABLE
        item.storage_path = str(destination)
        item.storage_mode = StorageMode.MOVE
        _set_reregistered_size(item, destination, size_bytes)
        job.status = JobStatus.SUCCEEDED
        job.message = f"Dataset re-registered at {destination}"
        db.commit()
        db.refresh(item)
        list(item.aliases)
        (config.registry_dir / f"{item.id}.json").write_text(
            json.dumps(dataset_dict(item), indent=2),
            encoding="utf-8",
        )
        return item
    except Exception as exc:
        db.rollback()
        moved_source = prepared_source or source
        if (
            moved
            and destination is not None
            and destination.exists()
            and moved_source is not None
            and not moved_source.exists()
        ):
            try:
                move_into_managed_storage(destination, moved_source)
                if prepared_source is None and restore_owner_uid is not None:
                    restore_dataset_ownership(
                        moved_source,
                        restore_owner_uid,
                        restore_owner_gid,
                    )
            except Exception as restore_exc:
                raise RuntimeError(
                    "Re-registration failed and the dataset could not be "
                    f"returned to {moved_source}; data remains at "
                    f"{destination}: {restore_exc}"
                ) from exc
        raise
    finally:
        db.close()


def reregister_moved_dataset(
    identifier: str,
    config: Settings | None = None,
    *,
    managed_owner_uid: int | None = None,
    managed_owner_gid: int | None = None,
    restore_owner_uid: int | None = None,
    restore_owner_gid: int | None = None,
) -> Dataset:
    """Reactivate a restored dataset through the normal intake lock."""
    config = config or get_settings()
    with ingestion_lock("registry-intake", config):
        return commit_reregistration(
            identifier,
            config,
            managed_owner_uid=managed_owner_uid,
            managed_owner_gid=managed_owner_gid,
            restore_owner_uid=restore_owner_uid,
            restore_owner_gid=restore_owner_gid,
        )


def infer_url_version(url: str) -> str | None:
    """Return a version embedded in a supported provider URL, when available."""
    provider = provider_for_url(url)
    path = urlparse(url).path
    if provider is Provider.OPENNEURO:
        match = re.search(r"/versions/([0-9]+(?:\.[0-9]+)*)", path)
    elif provider is Provider.SCIENCEDB:
        versions = parse_qs(urlparse(url).query).get("version", [])
        if len(versions) == 1 and re.fullmatch(r"V[1-9][0-9]*", versions[0]):
            return versions[0]
        return None
    elif provider is Provider.DANDI:
        match = DANDI_VERSION_PATTERN.search(path)
    elif provider is Provider.PHYSIONET:
        # PhysioNet content URLs use /content/<dataset>/<version>/.
        match = re.search(r"/content/[^/]+/([0-9]+(?:\.[0-9]+)+)(?:/|$)", path)
        if not match:
            warnings.warn(
                "Could not infer a version from the PhysioNet URL; provide --version or the API version field.",
                UserWarning,
                stacklevel=2,
            )
    else:
        match = None
    return match.group(1) if match else None


def resolve_download_version(url: str, requested: str | None = None) -> str:
    """Resolve an explicit version or one embedded in the provider URL."""
    if requested is not None:
        version = requested.strip()
        if version:
            return version
        raise ValueError("Version cannot be blank")
    inferred = infer_url_version(url)
    if inferred:
        return inferred
    raise ValueError(
        "A version is required when it is not present in the dataset URL; "
        "provide --version or the API version field"
    )



def check_download_connectivity(
    url: str,
    config: Settings | None = None,
    *,
    proxy: str | None = None,
    mirror: str | None = None,
) -> dict[str, object]:
    """Check a download source without creating registry or staging state.

    Parameters
    ----------
    url : str
        Provider dataset URL.
    config : Settings or None, optional
        Registry settings supplying proxy and mirror defaults.
    proxy : str or None, optional
        Per-request proxy overriding the configured default.
    mirror : str or None, optional
        Per-request mirror overriding the configured default.
    """
    config = config or get_settings()
    report = provider_connectivity_check(
        url,
        proxy=proxy if proxy is not None else config.download_proxy,
        mirror=mirror if mirror is not None else config.download_mirror,
    )
    return report.as_dict()


def download(
    url: str,
    version: str | None,
    config: Settings | None = None,
    *,
    name: str,
    modalities: Sequence[str | Modality],
    proxy: str | None = None,
    mirror: str | None = None,
    name_aliases: Sequence[str] = (),
) -> Dataset:
    """Download and register one dataset after identity preflight."""
    name = name.strip()
    if not name:
        raise ValueError("A non-empty dataset name is required for downloads")
    name_aliases = _normalize_name_aliases(name_aliases, name)
    config = config or get_settings()
    provider = provider_for_url(url)
    if provider is Provider.OTHER:
        raise ValueError(f"Cannot identify a supported provider from URL: {url}")
    _preflight_dataset_identity(name, url, config, name_aliases)
    normalized_modalities = normalize_modalities(modalities)
    if not normalized_modalities:
        raise ValueError("At least one modality is required for downloads")
    resolved_version = resolve_download_version(url, version)
    with ingestion_lock("registry-intake", config):
        # Repeat the preflight while serialized with all other intake actions.
        _preflight_dataset_identity(name, url, config, name_aliases)
        ensure_write_layout(config)
        source = config.incoming_dir / (
            f"download-{provider.value}-{safe_component(url.rstrip(chr(47)).split(chr(47))[-1])}-"
            f"{safe_component(resolved_version)}"
        )
        ensure_layout(config)
        log_path = config.logs_dir / f"{source.name}.log"
        was_present = source.exists()
        resumable = (source / ".git").exists()
        source.mkdir(parents=True, exist_ok=True)
        action = "resume" if resumable else ("retry" if was_present else "new")
        _append_ingestion_log(log_path, f"START provider={provider.value} version={resolved_version} workspace={source} action={action}")
        try:
            download_from_url(
                url,
                resolved_version,
                source,
                proxy=proxy if proxy is not None else config.download_proxy,
                mirror=mirror if mirror is not None else config.download_mirror,
            )
            request = prepare_local_ingestion_request(
                source,
                name,
                provider,
                url,
                resolved_version,
                normalized_modalities,
                StorageMode.MOVE,
                name_aliases,
            )
            item = _ingest_local_locked(request, config)
            _append_ingestion_log(log_path, f"SUCCEEDED dataset_id={item.id} storage_path={item.storage_path}")
            return item
        except Exception as exc:
            _append_ingestion_log(log_path, f"FAILED {type(exc).__name__}: {exc}")
            raise RuntimeError(f"Download failed; workspace retained at {source}. Details were written to {log_path}. {exc}") from exc

def _dataset_output_columns(*, cli: bool = False):
    for column in Dataset.__table__.columns:
        if not column.info.get("serialize", True):
            continue
        if cli and column.info.get("cli_hidden", False):
            continue
        output_name = column.info.get("output_name", column.name)
        label = column.info.get(
            "label", output_name.replace("_", " ").title()
        )
        yield column, output_name, label


def dataset_output_fields(*, cli: bool = False) -> list[tuple[str, str]]:
    """Return current model fields and labels exposed to registry consumers."""
    return [
        (output_name, label)
        for _, output_name, label in _dataset_output_columns(cli=cli)
    ]


def _serialize_dataset_value(column, value):
    if column.name == "modalities":
        return [item for item in (value or "").split(",") if item]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def dataset_dict(item: Dataset) -> dict[str, object]:
    """Serialize current dataset fields without mutating the database.

    Parameters
    ----------
    item : Dataset
        Dataset row to serialize.

    Returns
    -------
    dict[str, object]
        Public current-model fields. Retired SQL columns remain stored but
        are intentionally not exposed.
    """
    data = {
        output_name: _serialize_dataset_value(column, getattr(item, column.name))
        for column, output_name, _ in _dataset_output_columns()
    }
    if item.size_bytes_known is False:
        data["size_bytes"] = None
    data["aliases"] = sorted(
        alias.value for alias in item.aliases if alias.kind == USER_NAME_ALIAS_KIND
    )
    return data


def dataset_query_dict(item: Dataset) -> dict[str, object]:
    """Serialize fields available to read-only CLI dataset queries.

    Parameters
    ----------
    item : Dataset
        Dataset row with aliases loaded.

    Returns
    -------
    dict[str, object]
        Current public dataset fields and aliases grouped by stored kind.
    """
    data = dataset_dict(item)
    data.update(
        {
            f"{kind}_aliases": sorted(
                alias.value for alias in item.aliases if alias.kind == kind
            )
            for kind in (URL_ALIAS_KIND, PATH_ALIAS_KIND)
        }
    )
    return data
