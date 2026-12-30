from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_PRIVILEGED_SOURCE_ROOTS = ""
SOURCE_ROOT_SEPARATOR = ":"


class Settings(BaseSettings):
    """Deployment settings for the registry.

    Parameters
    ----------
    data_root : pathlib.Path
        Registry metadata root and default single-volume storage location.
    storage_roots : str, optional
        Colon-separated absolute payload roots, first writable. Defaults
        to an empty string for single-root operation under data_root.
    storage_mount : str, optional
        Required mount for the active root. Empty disables this check.
    database_url : str or None, optional
        SQLAlchemy URL; defaults to SQLite below ``data_root``.
    lock_timeout_seconds : int
        Timeout reserved for ingestion coordination.
    download_proxy : str or None, optional
        Proxy URL used for provider downloads. Existing standard proxy
        environment variables are inherited when this is omitted.
    download_mirror : str or None, optional
        Optional provider download mirror URL or URL template.
    """
    model_config = SettingsConfigDict(env_file=".env", env_prefix="NDR_", extra="ignore")

    data_root: Path = Field(description="Root folder for managed dataset platform")
    storage_roots: str = ""
    storage_mount: str = ""
    database_url: str | None = Field(
        default=None,
        description="SQLAlchemy database URL. Defaults to sqlite under <data_root>/registry/registry.db",
    )
    privileged_ingest_only: bool = Field(
        default=False,
        description="Restrict local ingestion to approved source roots.",
    )
    protected_coordinator: bool = Field(
        default=False,
        description="Run caller-scoped protected local ingestion.",
    )
    service_user: str | None = Field(
        default=None,
        description="Account allowed to update protected registry storage.",
    )
    startup_health_check_enabled: bool = Field(
        default=True,
        description="Launch cooldown health checks from normal CLI commands.",
    )
    privileged_source_roots: str = Field(
        default=DEFAULT_PRIVILEGED_SOURCE_ROOTS,
        description=(
            "Colon-separated roots accepted by protected local ingestion. "
            "Required when protected local ingestion is enabled."
        ),
    )
    lock_timeout_seconds: int = 1800
    download_proxy: str | None = Field(
        default=None,
        description="Proxy URL for provider downloads",
    )
    download_mirror: str | None = Field(
        default=None,
        description="Provider download mirror URL or template",
    )
    health_check_cooldown_seconds: int = Field(
        default=86400,
        description="Minimum delay between first-invocation all-dataset checks",
    )
    health_command_timeout_seconds: int = Field(
        default=1800,
        description="Timeout for each background DataLad health command",
    )

    @property
    def managed_roots(self) -> tuple[Path, ...]:
        """Use only the listed payload roots, or the single-root default."""
        if not self.storage_roots:
            return (self.data_root.expanduser().resolve(),)
        return tuple(
            Path(path)
            for path in self.storage_roots.split(SOURCE_ROOT_SEPARATOR)
        )

    @model_validator(mode="after")
    def validate_storage(self) -> Settings:
        """Reject ambiguous roots and mounts unrelated to the write path."""
        roots = self.managed_roots
        metadata = self.data_root.expanduser().resolve()
        if metadata not in roots:
            roots = (*roots, metadata)
        for index, root in enumerate(roots):
            if not root.is_absolute() or root != root.resolve():
                raise ValueError(
                    f"Expected an absolute canonical storage root, got {root}"
                )
            for other in roots[:index]:
                if root.is_relative_to(other) or other.is_relative_to(root):
                    raise ValueError(
                        f"Managed roots must be disjoint: {root}, {other}"
                    )
        if self.storage_mount:
            mount = Path(self.storage_mount)
            if not mount.is_absolute() or not roots[0].is_relative_to(mount):
                raise ValueError(
                    f"Active root {roots[0]} must be under {mount}"
                )
        return self

    @property
    def write_root(self) -> Path:
        """Return the only destination for new managed data."""
        return self.managed_roots[0]

    def contains_dataset(self, path: Path) -> bool:
        """Check a resolved path against all managed dataset trees."""
        return any(
            root / "datasets" in path.parents
            for root in self.managed_roots
        )

    @property
    def datasets_dir(self) -> Path:
        return self.write_root / "datasets"

    @property
    def incoming_dir(self) -> Path:
        return self.write_root / "incoming"

    @property
    def privileged_source_root_paths(self) -> tuple[Path, ...]:
        """Return normalized roots accepted by protected local ingestion."""
        roots = tuple(
            Path(value).expanduser().resolve()
            for value in self.privileged_source_roots.split(
                SOURCE_ROOT_SEPARATOR
            )
            if value.strip()
        )
        if not roots:
            raise ValueError(
                "At least one protected ingestion source root is required"
            )
        return roots

    @property
    def quarantine_dir(self) -> Path:
        return self.write_root / "quarantine"

    @property
    def registry_dir(self) -> Path:
        return self.data_root / "registry"

    @property
    def logs_dir(self) -> Path:
        return self.data_root / "logs"

    @property
    def ingestion_lock_dir(self) -> Path:
        return self.registry_dir / "locks"

    @property
    def health_cooldown_dir(self) -> Path:
        return self.registry_dir / "health-cooldowns"

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        db_path = (self.registry_dir / "registry.db").resolve()
        return f"sqlite:///{db_path}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load deployment settings lazily from NDR_* environment variables."""
    return Settings()
