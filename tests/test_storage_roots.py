"""Exercise one registry with temporary original and additional payload roots.

Each case uses mock binary files and checks persisted SQLite records, JSON
manifests, or CLI output. No provider or host registry access is needed.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from neural_data_registry import cli, service
from neural_data_registry.config import Settings, get_settings
from neural_data_registry.db.models import Dataset
from neural_data_registry.enums import DatasetStatus, Provider, StorageMode
from neural_data_registry.health import run_health_checks

URL = "https://openneuro.org/datasets/ds004212"


@pytest.fixture
def registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Settings]:
    """Configure the CLI and service to share a disposable database."""
    monkeypatch.setenv("NDR_DATA_ROOT", str(tmp_path / "original"))
    monkeypatch.setenv(
        "NDR_STORAGE_ROOTS", f"{tmp_path / 'extra'}:{tmp_path / 'original'}"
    )
    monkeypatch.setenv("NDR_STARTUP_HEALTH_CHECK_ENABLED", "false")
    get_settings.cache_clear()
    config = get_settings()
    yield config
    get_settings.cache_clear()


def register(
    config: Settings,
    source: Path,
    mode: StorageMode,
) -> Dataset:
    """Register a unique source with a small visible payload."""
    source.mkdir()
    (source / "payload").write_bytes(b"mock")
    return service.ingest_local(
        source, source.name, Provider.OTHER, None, "1", ["meg"], config, mode
    )


def test_shared_status_and_conflicts(
    registry: Settings, tmp_path: Path
) -> None:
    """Check immediate CLI, SQL and manifest status across both roots."""
    original = registry.model_copy(update={"storage_roots": ""})
    old = register(original, tmp_path / "old", StorageMode.MOVE)
    new = register(registry, tmp_path / "new", StorageMode.COPY)
    assert Path(old.storage_path).parent == original.datasets_dir
    assert Path(new.storage_path).parent == registry.datasets_dir
    assert not (registry.write_root / "registry").exists()
    assert run_health_checks(config=registry)
    with service.session(registry) as db:
        assert {row.id for row in service.find_datasets(db)} == {old.id, new.id}
    with pytest.raises(service.DatasetConflictError) as error:
        register(registry, tmp_path / "old", StorageMode.MOVE)
    assert old.storage_path in str(error.value)
    for item in (old, new):
        path = Path(item.storage_path)
        hidden = path.with_suffix(".hidden")
        for status in (DatasetStatus.MISSING, DatasetStatus.AVAILABLE):
            if status is DatasetStatus.MISSING:
                path.rename(hidden)
            else:
                hidden.rename(path)
            result = CliRunner().invoke(
                cli.app, ["query", item.id, "--field", "status"]
            )
            assert result.exit_code == 0, result.output
            assert json.loads(result.stdout) == status.value
            manifest = registry.registry_dir / f"{item.id}.json"
            assert json.loads(manifest.read_text())["status"] == status.value
            with service.session(original) as db:
                assert db.get(Dataset, item.id).status is status


def test_reregister_from_original_root(
    registry: Settings, tmp_path: Path
) -> None:
    """Recognize a legacy move and publish its re-registration once."""
    original = registry.model_copy(update={"storage_roots": ""})
    old = register(original, tmp_path / "legacy", StorageMode.MOVE)
    service.unregister_moved_dataset(
        old.id, tmp_path / "restore", os.getuid(), os.getgid(), registry
    )
    item = service.reregister_moved_dataset(
        old.id,
        registry,
        restore_owner_uid=os.getuid(),
        restore_owner_gid=os.getgid(),
    )
    assert item.id == old.id
    assert Path(item.storage_path).parent == registry.datasets_dir


def test_download_and_transition(
    registry: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep external references in place until explicitly transitioned."""
    source = tmp_path / "reference"
    reference = register(registry, source, StorageMode.REFERENCE)
    assert Path(reference.storage_path) == source
    copied = service.transition_reference_storage(
        reference.id, StorageMode.COPY, registry
    )
    assert source.is_dir()
    assert Path(copied.storage_path).parent == registry.datasets_dir

    def download(url: str, version: str, path: Path, **kwargs: object) -> None:
        assert path.parent == registry.write_root / "incoming"
        (path / "payload").write_bytes(b"mock")

    monkeypatch.setattr(service, "download_from_url", download)
    item = service.download(
        URL, "1", registry, name="download", modalities=["meg"]
    )
    assert Path(item.storage_path).parent == registry.datasets_dir
    assert not (registry.data_root / "incoming").exists()


def test_unmounted_volume(
    registry: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prevent fallback and leave sources and provider untouched."""
    original = registry.model_copy(update={"storage_roots": ""})
    old = register(original, tmp_path / "old", StorageMode.COPY)
    registry.storage_mount = str(tmp_path)
    source = tmp_path / "new"
    monkeypatch.setattr(service, "download_from_url", pytest.fail)
    with pytest.raises(RuntimeError, match="mount is unavailable"):
        register(registry, source, StorageMode.MOVE)
    with pytest.raises(RuntimeError, match="mount is unavailable"):
        service.download(
            URL, "1", registry, name="download", modalities=["meg"]
        )
    assert source.is_dir()
    assert not registry.write_root.exists()
    assert list(original.datasets_dir.iterdir()) == [Path(old.storage_path)]
    with service.session(registry) as db:
        assert service.resolve_dataset(db, old.id).storage_path == (
            old.storage_path
        )


def test_protected_roots(registry: Settings, tmp_path: Path) -> None:
    """Allow manual incoming sources while protecting every dataset tree."""
    registry.privileged_source_roots = str(tmp_path)
    for root in registry.managed_roots:
        source = root / "datasets" / "private"
        source.mkdir(parents=True)
        with pytest.raises(ValueError, match="managed storage"):
            service.validate_privileged_source(source, registry)
        incoming = root / "incoming" / "manual"
        incoming.mkdir(parents=True)
        assert (
            service.validate_privileged_source(incoming, registry) == incoming
        )


@pytest.mark.parametrize("count", [1, 2])
def test_separate_metadata_volume(tmp_path: Path, count: int) -> None:
    """An explicit volume list never implicitly adds the metadata disk."""
    metadata = tmp_path / "metadata"
    roots = tuple(tmp_path / f"disk-{i}" for i in range(count))
    config = Settings(
        data_root=metadata,
        storage_roots=":".join(map(str, roots)),
        privileged_source_roots=str(tmp_path),
    )
    item = register(config, tmp_path / "fixture", StorageMode.MOVE)
    assert config.managed_roots == roots
    assert Path(item.storage_path).parent == roots[0] / "datasets"
    assert (metadata / "registry" / "registry.db").is_file()
    assert not (metadata / "datasets").exists()
    assert not (metadata / "incoming").exists()
    with pytest.raises(ValueError, match="managed storage"):
        service.validate_privileged_source(config.registry_dir, config)
