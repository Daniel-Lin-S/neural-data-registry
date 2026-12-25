"""Run public archive adapters from download_provider_common.sh.

DOWNLOAD_* supplies the versioned source, endpoint, destination, proxy,
retry policy and optional newline-separated exclusion globs. Adapters
return HTTPFile entries with path, byte count, URL and optional checksum.
Files retain their archive hierarchy. Sibling .part files support resume.
"""

import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import partial
from pathlib import Path

import httpx
from download_diagnostics import configure_diagnostics
from download_http_manifest import (
    HTTPFile,
    download_manifest,
    pending_files,
    print_dry_run_summary,
    validate_relative_path,
)
from download_retry import QueuedDownload, create_node_manager, run_with_retries
from mihomo_ranker import MihomoConfig, load_mihomo_config

Request = Callable[..., httpx.Response]
Listing = Callable[[Request, str, str, list[str]], Iterable[HTTPFile]]


@dataclass(frozen=True)
class Settings(QueuedDownload):
    """Shared HTTP transfer and retry settings from the shell interface."""

    destination: str
    max_workers: int
    retry_attempts: int
    retry_base_delay: float
    retry_max_delay: float
    proxy_url: str | None
    mihomo: MihomoConfig | None


def select_files(
    entries: Iterable[HTTPFile], patterns: list[str]
) -> list[HTTPFile]:
    """Validate unique archive paths and apply requested exclusion globs."""
    result = {}
    for entry in entries:
        path = validate_relative_path(entry.relative_path, "archive")
        if path != entry.relative_path or path in result:
            raise ValueError(f"Noncanonical or duplicate path {path!r}")
        if type(entry.size) is not int or entry.size < 0:
            raise ValueError(f"Invalid byte count for {path}: {entry.size!r}")
        if not any(fnmatchcase(path, glob) for glob in patterns):
            result[path] = entry
    if not result:
        raise ValueError("No downloadable files matched the selection")
    return list(result.values())


def run(provider: str, listing: Listing) -> None:
    """Fetch a versioned listing and verify all selected files.

    Parameters
    ----------
    provider : str
        Archive name for diagnostics.
    listing : callable
        Reads the provider manifest given a client, endpoint and source.
    """
    env = os.environ
    config = Settings(
        destination=env["DOWNLOAD_DEST"],
        max_workers=int(env["DOWNLOAD_MAX_WORKERS"]),
        retry_attempts=int(env["DOWNLOAD_RETRY_ATTEMPTS"]),
        retry_base_delay=float(env["DOWNLOAD_RETRY_BASE_DELAY"]),
        retry_max_delay=float(env["DOWNLOAD_RETRY_MAX_DELAY"]),
        proxy_url=env["DOWNLOAD_PROXY_URL"] or None,
        mihomo=load_mihomo_config(),
    )
    if config.mihomo is not None and config.max_workers != 1:
        raise ValueError("Mihomo ranking requires max_workers=1.")
    endpoint = env["DOWNLOAD_ENDPOINT"].rstrip("/")
    source = env["DOWNLOAD_REPO_ID"]
    patterns = env["DOWNLOAD_EXCLUDE_PATTERNS"].splitlines()
    directory = env.get("DOWNLOAD_LOG_DIRECTORY")
    log = env.get("DOWNLOAD_LOG_PATH")
    configure_diagnostics(
        provider.lower(),
        {
            "repo": source,
            "destination": config.destination,
            "retry_attempts": config.retry_attempts,
            "exclusions": patterns,
        },
        log_directory=Path(directory) if directory else None,
        log_path=Path(log) if log else None,
    )
    factory = partial(
        httpx.Client,
        proxy=config.proxy_url,
        trust_env=False,
        timeout=float(env["DOWNLOAD_TIMEOUT"]),
        follow_redirects=True,
    )

    probe = config.mihomo.speed_test_url if config.mihomo else endpoint
    manager = create_node_manager(config, probe)
    try:
        with factory() as client:

            def request(
                method: str, url: str, **kwargs: object
            ) -> httpx.Response:
                """Retry a single page without restarting the entire tree."""
                return run_with_retries(
                    config,
                    f"{provider} manifest page",
                    lambda: client.request(
                        method, url, **kwargs
                    ).raise_for_status(),
                    node_manager=manager,
                )

            files = select_files(
                listing(request, endpoint, source, patterns), patterns
            )
        print(f"Selected {len(files)} files, {sum(f.size for f in files)} B")
        if env["DOWNLOAD_DRY_RUN"] == "1":
            print_dry_run_summary(config, files)
            return
        download_manifest(config, files, manager, factory, provider)
        missing = pending_files(config, files)
        if missing:
            raise RuntimeError(f"Verification failed for {len(missing)} files")
        print(f"Verified {config.destination}")
    finally:
        if manager is not None:
            manager.close()
