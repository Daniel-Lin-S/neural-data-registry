"""Tests for the resumable Hugging Face dataset downloader."""

from __future__ import annotations

import importlib.util
import os
import socket
import ssl
import subprocess
import sys
import urllib.error
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from huggingface_hub.errors import (
    DryRunError,
    HfHubHTTPError,
    IncompleteSnapshotError,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPOSITORY_ROOT / "scripts" / "download_huggingface.sh"
MODULE_PATH = (
    REPOSITORY_ROOT / "download_helpers" / "download_huggingface.py"
)
XET_SIGNED_STORAGE_403_PREFIX = (
    "Task error: File reconstruction error: CAS Client Error: "
    "Request error: HTTP status client error (403 Forbidden), "
    "domain: "
)
XET_SIGNED_CDN_403_MESSAGE = (
    XET_SIGNED_STORAGE_403_PREFIX
    + "https://us.aws.cdn.hf.co/xorbs/default/"
    "d8fa4a5b043efce85f851389de18276ed"
)


def load_downloader_module() -> Any:
    """Load the downloader companion module from its repository path."""

    sys.path.insert(0, str(MODULE_PATH.parent))
    spec = importlib.util.spec_from_file_location(
        "download_huggingface",
        MODULE_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load downloader from {MODULE_PATH}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


downloader = load_downloader_module()


def make_config(
    tmp_path: Path,
    *,
    retry_attempts: int = 3,
    transport: str = "http",
) -> Any:
    """Create a valid downloader configuration for focused tests."""

    return downloader.DownloadConfig(
        repo_id="owner/dataset",
        destination=str(tmp_path.resolve()),
        endpoint="https://huggingface.co",
        max_workers=1,
        timeout=300.0,
        dry_run=False,
        transport=transport,
        xet_range_concurrency=16,
        retry_attempts=retry_attempts,
        retry_base_delay=5.0,
        retry_max_delay=300.0,
        proxy_url=None,
        mihomo=None,
    )


def test_load_mihomo_config_rejects_missing_speed_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a selector without a throughput test."""

    monkeypatch.setenv("DOWNLOAD_MIHOMO_GROUP", "download")
    monkeypatch.delenv(
        "DOWNLOAD_MIHOMO_SPEED_TEST_URL",
        raising=False,
    )

    with pytest.raises(ValueError, match="--mihomo-speed-test-url"):
        downloader.load_mihomo_config()


def test_load_mihomo_config_discovers_group_and_uses_empty_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Leave the selector unset for speed-triggered discovery."""

    monkeypatch.setenv(
        "DOWNLOAD_MIHOMO_SPEED_TEST_URL",
        "https://example.com/large.bin",
    )
    monkeypatch.setenv(
        "DOWNLOAD_MIHOMO_CONTROLLER",
        "http://127.0.0.1:9091",
    )
    monkeypatch.delenv("DOWNLOAD_MIHOMO_GROUP", raising=False)
    monkeypatch.delenv("DOWNLOAD_MIHOMO_NODE_MARKER", raising=False)
    monkeypatch.delenv("DOWNLOAD_MIHOMO_PROBE_TIMEOUT", raising=False)

    config = downloader.load_mihomo_config()

    assert config is not None
    assert config.controller_url == "http://127.0.0.1:9091"
    assert config.group_name is None
    assert config.node_marker == ""
    from mihomo_ranker import DEFAULT_MIHOMO_PROBE_TIMEOUT

    assert config.probe_timeout == DEFAULT_MIHOMO_PROBE_TIMEOUT


def test_load_mihomo_config_requires_controller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject speed testing without an explicit controller."""

    monkeypatch.setenv(
        "DOWNLOAD_MIHOMO_SPEED_TEST_URL",
        "https://example.com/large.bin",
    )
    monkeypatch.delenv("DOWNLOAD_MIHOMO_CONTROLLER", raising=False)

    with pytest.raises(ValueError, match="requires --mihomo-controller"):
        downloader.load_mihomo_config()


def hub_error(status_code: int) -> HfHubHTTPError:
    """Create a Hugging Face HTTP error with a response status."""

    request = httpx.Request("GET", "https://huggingface.co/test")
    response = httpx.Response(status_code, request=request)
    return HfHubHTTPError("test failure", response=response)


def run_script(
    *arguments: str,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run the shell entrypoint and capture its user-facing output."""

    return subprocess.run(
        ["bash", str(SCRIPT_PATH), *arguments],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )


def python_stub_environment(tmp_path: Path) -> dict[str, str]:
    """Return an environment whose Python command performs no work."""

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python_stub = bin_dir / "python"
    python_stub.write_text(
        "#!/usr/bin/env bash\nexit 0\n",
        encoding="utf-8",
    )
    python_stub.chmod(0o755)
    environment = os.environ.copy()
    environment["PATH"] = f"{bin_dir}:{environment['PATH']}"
    return environment


def proxy_probe_environment(tmp_path: Path) -> dict[str, str]:
    """Return an environment whose Python command prints proxy state."""

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python_stub = bin_dir / "python"
    python_stub.write_text(
        "#!/usr/bin/env bash\n"
        "printf 'HTTP_PROXY=%s\\n' \"${HTTP_PROXY-unset}\"\n"
        "printf 'HTTPS_PROXY=%s\\n' \"${HTTPS_PROXY-unset}\"\n"
        "printf 'ALL_PROXY=%s\\n' \"${ALL_PROXY-unset}\"\n"
        "printf 'http_proxy=%s\\n' \"${http_proxy-unset}\"\n"
        "printf 'https_proxy=%s\\n' \"${https_proxy-unset}\"\n"
        "printf 'all_proxy=%s\\n' \"${all_proxy-unset}\"\n"
        "printf 'NO_PROXY=%s\\n' \"${NO_PROXY-unset}\"\n"
        "printf 'no_proxy=%s\\n' \"${no_proxy-unset}\"\n"
        "printf 'HF_XET_NUM_CONCURRENT_RANGE_GETS=%s\\n' "
        "\"${HF_XET_NUM_CONCURRENT_RANGE_GETS-unset}\"\n"
        "printf 'HF_XET_FIXED_DOWNLOAD_CONCURRENCY=%s\\n' "
        "\"${HF_XET_FIXED_DOWNLOAD_CONCURRENCY-unset}\"\n"
        "printf 'HF_XET_CLIENT_ENABLE_ADAPTIVE_CONCURRENCY=%s\\n' "
        "\"${HF_XET_CLIENT_ENABLE_ADAPTIVE_CONCURRENCY-unset}\"\n",
        encoding="utf-8",
    )
    python_stub.chmod(0o755)
    environment = os.environ.copy()
    environment["PATH"] = f"{bin_dir}:{environment['PATH']}"
    return environment


def test_transient_failure_resumes_snapshot(tmp_path: Path) -> None:
    """Retry a truncated response against the same destination."""

    config = make_config(tmp_path)
    calls: list[dict[str, Any]] = []
    delays: list[float] = []

    def snapshot_fn(**kwargs: Any) -> str:
        calls.append(kwargs)
        if len(calls) == 1:
            raise httpx.RemoteProtocolError("incomplete message body")
        return str(tmp_path)

    result = downloader.download_with_retries(
        config,
        dry_run=False,
        snapshot_fn=snapshot_fn,
        sleep_fn=delays.append,
    )

    assert result == str(tmp_path)
    assert len(calls) == 2
    assert calls[0]["local_dir"] == calls[1]["local_dir"]
    assert delays == [5.0]


@pytest.mark.parametrize(
    "failure",
    (httpx.RemoteProtocolError("incomplete message body"), RuntimeError()),
)
def test_retry_exhaustion_is_nonzero_failure(
    tmp_path: Path,
    failure: Exception,
) -> None:
    """Raise a clear terminal error after all transient retries fail."""

    config = make_config(tmp_path, retry_attempts=3)
    delays: list[float] = []

    def snapshot_fn(**kwargs: Any) -> str:
        del kwargs
        raise failure

    with pytest.raises(RuntimeError, match="failed after 3 attempts"):
        downloader.download_with_retries(
            config,
            dry_run=False,
            snapshot_fn=snapshot_fn,
            sleep_fn=delays.append,
        )

    assert delays == [5.0, 10.0]


def test_incomplete_snapshot_with_connection_cause_is_retried(
    tmp_path: Path,
) -> None:
    """Retry the Hugging Face wrapper observed on the unstable proxy."""

    request = httpx.Request("GET", "https://huggingface.co/api/test")
    cause = httpx.ConnectError("SSL EOF", request=request)
    wrapped = IncompleteSnapshotError("incomplete", str(tmp_path))
    wrapped.__cause__ = cause

    assert downloader.is_retryable_download_error(wrapped, "http")


def test_dry_run_wrapper_with_connection_cause_is_retried() -> None:
    """Retry verification metadata failures through their cause chain."""

    request = httpx.Request("GET", "https://huggingface.co/api/test")
    cause = httpx.ConnectError("SSL EOF", request=request)
    wrapped = DryRunError("metadata unavailable")
    wrapped.__cause__ = cause

    assert downloader.is_retryable_download_error(wrapped, "http")


def test_unlimited_retries_continue_until_success(tmp_path: Path) -> None:
    """Treat zero attempts as retry-until-interrupted mode."""

    config = make_config(tmp_path, retry_attempts=0)
    calls = 0

    def snapshot_fn(**kwargs: Any) -> str:
        nonlocal calls
        del kwargs
        calls += 1
        if calls < 5:
            raise httpx.RemoteProtocolError("truncated")
        return str(tmp_path)

    result = downloader.download_with_retries(
        config,
        dry_run=False,
        snapshot_fn=snapshot_fn,
        sleep_fn=lambda delay: None,
        close_session_fn=lambda: None,
    )

    assert result == str(tmp_path)
    assert calls == 5


def test_retry_closes_stale_hugging_face_session(tmp_path: Path) -> None:
    """Close pooled connections before the next snapshot attempt."""

    config = make_config(tmp_path)
    calls = 0
    close_calls = 0

    def snapshot_fn(**kwargs: Any) -> str:
        nonlocal calls
        del kwargs
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("failed")
        return str(tmp_path)

    def close_fn() -> None:
        nonlocal close_calls
        close_calls += 1

    downloader.download_with_retries(
        config,
        dry_run=False,
        snapshot_fn=snapshot_fn,
        sleep_fn=lambda delay: None,
        close_session_fn=close_fn,
    )

    assert close_calls == 1


def test_http_client_disables_compressed_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Avoid repeatedly decoding a corrupted Brotli representation."""

    factories: list[Callable[[], httpx.Client]] = []
    monkeypatch.setattr(
        downloader,
        "set_client_factory",
        factories.append,
    )

    downloader.configure_http_client(30.0)

    client = factories[0]()
    try:
        assert client.headers["Accept-Encoding"] == "identity"
    finally:
        client.close()


def test_retry_aborts_stale_xet_session(tmp_path: Path) -> None:
    """Create a fresh native Xet session after a network failure."""

    config = make_config(tmp_path, transport="xet")
    calls = 0
    close_calls = 0
    abort_calls = 0
    session_poisoned = False

    def snapshot_fn(**kwargs: Any) -> str:
        nonlocal calls, session_poisoned
        del kwargs
        calls += 1
        if calls == 1:
            session_poisoned = True
            raise RuntimeError("Previous task error: Network error")
        if session_poisoned:
            raise RuntimeError("Previous task error: Network error")
        return str(tmp_path)

    def close_fn() -> None:
        nonlocal close_calls
        close_calls += 1

    def abort_fn() -> None:
        nonlocal abort_calls, session_poisoned
        abort_calls += 1
        session_poisoned = False

    downloader.download_with_retries(
        config,
        dry_run=False,
        snapshot_fn=snapshot_fn,
        sleep_fn=lambda delay: None,
        close_session_fn=close_fn,
        abort_xet_session_fn=abort_fn,
    )

    assert close_calls == 1
    assert abort_calls == 1


def assert_unlimited_xet_retry_recovers(
    tmp_path: Path,
    error: Exception,
) -> None:
    """Assert retry cleanup, failover, and resumable recovery."""

    config = make_config(
        tmp_path,
        retry_attempts=0,
        transport="xet",
    )
    calls = 0
    events: list[str] = []
    manager = SimpleNamespace(
        prepare_attempt=lambda: "allowed-0.1倍",
    )

    def failover() -> str:
        events.append("failover")
        return "next-0.1倍"

    manager.failover = failover

    def snapshot_fn(**kwargs: Any) -> str:
        nonlocal calls
        del kwargs
        calls += 1
        if calls == 1:
            raise error
        return str(tmp_path)

    result = downloader.download_with_retries(
        config,
        dry_run=False,
        snapshot_fn=snapshot_fn,
        sleep_fn=lambda delay: None,
        close_session_fn=lambda: events.append("close_http"),
        abort_xet_session_fn=lambda: events.append("abort_xet"),
        node_manager=manager,
    )

    assert result == str(tmp_path)
    assert calls == 2
    assert events == ["close_http", "abort_xet", "failover"]


def test_xet_session_is_aborted_before_mihomo_failover(
    tmp_path: Path,
) -> None:
    """Reset the failed transport before selecting a different node."""

    assert_unlimited_xet_retry_recovers(
        tmp_path,
        httpx.ConnectError("proxy connection failed"),
    )


def test_unlimited_retry_recovers_from_signed_xet_cdn_403(
    tmp_path: Path,
) -> None:
    """Refresh Xet state after an expired signed Xorb request."""

    assert_unlimited_xet_retry_recovers(
        tmp_path,
        RuntimeError(XET_SIGNED_CDN_403_MESSAGE),
    )


def test_unlimited_retry_recovers_from_closed_client(tmp_path: Path) -> None:
    """Reproduce the Omni-iEEG HTTPX error after a TLS disconnect."""

    client = httpx.Client(trust_env=False)
    client.close()
    with pytest.raises(RuntimeError, match="client has been closed") as exc:
        client.get("https://example.test/")
    assert_unlimited_xet_retry_recovers(tmp_path, exc.value)


def test_repeated_unknown_failure_returns_stop_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify the service exit status with unlimited network attempts."""

    config = replace(
        make_config(tmp_path, retry_attempts=0),
        retry_base_delay=0.001,
        retry_max_delay=0.001,
    )
    attempts = 0

    def fail_snapshot(*_args: object) -> str:
        """Fail without providing evidence of a transport problem."""

        nonlocal attempts
        attempts += 1
        if attempts > 5:
            raise AssertionError("unexpected sixth snapshot attempt")
        raise RuntimeError("opaque provider failure")

    monkeypatch.setattr(
        downloader, "load_config_from_environment", lambda: config
    )
    monkeypatch.setattr(
        downloader, "configure_diagnostics", lambda *_: tmp_path / "log"
    )
    monkeypatch.setattr(downloader, "configure_http_client", lambda _: None)
    monkeypatch.setattr(downloader, "get_token", lambda: None)
    monkeypatch.setattr(downloader, "call_snapshot", fail_snapshot)

    assert downloader.main() == 1
    assert attempts == 5
    assert "queue stopped after 5 identical" in capsys.readouterr().err


def test_unlimited_retry_recovers_from_httpx_decoding_error(
    tmp_path: Path,
) -> None:
    """Retry the Brotli response failure observed in the LibriBrain log."""

    decoder_cause = ValueError(
        "decoder process called after accepting the response body"
    )
    decoding_error = httpx.DecodingError(
        "brotli: decoder process called with data when "
        "'can_accept_more_data()' is False"
    )
    decoding_error.__cause__ = decoder_cause

    assert_unlimited_xet_retry_recovers(tmp_path, decoding_error)


def test_signed_xet_cdn_403_is_not_generic_http_retry() -> None:
    """Restrict signed-Xorb recovery to the native Xet transport."""

    error = RuntimeError(XET_SIGNED_CDN_403_MESSAGE)

    assert downloader.is_retryable_download_error(error, "xet")
    assert not downloader.is_retryable_download_error(error, "http")


@pytest.mark.parametrize(
    "storage_url",
    (
        "https://us.gcp.cdn.hf.co/xet-bridge-us/owner/repo/hash",
        "https://transfer.xethub.hf.co/xorbs/default/hash",
    ),
)
def test_signed_xet_storage_hosts_are_retried(
    storage_url: str,
) -> None:
    """Retry signed reconstruction failures from every Xet storage host."""

    error = RuntimeError(
        f"{XET_SIGNED_STORAGE_403_PREFIX}{storage_url}"
    )

    assert downloader.is_retryable_download_error(error, "xet")


def test_structured_signed_xet_storage_403_is_retried() -> None:
    """Prefer signed-storage recovery over a generic terminal 403."""

    storage_url = (
        "https://transfer.xethub.hf.co/xorbs/default/hash"
    )
    request = httpx.Request("GET", storage_url)
    response = httpx.Response(403, request=request)
    error = HfHubHTTPError(
        f"{XET_SIGNED_STORAGE_403_PREFIX}{storage_url}",
        response=response,
    )

    assert downloader.is_retryable_download_error(error, "xet")


def test_xet_api_permission_403_stays_terminal() -> None:
    """Do not confuse Hub authorization with signed CDN expiration."""

    error = RuntimeError(
        "Request error: HTTP status client error (403 Forbidden), "
        "domain: https://huggingface.co/api/datasets/owner/dataset/"
        "xet-read-token/main"
    )

    assert not downloader.is_retryable_download_error(error, "xet")


def test_retry_continues_when_xet_session_reset_fails(
    tmp_path: Path,
) -> None:
    """Do not replace a retryable transfer failure with cleanup failure."""

    config = make_config(tmp_path, transport="xet")
    calls = 0

    def snapshot_fn(**kwargs: Any) -> str:
        nonlocal calls
        del kwargs
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("proxy connection failed")
        return str(tmp_path)

    def abort_fn() -> None:
        raise RuntimeError("cleanup failed")

    result = downloader.download_with_retries(
        config,
        dry_run=False,
        snapshot_fn=snapshot_fn,
        sleep_fn=lambda delay: None,
        close_session_fn=lambda: None,
        abort_xet_session_fn=abort_fn,
    )

    assert result == str(tmp_path)
    assert calls == 2


def test_repeated_server_errors_trigger_node_failover(
    tmp_path: Path,
) -> None:
    """Keep one 5xx on-node, then rotate after a repeated server failure."""

    config = make_config(tmp_path)
    calls = 0
    manager = SimpleNamespace(
        prepare_attempt=lambda: "allowed-0.1倍",
        failover_calls=0,
    )

    def failover() -> str:
        manager.failover_calls += 1
        return "next-0.1倍"

    manager.failover = failover

    def snapshot_fn(**kwargs: Any) -> str:
        nonlocal calls
        del kwargs
        calls += 1
        if calls <= 2:
            raise hub_error(503)
        return str(tmp_path)

    downloader.download_with_retries(
        config,
        dry_run=False,
        snapshot_fn=snapshot_fn,
        sleep_fn=lambda delay: None,
        close_session_fn=lambda: None,
        node_manager=manager,
    )

    assert manager.failover_calls == 1


@pytest.mark.parametrize("status_code", [401, 403, 404, 407])
def test_terminal_http_status_is_not_retried(status_code: int) -> None:
    """Fail immediately for authentication and missing-resource errors."""

    error = hub_error(status_code)
    assert not downloader.is_retryable_download_error(error, "http")
    assert not downloader.is_retryable_download_error(error, "xet")


@pytest.mark.parametrize("status_code", [408, 425, 429, 500, 502, 599])
def test_transient_http_status_is_retried(status_code: int) -> None:
    """Retry throttling, timeout, and server-side HTTP responses."""

    error = hub_error(status_code)
    assert downloader.is_retryable_download_error(error, "http")


def test_proxy_authentication_error_stays_terminal() -> None:
    """Do not retry a proxy until its invalid credentials change."""

    error = RuntimeError("407 Proxy Authentication Required")
    assert not downloader.is_retryable_download_error(error, "xet")


def test_filesystem_error_is_not_retried() -> None:
    """Do not hide destination or disk errors behind network retries."""

    error = OSError("no space left on device")
    assert not downloader.is_retryable_download_error(error, "http")


def test_xet_requires_installed_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject Xet mode when the optional transport is unavailable."""

    monkeypatch.setattr(
        downloader.importlib.util,
        "find_spec",
        lambda name: None,
    )

    with pytest.raises(RuntimeError, match="requires hf_xet"):
        downloader.ensure_transport_available("xet")


def test_authentication_status_never_returns_token() -> None:
    """Report token presence without returning credential material."""

    token = "hf_secret_value"
    status = downloader.authentication_status(token)

    assert status == "configured"
    assert token not in status


def test_verification_rejects_pending_files() -> None:
    """Reject an apparently successful snapshot with pending files."""

    record = SimpleNamespace(
        filename="large.fif",
        file_size=100,
        will_download=True,
    )

    with pytest.raises(
        downloader.IncompleteSnapshotVerificationError,
        match="1 pending files",
    ):
        downloader.verify_complete([record])


def test_unlimited_retry_redownloads_incomplete_snapshot(
    tmp_path: Path,
) -> None:
    """Repeat the download when post-download verification is incomplete."""

    config = make_config(
        tmp_path,
        retry_attempts=0,
        transport="xet",
    )
    download_calls = 0
    verification_calls = 0
    resets: list[str] = []

    def snapshot_fn(**kwargs: Any) -> str | list[Any]:
        nonlocal download_calls, verification_calls
        if kwargs["dry_run"]:
            verification_calls += 1
            return [
                SimpleNamespace(
                    filename="large.fif",
                    file_size=100,
                    will_download=verification_calls == 1,
                )
            ]
        download_calls += 1
        return str(tmp_path)

    def validate(result: str | list[Any]) -> None:
        downloader.verify_download_result(
            config,
            result,
            snapshot_fn,
        )

    result = downloader.download_with_retries(
        config,
        dry_run=False,
        snapshot_fn=snapshot_fn,
        sleep_fn=lambda _delay: None,
        close_session_fn=lambda: resets.append("http"),
        abort_xet_session_fn=lambda: resets.append("xet"),
        result_validator=validate,
    )

    assert result == str(tmp_path)
    assert download_calls == 2
    assert verification_calls == 2
    assert resets == ["http", "xet"]


def test_retry_delay_is_capped(tmp_path: Path) -> None:
    """Cap exponential retry delays at the configured maximum."""

    config = replace(make_config(tmp_path), retry_max_delay=300.0)

    assert downloader.retry_delay(config, 1) == 5.0
    assert downloader.retry_delay(config, 2) == 10.0
    assert downloader.retry_delay(config, 3) == 20.0
    assert downloader.retry_delay(config, 4) == 40.0
    assert downloader.retry_delay(config, 5) == 80.0
    assert downloader.retry_delay(config, 7) == 300.0
    assert downloader.retry_delay(config, 8) == 300.0
    assert downloader.retry_delay(config, 10_000) == 300.0


def test_help_reports_balanced_defaults() -> None:
    """Document required inputs and portable operational defaults."""

    result = run_script("--help")

    assert result.returncode == 0
    assert "Default: 1" in result.stdout
    assert "Default: 300" in result.stdout
    assert "File transport: http or xet" in result.stdout
    assert "Default: xet" in result.stdout
    assert "Default: 127.0.0.1" in result.stdout
    assert "MIHOMO_CONTROLLER is set" in result.stdout
    assert "discover the selector" in result.stdout
    assert "--repo REPO_ID --dest PATH" in result.stdout
    assert "pnpl/LibriBrain" not in result.stdout
    assert "7893" not in result.stdout


def test_explicit_proxy_replaces_all_ambient_proxy_routes(
    tmp_path: Path,
) -> None:
    """Route HTTPX and native Xet through the same explicit proxy."""

    environment = proxy_probe_environment(tmp_path)
    environment["ALL_PROXY"] = "socks5://127.0.0.1:12891"
    environment["all_proxy"] = "socks5://127.0.0.1:12891"
    environment["NO_PROXY"] = "huggingface.co"
    environment["no_proxy"] = "us.aws.cdn.hf.co"
    result = run_script(
        "--repo",
        "owner/dataset",
        "--dest",
        str((tmp_path / "dataset").resolve()),
        "--proxy-port",
        "7893",
        "--mihomo-controller",
        "http://127.0.0.1:9091",
        "--mihomo-speed-test-url",
        "https://example.com/large.bin",
        env=environment,
    )

    assert result.returncode == 0
    proxy_url = "http://127.0.0.1:7893"
    for variable in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        assert f"{variable}={proxy_url}" in result.stdout
    assert "NO_PROXY=unset" in result.stdout
    assert "no_proxy=unset" in result.stdout


def test_no_proxy_clears_all_ambient_proxy_routes(
    tmp_path: Path,
) -> None:
    """Clear uppercase and lowercase proxy routes in direct mode."""

    environment = proxy_probe_environment(tmp_path)
    for variable in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        environment[variable] = "http://ambient.example:8080"
    result = run_script(
        "--repo",
        "owner/dataset",
        "--dest",
        str((tmp_path / "dataset").resolve()),
        "--no-proxy",
        env=environment,
    )

    assert result.returncode == 0
    for variable in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        assert f"{variable}=unset" in result.stdout


def test_xet_uses_adaptive_concurrency_with_documented_range_default(
    tmp_path: Path,
) -> None:
    """Avoid pinning Xet's adaptive controller to a low fixed value."""

    environment = proxy_probe_environment(tmp_path)
    environment["HF_XET_FIXED_DOWNLOAD_CONCURRENCY"] = "2"
    result = run_script(
        "--repo",
        "owner/dataset",
        "--dest",
        str((tmp_path / "dataset").resolve()),
        env=environment,
    )

    assert result.returncode == 0
    assert "Xet ranges    : 16" in result.stdout
    assert "HF_XET_NUM_CONCURRENT_RANGE_GETS=16" in result.stdout
    assert "HF_XET_FIXED_DOWNLOAD_CONCURRENCY=unset" in result.stdout
    assert (
        "HF_XET_CLIENT_ENABLE_ADAPTIVE_CONCURRENCY=1"
        in result.stdout
    )


@pytest.mark.parametrize(
    ("ranking_arguments", "ranking_enabled"),
    [
        (
            (
                "--mihomo-controller",
                "http://127.0.0.1:9091",
                "--mihomo-group",
                "download",
                "--mihomo-probe-timeout",
                "unused",
            ),
            False,
        ),
        (
            (
                "--mihomo-controller",
                "http://127.0.0.1:9091",
                "--mihomo-speed-test-url",
                "https://example.com/large.bin",
            ),
            True,
        ),
        (
            (
                "--mihomo-controller",
                "http://127.0.0.1:9091",
                "--mihomo-group",
                "download",
                "--mihomo-speed-test-url",
                "https://example.com/large.bin",
            ),
            True,
        ),
    ],
)
def test_mihomo_ranking_is_required_and_marker_is_optional(
    tmp_path: Path,
    ranking_arguments: tuple[str, ...],
    ranking_enabled: bool,
) -> None:
    """Require speed tests regardless of the selected group."""

    result = run_script(
        "--repo",
        "owner/dataset",
        "--dest",
        str((tmp_path / "dataset").resolve()),
        "--proxy-port",
        "7893",
        *ranking_arguments,
        env=python_stub_environment(tmp_path),
    )
    if not ranking_enabled:
        assert result.returncode != 0
        assert "--mihomo-speed-test-url" in result.stderr
        return

    assert result.returncode == 0
    assert "Proxy         : http://127.0.0.1:7893" in result.stdout
    assert ("Mihomo API" in result.stdout) is ranking_enabled
    if ranking_enabled:
        assert "Node filter  : all direct nodes" in result.stdout
        if "--mihomo-group" in ranking_arguments:
            assert "Mihomo group : download" in result.stdout
        else:
            assert "Mihomo group" not in result.stdout


def test_mihomo_environment_and_cli_precedence(tmp_path: Path) -> None:
    """Use environment overrides and prefer explicit CLI values."""

    environment = python_stub_environment(tmp_path)
    environment["MIHOMO_CONTROLLER"] = "http://127.0.0.1:9090"
    environment["MIHOMO_GROUP"] = "environment-group"
    result = run_script(
        "--repo",
        "owner/dataset",
        "--dest",
        str((tmp_path / "dataset").resolve()),
        "--proxy-port",
        "7893",
        "--mihomo-controller",
        "http://127.0.0.1:9091",
        "--mihomo-speed-test-url",
        "https://example.com/large.bin",
        env=environment,
    )

    assert result.returncode == 0
    assert "Mihomo API   : http://127.0.0.1:9091" in result.stdout
    assert "Mihomo group : environment-group" in result.stdout


@pytest.mark.parametrize(
    ("arguments", "expected_error"),
    [
        (("--dest",), "--dest requires a value"),
        (("--dest", "/tmp/test"), "--repo is required"),
        (("--repo", "owner/dataset"), "--dest is required"),
        (("--repo", "owner/dataset", "--dest", "relative/path"),
         "--dest must be an absolute path"),
        (("--repo", "owner/dataset", "--dest", "/tmp/test",
          "--transport", "bad"),
         "--transport must be http or xet"),
        (("--repo", "owner/dataset", "--dest", "/tmp/test",
          "--max-workers", "0"),
         "--max-workers must be a positive integer"),
        (("--repo", "owner/dataset", "--dest", "/tmp/test",
          "--timeout", "none"),
         "--timeout must be a positive integer"),
        (("--repo", "owner/dataset", "--dest", "/tmp/test",
          "--retry-attempts", "-1"),
         "--retry-attempts must be a non-negative integer"),
        (("--repo", "owner/dataset", "--dest", "/tmp/test",
          "--proxy-scheme", "ftp"),
         "--proxy-scheme must be http, https, socks5, or socks5h"),
        (("--repo", "owner/dataset", "--dest", "/tmp/test",
          "--proxy-port", "65536", "--proxy-host", "localhost"),
         "--proxy-port must not exceed 65535"),
        (("--repo", "owner/dataset", "--dest", "/tmp/test",
          "--proxy-host", "localhost"),
         "--proxy-port is required when proxying is enabled"),
        (("--repo", "owner/dataset", "--dest", "/tmp/test",
          "--proxy-port", "7893", "--mihomo-speed-test-url",
          "https://example.com/large.bin"),
         "Set --mihomo-controller or MIHOMO_CONTROLLER"),
        (("--repo", "owner/dataset", "--dest", "/tmp/test",
          "--proxy-port", "7893", "--mihomo-controller", "ftp://bad",
          "--mihomo-speed-test-url", "https://example.com/large.bin"),
         "--mihomo-controller must be an HTTP or HTTPS URL"),
        (("--unknown",), "Unknown option: --unknown"),
    ],
)
def test_invalid_shell_arguments_fail_before_download(
    arguments: tuple[str, ...],
    expected_error: str,
) -> None:
    """Reject invalid CLI arguments before filesystem or network work."""

    result = run_script(*arguments)

    assert result.returncode == 1
    assert expected_error in result.stderr


@pytest.mark.parametrize(
    "error",
    [
        socket.gaierror("temporary DNS failure"),
        ConnectionResetError("connection reset"),
        ConnectionRefusedError("connection refused"),
        BrokenPipeError("broken pipe"),
        ssl.SSLError("TLS EOF"),
        urllib.error.URLError("name resolution failure"),
        httpx.ReadError("unexpected EOF"),
    ],
)
def test_all_standard_network_errors_are_retried(
    error: BaseException,
) -> None:
    """Recognize standard DNS, socket, TLS, URL, and HTTPX failures."""

    assert downloader.is_retryable_download_error(error, "http")


def test_incomplete_snapshot_without_explicit_cause_is_retried() -> None:
    """Retry the Hub incomplete-snapshot wrapper on its own."""

    error = IncompleteSnapshotError("incomplete", "/tmp/dataset")
    assert downloader.is_retryable_download_error(error, "http")


def test_dry_run_wrapper_without_explicit_cause_is_retried() -> None:
    """Retry the Hub metadata wrapper when no lower cause is retained."""

    assert downloader.is_retryable_download_error(
        DryRunError("metadata request failed"),
        "http",
    )


@pytest.mark.parametrize(
    "message",
    [
        "reqwest error sending request",
        "CAS service channel closed",
        "transport unexpected EOF",
        "DNS dispatch failure",
        "proxy tunnel stream closed",
        "TLS handshake failure",
        "server disconnected while reading response",
        "HTTP2 error reading a body",
        (
            "Task error: File reconstruction error: CAS Client Error: "
            "Format error: I/O error: error decoding response body"
        ),
    ],
)
def test_xet_network_wrapper_messages_are_retried(message: str) -> None:
    """Recognize common native Xet network failure messages."""

    assert downloader.is_retryable_download_error(
        RuntimeError(message),
        "xet",
    )


def test_unlimited_retries_include_xet_runtime_wrappers(
    tmp_path: Path,
) -> None:
    """Keep retrying wrapped Xet failures when the attempt limit is zero."""

    config = make_config(
        tmp_path,
        retry_attempts=0,
        transport="xet",
    )
    failures = [
        (
            "Task error: File reconstruction error: CAS Client Error: "
            "Format error: I/O error: error decoding response body"
        ),
        "proxy tunnel stream closed",
        "TLS handshake failure",
    ]
    manager = SimpleNamespace(
        prepare_attempt=lambda: "allowed-0.1倍",
        failover_calls=0,
    )

    def failover() -> str:
        manager.failover_calls += 1
        return "next-0.1倍"

    manager.failover = failover
    calls = 0

    def snapshot_fn(**kwargs: Any) -> str:
        nonlocal calls
        del kwargs
        calls += 1
        if failures:
            raise RuntimeError(failures.pop(0))
        return str(tmp_path)

    result = downloader.download_with_retries(
        config,
        dry_run=False,
        snapshot_fn=snapshot_fn,
        sleep_fn=lambda delay: None,
        close_session_fn=lambda: None,
        node_manager=manager,
    )

    assert result == str(tmp_path)
    assert calls == 4
    assert manager.failover_calls == 3


@pytest.mark.parametrize("dry_run", [False, True])
def test_hub_skips_only_unindexed_matching_lfs_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dry_run: bool
) -> None:
    """Bypass SHA256 fallback while preserving Hub revision handling."""
    from glob import escape

    from huggingface_hub._local_folder import write_download_metadata

    config = make_config(tmp_path)
    unindexed = "eeg[2]*.bin"
    indexed = "eeg2.bin"
    for name in (unindexed, indexed):
        (tmp_path / name).write_bytes(b"xyz")
    write_download_metadata(tmp_path, indexed, "old", "old-etag")
    info = SimpleNamespace(
        sha="a" * 40,
        siblings=[
            SimpleNamespace(rfilename=name, size=3, lfs=object())
            for name in (unindexed, indexed, "missing.bin")
        ],
    )
    monkeypatch.setattr(
        downloader.HfApi, "dataset_info", lambda *args, **kwargs: info
    )
    calls = []

    def snapshot(**kwargs: Any) -> str | list[Any]:
        """Capture the native snapshot request before transfer."""
        calls.append(kwargs)
        return [] if dry_run else str(tmp_path)

    monkeypatch.setattr(downloader, "snapshot_download", snapshot)
    downloader.call_snapshot(config, dry_run, None)
    assert calls[0]["ignore_patterns"] == [escape(unindexed)]
    assert calls[0]["revision"] == info.sha
    assert calls[0]["dry_run"] is dry_run
    (tmp_path / unindexed).write_bytes(b"x")
    with pytest.raises(FileExistsError, match="expected 3"):
        downloader.call_snapshot(config, dry_run, None)
    assert len(calls) == 1
