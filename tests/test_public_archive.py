"""Exercise archive selection with in-memory DANDI and ScienceDB pages."""

import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

HELPERS = Path(__file__).resolve().parents[1] / "download_helpers"
sys.path.insert(0, str(HELPERS))
from download_dandi import assets
from download_http_manifest import HTTPFile, download_file_once, partial_path
from download_sciencedb import files
from public_archive import select_files

ENDPOINT = "https://example.org/api"
DATASET = "a" * 32
VERSION = "V2"
ASSET = "4ff056eb-a9b7-465b-a9d2-7e10c7be17d3"
EMPTY_MD5 = "md5:d41d8cd98f00b204e9800998ecf8427e"


@pytest.mark.parametrize("checksum", [None, EMPTY_MD5, "md5:" + "0" * 32])
def test_empty_manifest_file(tmp_path: Path, checksum: str | None) -> None:
    """Publish an empty placeholder only after any required checksum passes."""
    record = HTTPFile("ERP/.gitkeep", 0, ENDPOINT, checksum)
    config = SimpleNamespace(destination=str(tmp_path))
    target = tmp_path / record.relative_path

    def download() -> Path:
        """Fail if a zero-byte entry requests a network client."""
        return download_file_once(
            config, record, lambda: pytest.fail("Unexpected GET"), "archive"
        )

    if checksum not in (None, EMPTY_MD5):
        with pytest.raises(FileExistsError, match="checksum"):
            download()
        assert not target.exists()
        return
    assert download() == target
    assert target.read_bytes() == b""
    assert not partial_path(target).exists()
    assert download() == target


def test_dandi_pagination() -> None:
    """Keep pinned version and verify completeness across two pages."""

    def respond(method: str, url: str) -> httpx.Response:
        assert method == "GET"
        assert "/000574/versions/0.250815.1108/assets/" in url
        final = "?" in url
        item = {
            "asset_id": ASSET,
            "blob": ASSET,
            "zarr": None,
            "path": "b.nwb" if final else "a.nwb",
            "size": 18,
        }
        return httpx.Response(
            200,
            json={
                "results": [item],
                "count": 2,
                "next": None if final else url + "?page=2",
            },
        )

    entries = list(assets(respond, ENDPOINT, "000574/0.250815.1108", []))
    assert [entry.relative_path for entry in entries] == ["a.nwb", "b.nwb"]
    with pytest.raises(ValueError, match="duplicate"):
        select_files(entries * 2, [])
    with pytest.raises(ValueError, match="No downloadable"):
        select_files(entries, ["*.nwb"])


def test_sciencedb_exclusion() -> None:
    """Prune the excluded subtree while preserving checksums on raw files."""

    def respond(
        method: str, url: str, *, json: dict[str, object]
    ) -> httpx.Response:
        assert method == "POST"
        assert json["path"] == "/V2"
        index = json["lastIndex"]
        name = "sEEGprep" if index == 0 else "raw.edf"
        entry = {
            "id": DATASET,
            "datasetId": DATASET,
            "version": VERSION,
            "path": f"/V2/{name}",
            "fileName": name,
            "index": index,
            "parentFileCount": 2,
            "dir": index == 0,
            "md5": "b" * 32,
            "size": 32,
        }
        return httpx.Response(200, json={"code": 20000, "data": [entry]})

    result = list(files(respond, ENDPOINT, DATASET + "/V2", ["sEEGprep/*"]))
    assert [entry.relative_path for entry in result] == ["raw.edf"]
    assert result[0].checksum == "md5:" + "b" * 32
