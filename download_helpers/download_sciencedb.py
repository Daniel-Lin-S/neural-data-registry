"""Download a public ScienceDB dataset with download_sciencedb.sh.

Input is DATASET_ID/VERSION from the dataset detail page and version list.
Each file tree page supplies parentFileCount, index, path, dir, id, size
and md5. Preserve the hierarchy below the version and verify file digests.
"""

import re
from collections.abc import Iterator
from fnmatch import fnmatchcase
from typing import Any

from download_http_manifest import HTTPFile, validate_checksum
from public_archive import Request, run

SOURCE = re.compile(r"([a-f0-9]{32})/(V[1-9][0-9]*)")
TREE = "/gin-sdb-filetree/public/file/childrenFileListByPath"
CONTENT = "https://china.scidb.cn/download?fileId="
PAGE_SIZE = 100
SUCCESS = 20000


def children(
    request: Request, endpoint: str, dataset: str, version: str, path: str
) -> Iterator[dict[str, Any]]:
    """Read contiguous file tree pages for one versioned directory."""
    offset = 0
    total = None
    while total is None or offset < total:
        response = request(
            "POST",
            endpoint + TREE,
            json={
                "dataSetId": dataset,
                "version": version,
                "path": path,
                "lastIndex": offset,
                "pageSize": PAGE_SIZE,
            },
        )
        payload = response.json()
        if payload["code"] != SUCCESS or not payload["data"]:
            raise ValueError(
                f"Missing ScienceDB listing for {path} at {offset}, "
                f"status {payload['code']}"
            )
        for entry in payload["data"]:
            if total is None:
                total = entry["parentFileCount"]
            if (
                entry["index"] != offset
                or entry["parentFileCount"] != total
                or offset >= total
                or entry["datasetId"] != dataset
                or entry["version"] != version
                or entry["path"].rsplit("/", 1) != [path, entry["fileName"]]
                or entry["fileName"] in ("", ".", "..")
            ):
                raise ValueError(f"Invalid child of {path} at index {offset}")
            offset += 1
            yield entry


def files(
    request: Request, endpoint: str, source: str, patterns: list[str]
) -> Iterator[HTTPFile]:
    """Traverse the published file tree and resolve public download URLs."""
    match = SOURCE.fullmatch(source)
    if not match:
        raise ValueError(f"Expected ScienceDB ID/VERSION, got {source!r}")
    dataset, version = match.groups()
    root = f"/{version}"
    pending = [root]
    visited = set()
    while pending:
        parent = pending.pop()
        if parent in visited:
            raise ValueError(f"Repeated ScienceDB directory {parent}")
        visited.add(parent)
        print(f"Listing {parent}")
        for item in children(request, endpoint, dataset, version, parent):
            path = item["path"].removeprefix(root + "/")
            if item["dir"]:
                if any(
                    fnmatchcase(path + "/", glob) and glob.endswith("/*")
                    for glob in patterns
                ):
                    print(f"Excluded directory {path}")
                    continue
                pending.append(item["path"])
                continue
            if not re.fullmatch(r"[a-f0-9]{24,32}", item["id"]):
                raise ValueError(f"Invalid ScienceDB file ID for {path}")
            digest = validate_checksum("md5:" + item["md5"], path)
            yield HTTPFile(path, item["size"], CONTENT + item["id"], digest)


if __name__ == "__main__":
    run("ScienceDB", files)
