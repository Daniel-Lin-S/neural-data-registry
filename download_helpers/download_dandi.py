"""Download a published DANDI version via scripts/download_dandi.sh.

Supply a Dandiset URL with version or ID/VERSION. The assets API lists
path, size in bytes, asset_id and storage type. Blob files are saved at
their DANDI paths. Zarr stores require a different transfer protocol.
"""

import re
from collections.abc import Iterator
from uuid import UUID

from download_http_manifest import HTTPFile
from public_archive import Request, run

SOURCE = re.compile(
    r"(?:https://(?:www\.)?dandiarchive\.org/dandiset/)?"
    r"([0-9]{6})/([0-9]+\.[0-9]+\.[0-9]+)/?"
)


def assets(
    request: Request, endpoint: str, source: str, _patterns: list[str]
) -> Iterator[HTTPFile]:
    """Yield all blob assets, checking pagination against DANDI's count."""
    match = SOURCE.fullmatch(source)
    if not match:
        raise ValueError(f"Expected a versioned Dandiset, got {source!r}")
    dataset, version = match.groups()
    root = f"{endpoint}/dandisets/{dataset}/versions/{version}/assets/"
    url = root
    seen = set()
    count = 0
    while url:
        if url in seen or url.split("?")[0] != root:
            raise ValueError(f"Unexpected DANDI pagination URL {url!r}")
        seen.add(url)
        page = request("GET", url).json()
        for item in page["results"]:
            if not item["blob"] or item["zarr"]:
                raise ValueError(f"Expected a blob for {item['path']!r}")
            asset = UUID(item["asset_id"])
            yield HTTPFile(
                item["path"],
                item["size"],
                f"{endpoint}/assets/{asset}/download/",
            )
            count += 1
        url = page["next"]
        if not url and count != page["count"]:
            raise ValueError(f"Expected {page['count']} assets, got {count}")


if __name__ == "__main__":
    run("DANDI", assets)
