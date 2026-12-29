"""Shared settings for versioned HTTPS reads from the NEMAR Data API.

Join a release ID and a v-prefixed version to BASE_URL. The release index
lists BIDS paths, byte lengths, checksums and bytes_url for individual files.
Use identity encoding for inclusive byte ranges against those URLs.
"""

BASE_URL = "https://data.nemar.org"
INDEX_NAME = "manifest.json"
RANGE_BYTES = 64 * 1024 * 1024
REQUEST_HEADERS = {"Accept-Encoding": "identity"}
