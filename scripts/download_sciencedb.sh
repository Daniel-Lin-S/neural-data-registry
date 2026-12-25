#!/usr/bin/env bash
# Download a versioned ScienceDB archive into an absolute destination.
# Run with --help for proxy, retry and verification options.
set -Eeuo pipefail

readonly PROVIDER_LABEL="ScienceDB"
readonly PROVIDER_DEFAULT_ENDPOINT="https://www.scidb.cn/api"
readonly PROVIDER_REPO_HELP="ScienceDB dataset ID/version, e.g. ID/V2."
readonly PROVIDER_SUPPORTS_EXCLUDE=1
readonly PROVIDER_RESUME_MESSAGE="Transfers resume from sibling .part files."
readonly PROVIDER_PYTHON_MODULE="download_sciencedb.py"
PROVIDER_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
readonly PROVIDER_SCRIPT_DIR
source "${PROVIDER_SCRIPT_DIR}/download_provider_common.sh"
