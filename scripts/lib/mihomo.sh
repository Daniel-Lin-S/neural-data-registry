# Shared validation for standalone downloaders. Direct mode needs no ranking.
# Only an explicit CLI flag may expand the pool.
unset DOWNLOAD_MIHOMO_ALLOW_UNRESTRICTED_FALLBACK
readonly ENV_MIHOMO_CONTROLLER="${MIHOMO_CONTROLLER-}"
readonly ENV_MIHOMO_GROUP="${MIHOMO_GROUP-}"
MIHOMO_CONTROLLER=""
MIHOMO_GROUP=""

validate_mihomo()
{
    if [[ "$USE_PROXY" == 1 ]]; then
        MIHOMO_CONTROLLER="${MIHOMO_CONTROLLER:-$ENV_MIHOMO_CONTROLLER}"
        MIHOMO_GROUP="${MIHOMO_GROUP:-$ENV_MIHOMO_GROUP}"
    fi
    if [[ "$USE_PROXY" == 1 || -n "$MIHOMO_CONTROLLER" ||
          -n "$MIHOMO_GROUP" || -n "$MIHOMO_NODE_MARKER" ||
          -n "$MIHOMO_SPEED_TEST_URL" ]]; then
        [[ -n "$MIHOMO_SPEED_TEST_URL" ]] \
            || fail "Proxy selection requires --mihomo-speed-test-url."
        [[ "${USE_PROXY}" == "1" ]] \
            || fail "Mihomo ranking requires --proxy-port."
        [[ -n "${MIHOMO_CONTROLLER}" ]] \
            || fail "Set --mihomo-controller or MIHOMO_CONTROLLER for ranking."
        [[ "${1-}" == "snapshot" ||
           "${MAX_WORKERS}" == "1" ]] \
            || fail "Mihomo ranking requires --max-workers 1."
        [[ "${MIHOMO_CONTROLLER}" =~ ^https?://[^[:space:]]+$ ]] \
            || fail "--mihomo-controller must be an HTTP or HTTPS URL."
        [[ "${MIHOMO_SPEED_TEST_URL}" =~ ^https://[^[:space:]]+$ ]] \
            || fail "--mihomo-speed-test-url must be an HTTPS URL."
        is_positive_integer "${MIHOMO_PROBE_TIMEOUT}" \
            || fail "--mihomo-probe-timeout must be a positive integer."
        MIHOMO_ENABLED=1
    fi
}
