#!/usr/bin/env bash
set -euo pipefail

resolution="${1:-1920x1080x24}"
if (($# > 0)); then
    shift
fi

exec xvfb-run -a -s "-screen 0 ${resolution}" python -m pytest "$@"
