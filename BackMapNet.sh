#!/usr/bin/env bash
#*************************************************************************
#
#   Program:    BackMapNet
#   File:       BackMapNet.sh
#   Function:   Starts the deployment with the active Python environment
#
#*************************************************************************
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${BACKMAPNET_PYTHON:-}" ]]; then
  BMN_PYTHON="$BACKMAPNET_PYTHON"
elif command -v python >/dev/null 2>&1; then
  BMN_PYTHON=python
else
  BMN_PYTHON=python3
fi
exec "$BMN_PYTHON" "$SCRIPT_DIR/backmapnet.py" "$@"
