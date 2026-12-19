#!/usr/bin/env sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
if [ ! -x .venv/bin/python ]; then
  echo 'First run: python3.12 tools/setup_environment.py'
  exit 1
fi
exec .venv/bin/python -m basketball_ai --port 8780 --open-browser
