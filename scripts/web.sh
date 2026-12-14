#!/usr/bin/env bash
# Запуск локальной страницы из любого каталога.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/lib/common.sh
PY="$(resolve_python)"
if ! "$PY" -c 'import aiohttp' 2>/dev/null; then
  echo "Для веб-интерфейса установите aiohttp: uv pip install --python $PY 'aiohttp>=3.10,<4'" >&2
  exit 1
fi
exec "$PY" -m tools.web_app "$@"
