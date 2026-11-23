#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 2 ]; then
    echo "Usage: $0 <genome.fna> <out.gff3> [threads]" >&2
    exit 1
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$SCRIPT_DIR/build/cadencecds"
if [ ! -x "$BIN" ]; then
    "$SCRIPT_DIR/build.sh"
fi
THREADS="${3:-1}"
exec "$BIN" "$1" "$2" "$THREADS"
