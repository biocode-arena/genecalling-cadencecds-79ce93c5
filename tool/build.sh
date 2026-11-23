#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$SCRIPT_DIR/build"
g++ -O3 -std=c++20 -march=native -fno-math-errno -pthread \
    -Wall -Wextra -Wno-unused-parameter \
    "$SCRIPT_DIR/src/main.cpp" \
    -o "$SCRIPT_DIR/build/cadencecds"
