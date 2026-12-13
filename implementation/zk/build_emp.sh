#!/usr/bin/env bash
# Fetch and build the emp-toolkit libraries the key proof uses (emp-tool, emp-ot; emp-zk is not needed), at the
# commits this code was built and tested with, into PREFIX (default /opt/emp), as static position-independent libs.
# Usage: implementation/zk/build_emp.sh [PREFIX]
set -euo pipefail
PREFIX="${1:-/opt/emp}"
SRC="$(mktemp -d)"
trap 'rm -rf "$SRC"' EXIT
declare -A REV=([emp-tool]=a86af26cce26081565f66f76508a75358c6d54ba [emp-ot]=5215f259f9fddac0f05f98b858ec056fa5d8d6e9)
for r in emp-tool emp-ot; do
    git clone -q https://github.com/emp-toolkit/$r "$SRC/$r"
    git -C "$SRC/$r" checkout -q "${REV[$r]}"
    cmake -S "$SRC/$r" -B "$SRC/$r/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_PREFIX_PATH="$PREFIX" -DEMP_TOOL_BUILD_TESTS=OFF -DEMP_OT_BUILD_TESTS=OFF >/dev/null
    cmake --build "$SRC/$r/build" -j"$(nproc)" >/dev/null
    cmake --install "$SRC/$r/build" >/dev/null
    echo "installed $r ${REV[$r]} to $PREFIX"
done
