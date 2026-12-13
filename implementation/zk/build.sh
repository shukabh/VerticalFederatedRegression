#!/usr/bin/env bash
# Build the zk_native Python extension (key well-formedness proof).
# Needs emp-tool / emp-ot installed (zk/build_emp.sh, default prefix /opt/emp) and OpenFHE 1.5.1 (default
# /opt/openfhe-1.5.1; only the test/benchmark harness OfheCtx uses it).
# Usage: implementation/zk/build.sh [OPENFHE_PREFIX] [EMP_PREFIX]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OFHE="${1:-${OPENFHE_PREFIX:-/opt/openfhe-1.5.1}}"
EMP="${2:-${EMP_PREFIX:-/opt/emp}}"
PY="${PYTHON:-python3}"
EXT="$($PY -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
PYINC="$($PY -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
PBINC="$($PY -c 'import pybind11; print(pybind11.get_include())')"
INC="$OFHE/include/openfhe"
OUT="$HERE/zk_native$EXT"
B="$(mktemp -d)"
trap 'rm -rf "$B"' EXIT
CXX="${CXX:-g++}"
COMMON=(-O3 -march=native -fPIC -Wno-deprecated-declarations -Wno-ignored-attributes)
# emp needs C++20; the OpenFHE harness is compiled as its own translation unit
$CXX "${COMMON[@]}" -std=c++20 -I"$EMP/include" -c "$HERE/native/zk_proto.cpp" -o "$B/zk_proto.o" &
$CXX "${COMMON[@]}" -std=c++20 -c "$HERE/native/zk_common.cpp" -o "$B/zk_common.o" &
$CXX "${COMMON[@]}" -std=c++17 -fopenmp -I"$INC" -I"$INC/core" -I"$INC/pke" -I"$INC/binfhe" -I"$INC/cereal" \
    -c "$HERE/native/zk_ofhe.cpp" -o "$B/zk_ofhe.o" &
$CXX "${COMMON[@]}" -std=c++20 -I"$PYINC" -I"$PBINC" -c "$HERE/native/zk_module.cpp" -o "$B/zk_module.o" &
for j in $(jobs -p); do wait "$j"; done
$CXX -shared -fopenmp "$B"/*.o -o "$OUT" \
    "$EMP/lib/libemp-ot.a" "$EMP/lib/libemp-tool.a" \
    -L"$OFHE/lib" -lOPENFHEpke -lOPENFHEcore -lssl -lcrypto -lpthread \
    -Wl,--disable-new-dtags -Wl,-rpath,"$OFHE/lib"
echo "built $OUT"
