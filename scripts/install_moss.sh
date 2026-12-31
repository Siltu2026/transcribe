#!/usr/bin/env bash
set -euo pipefail

# Install the native MOSS runtime and its public GGUF model for this project.
# Run from the repository root after creating .venv and installing requirements.txt.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_ROOT="${MOSS_BUILD_ROOT:-/tmp/moss-transcribe.cpp}"
MODEL_DIR="${ROOT}/models/moss"
REPO_URL="https://github.com/mudler/moss-transcribe.cpp.git"

for command_name in git; do
    if ! command -v "${command_name}" >/dev/null 2>&1; then
        echo "Missing '${command_name}'. Install it or ask the hosting provider to enable it." >&2
        exit 1
    fi
done

if [[ ! -x "${ROOT}/.venv/bin/python" ]]; then
    echo "Missing ${ROOT}/.venv/bin/python. Create the virtual environment and install requirements.txt first." >&2
    exit 1
fi

if [[ -x "${ROOT}/.venv/bin/cmake" ]]; then
    CMAKE_BIN="${ROOT}/.venv/bin/cmake"
elif command -v cmake >/dev/null 2>&1; then
    CMAKE_BIN="$(command -v cmake)"
else
    echo "Missing CMake. Install it in the venv with: .venv/bin/python -m pip install cmake" >&2
    exit 1
fi

find_compiler() {
    local configured="$1"
    shift
    local candidate

    if [[ -n "${configured}" ]]; then
        if command -v "${configured}" >/dev/null 2>&1; then
            command -v "${configured}"
            return 0
        fi
        echo "Configured compiler '${configured}' was not found in PATH." >&2
        return 1
    fi

    for candidate in "$@"; do
        if command -v "${candidate}" >/dev/null 2>&1; then
            command -v "${candidate}"
            return 0
        fi
    done
    return 1
}

if ! CC_BIN="$(find_compiler "${CC:-}" cc gcc clang)"; then
    echo "Missing a working C compiler (cc, gcc, or clang). Installing CMake in the venv does not install a compiler; ask the hosting provider to expose one in PATH, or build MOSS on a compatible machine and upload the runtime." >&2
    exit 1
fi

if ! CXX_BIN="$(find_compiler "${CXX:-}" c++ g++ clang++)"; then
    echo "Missing a working C++ compiler (c++, g++, or clang++). Installing CMake in the venv does not install a compiler; ask the hosting provider to expose one in PATH, or build MOSS on a compatible machine and upload the runtime." >&2
    exit 1
fi

if [[ ! -d "${BUILD_ROOT}/.git" ]]; then
    rm -rf "${BUILD_ROOT}"
    git clone --recursive "${REPO_URL}" "${BUILD_ROOT}"
else
    git -C "${BUILD_ROOT}" pull --ff-only
    git -C "${BUILD_ROOT}" submodule update --init --recursive
fi

# Older ggml revisions compute graph size by adding offsets to a null pointer.
# Zig's C compiler traps on that undefined operation at runtime. Use ggml's
# equivalent non-null base-pointer workaround so Zig-built MOSS can run.
GGML_SOURCE="${BUILD_ROOT}/third_party/ggml/src/ggml.c"
"${ROOT}/.venv/bin/python" - "${GGML_SOURCE}" <<'PY'
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
source = path.read_text(encoding="utf-8")
start_marker = "static size_t ggml_graph_nbytes("
start = source.find(start_marker)
if start < 0:
    raise SystemExit(f"Cannot find ggml_graph_nbytes in {path}")
end = source.find("\n}", start)
if end < 0:
    raise SystemExit(f"Cannot find end of ggml_graph_nbytes in {path}")
end += 2
function = source[start:end]

if "return nbytes - 1024;" in function:
    pass  # Upstream workaround is already present.
else:
    function, count = re.subn(
        r"(\bvoid\s*\*\s*p\s*=\s*)(?:0|NULL)\s*;",
        r"\1(char *) 1024;",
        function,
        count=1,
    )
    if count != 1 or "return nbytes;" not in function:
        raise SystemExit(f"Unexpected ggml_graph_nbytes implementation in {path}")
    function = function.replace("return nbytes;", "return nbytes - 1024;", 1)
    source = source[:start] + function + source[end:]
    path.write_text(source, encoding="utf-8")
    print("Applied ggml_graph_nbytes null-pointer workaround for Zig builds")
PY

"${CMAKE_BIN}" -S "${BUILD_ROOT}" -B "${BUILD_ROOT}/build" \
    -DCMAKE_C_COMPILER="${CC_BIN}" \
    -DCMAKE_CXX_COMPILER="${CXX_BIN}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG" \
    -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG" \
    -DMT_BUILD_TESTS=OFF
"${CMAKE_BIN}" --build "${BUILD_ROOT}/build" -j"$(nproc 2>/dev/null || echo 2)"

mkdir -p "${MODEL_DIR}"
install -m 0755 "${BUILD_ROOT}/build/moss-transcribe" "${MODEL_DIR}/moss-transcribe"

"${ROOT}/.venv/bin/hf" download \
    mudler/moss-transcribe.cpp-gguf \
    moss-transcribe-q5_k.gguf \
    --local-dir "${MODEL_DIR}"

"${MODEL_DIR}/moss-transcribe" info "${MODEL_DIR}/moss-transcribe-q5_k.gguf" >/dev/null
echo "MOSS installed under ${MODEL_DIR}"
