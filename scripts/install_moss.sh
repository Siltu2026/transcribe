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

if ! command -v c++ >/dev/null 2>&1 && ! command -v g++ >/dev/null 2>&1; then
    echo "Missing a C++ compiler (c++ or g++). A venv cannot provide one; ask the host or build MOSS elsewhere." >&2
    exit 1
fi

if [[ ! -d "${BUILD_ROOT}/.git" ]]; then
    rm -rf "${BUILD_ROOT}"
    git clone --recursive "${REPO_URL}" "${BUILD_ROOT}"
else
    git -C "${BUILD_ROOT}" pull --ff-only
    git -C "${BUILD_ROOT}" submodule update --init --recursive
fi

"${CMAKE_BIN}" -S "${BUILD_ROOT}" -B "${BUILD_ROOT}/build" -DMT_BUILD_TESTS=OFF
"${CMAKE_BIN}" --build "${BUILD_ROOT}/build" -j"$(nproc 2>/dev/null || echo 2)"

mkdir -p "${MODEL_DIR}"
install -m 0755 "${BUILD_ROOT}/build/moss-transcribe" "${MODEL_DIR}/moss-transcribe"

"${ROOT}/.venv/bin/hf" download \
    mudler/moss-transcribe.cpp-gguf \
    moss-transcribe-q5_k.gguf \
    --local-dir "${MODEL_DIR}"

"${MODEL_DIR}/moss-transcribe" info "${MODEL_DIR}/moss-transcribe-q5_k.gguf" >/dev/null
echo "MOSS installed under ${MODEL_DIR}"
