#!/usr/bin/env bash

set -euo pipefail

# ----------------------------------------------------------------------
# 1. Parse arguments
# ----------------------------------------------------------------------
build_type="Release"
extra_flags=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --debug)
            build_type="Debug"
            extra_flags="-g -O0 -fno-omit-frame-pointer -fno-optimize-sibling-calls -fno-inline"
            shift
            ;;
        *)
            echo "Usage: $0 [--debug]" >&2
            exit 1
            ;;
    esac
done

# ----------------------------------------------------------------------
# 2. Paths and variables
# ----------------------------------------------------------------------
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="${script_dir}/../llama.cpp"
build_dir="${repo_root}/build"

# ----------------------------------------------------------------------
# 3. Assemble shared CMake options
# ----------------------------------------------------------------------
cmake_args=(
    -G Ninja
    -S "${repo_root}"
    -B "${build_dir}"
    -D CMAKE_BUILD_TYPE="${build_type}"
    -D GGML_CUDA=ON
    -D CMAKE_CUDA_ARCHITECTURES=89
    -D LLAMA_BUILD_COMMON=ON
    -D LLAMA_BUILD_TOOLS=ON
    -D LLAMA_BUILD_SERVER=ON
)

[[ -n "${extra_flags}" ]] && cmake_args+=( -D CMAKE_CXX_FLAGS="${extra_flags}" )

# ----------------------------------------------------------------------
# 4. Enable GGML_DEBUG in Debug mode (auto-restored)
# ----------------------------------------------------------------------
pushd "${repo_root}" >/dev/null
rm -rf build
if [[ "${build_type}" == "Debug" ]]; then
    # sed -i 's/#define GGML_DEBUG 0/#define GGML_DEBUG 1/' ggml/src/ggml-impl.h
    :
elif [[ "${build_type}" == "Release" ]]; then
    # sed -i 's/#define GGML_DEBUG 1/#define GGML_DEBUG 0/' ggml/src/ggml-impl.h
    :
fi

# ----------------------------------------------------------------------
# 5. Configure and build
# ----------------------------------------------------------------------
cmake "${cmake_args[@]}"
cmake --build "${build_dir}"

echo -e "✔  Build finished: ${build_type}"
popd >/dev/null
