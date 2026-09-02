#!/usr/bin/env bash
set -euo pipefail

version="${1:-v4}"
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base_commit="3af988fabcf79fd81f8720505e684d2aa5bfc786"

case "$version" in
    v1) patch_name="decode-priority.patch" ;;
    v2) patch_name="decode-priority-v2.patch" ;;
    v4) patch_name="decode-priority-v4.patch" ;;
    *)
        echo "Unsupported version: $version" >&2
        echo "Choose one of: v1, v2, v4" >&2
        exit 2
        ;;
esac

source_dir="${2:-$project_dir/llama.cpp-$version}"
build_dir="$source_dir/build"
patch_file="$project_dir/$patch_name"

for command_name in git cmake ninja nvcc; do
    if ! command -v "$command_name" >/dev/null 2>&1; then
        echo "Missing required command: $command_name" >&2
        exit 1
    fi
done

if [[ ! -f "$patch_file" ]]; then
    echo "Patch not found: $patch_file" >&2
    exit 1
fi

if [[ -e "$source_dir" ]]; then
    echo "Refusing to overwrite existing path: $source_dir" >&2
    echo "Choose a new destination as the second argument." >&2
    exit 1
fi

echo "Cloning the pinned llama.cpp source..."
git clone https://github.com/ggml-org/llama.cpp.git "$source_dir"
git -C "$source_dir" checkout --detach "$base_commit"

echo "Checking and applying $patch_name..."
git -C "$source_dir" apply --check "$patch_file"
git -C "$source_dir" apply "$patch_file"

echo "Configuring an SM70 release build..."
cmake -S "$source_dir" -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DLLAMA_BUILD_SERVER=ON

echo "Building llama-server..."
cmake --build "$build_dir" --target llama-server -j "$(nproc)"

server_bin="$build_dir/bin/llama-server"
if [[ ! -x "$server_bin" ]]; then
    echo "Build completed but llama-server was not found at $server_bin" >&2
    exit 1
fi

echo
echo "Installed $version successfully."
echo "Binary: $server_bin"
echo "Verify: $server_bin --help"
if [[ "$version" == "v4" ]]; then
    echo "V4 runtime switch: GGML_CUDA_VOLTA_MOE_GPU_ROUTE=1"
fi
