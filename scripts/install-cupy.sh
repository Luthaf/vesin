#!/usr/bin/env bash
# Install a matching cupy wheel for the local CUDA version.
# Does nothing if there is no GPU, and fails if the CUDA version could not be
# detected or no matching cupy package could be installed.
set -euo pipefail

# this exits the script if cuda-version.sh fails
cuda_ver=$(bash "$(dirname "$0")/cuda-version.sh")

if [ -z "$cuda_ver" ]; then
    exit 0
fi

python -m pip install "cupy-cuda${cuda_ver}x"
