#!/usr/bin/env bash
# Print the major version of the local CUDA (e.g. `12`), as reported by
# nvidia-smi or nvcc.
#
# Prints nothing and exits successfully if nvidia-smi is not present (i.e. there
# is no GPU on this machine). Exits with an error if nvidia-smi is present but
# the CUDA version could not be detected.
set -euo pipefail

# require nvidia-smi
if ! command -v nvidia-smi >/dev/null 2>&1; then
    exit 0
fi

# try to read CUDA version from nvidia-smi output
cuda_ver=$(nvidia-smi 2>/dev/null | grep -i 'cuda version' | sed -E 's/.*CUDA Version: *([0-9]+).*/\1/i' || true)

# fallback: try nvcc if present
if [ -z "$cuda_ver" ] && command -v nvcc >/dev/null 2>&1; then
    cuda_ver=$(nvcc --version 2>/dev/null | sed -nE 's/.*release ([0-9]+).*/\1/p' || true)
fi

if [ -z "$cuda_ver" ]; then
    echo "error: could not detect the CUDA version from nvidia-smi or nvcc" >&2
    exit 1
fi

echo "$cuda_ver"
