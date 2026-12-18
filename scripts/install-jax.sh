#!/usr/bin/env bash
# Install jax and jaxlib, with CUDA support matching the local CUDA version if
# there is a GPU on this machine.
#
# Usage: install-jax.sh <jax-version>, where <jax-version> is used as
# `jax==<jax-version>.*` (e.g. `0.12`).
set -euo pipefail

if [ $# -ne 1 ]; then
    echo "usage: $0 <jax-version>" >&2
    exit 1
fi
jax_version=$1

# this exits the script if cuda-version.sh fails
cuda_ver=$(bash "$(dirname "$0")/cuda-version.sh")

case "$cuda_ver" in
    "")
        jax="jax"
        ;;
    12|13)
        jax="jax[cuda${cuda_ver}]"
        ;;
    *)
        echo "error: no jax package available for CUDA ${cuda_ver}" >&2
        exit 1
        ;;
esac

python -m pip install "${jax}==${jax_version}.*" "jaxlib==${jax_version}.*"
