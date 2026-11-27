#!/usr/bin/env python
import os
import shutil
import subprocess
import tarfile
import tempfile


HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.realpath(os.path.join(HERE, "..", ".."))
DIST = os.path.realpath(os.path.join(HERE, "..", "dist"))
ALREADY_SEEN = set()


def find_file(path, including_dir):
    candidates = []
    if including_dir is not None:
        # look next to the file containing the `#include` first, like compilers
        candidates.append(os.path.join(including_dir, path))

    candidates += [
        os.path.join(ROOT, "vesin", "src", path),
        os.path.join(ROOT, "vesin", "include", path),
        os.path.join(os.getcwd(), path),
        os.path.join(os.getcwd(), "_deps", "gpulite-src", path),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate

    raise RuntimeError(f"unable to find file for {path}")


def include_path(line):
    assert "#include" in line

    _, path = line.split("#include")
    path = path.strip()
    if path.startswith('"'):
        # there might be a comment after the closing quote
        return path[1 : path.index('"', 1)]
    elif path == "<gpulite/gpulite.hpp>":
        return "gpulite/gpulite.hpp"
    else:
        return ""


def merge_files(path, output, including_dir=None):
    if path.startswith("generated/"):
        pass

    path = find_file(path, including_dir)

    if path in ALREADY_SEEN:
        return
    else:
        ALREADY_SEEN.add(path)

    if path.endswith("include/vesin.h"):
        output.write('#include "vesin.h"\n')
        return

    with open(path) as fd:
        for line in fd:
            if "#include" in line:
                new_path = include_path(line)
                if new_path != "":
                    merge_files(new_path, output, os.path.dirname(path))
                else:
                    output.write(line)
            else:
                output.write(line)


def add_version(output):
    with open(os.path.join(ROOT, "vesin", "VERSION")) as fd:
        version = fd.read().strip()

    output.write("// automatically generated \n")
    output.write(f"// vesin version: {version}\n\n")


if __name__ == "__main__":
    with open(os.path.join(ROOT, "vesin", "VERSION")) as fd:
        version = fd.read().strip()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tempdir:
        os.chdir(tempdir)
        subprocess.run(
            ["cmake", os.path.join(ROOT, "vesin")],
            check=True,
        )

        subprocess.run(
            ["cmake", "--build", ".", "--target", "generate_cuda_hex"],
            check=True,
        )

        os.makedirs(DIST, exist_ok=True)

        ALREADY_SEEN.clear()
        with open(os.path.join(DIST, "vesin-single-build.cpp"), "w") as output:
            add_version(output)
            merge_files("cpu/threadpool.cpp", output)
            merge_files("cpu/prefix_sum.cpp", output)
            merge_files("cpu/cell_list.cpp", output)
            merge_files("cpu/verlet.cpp", output)
            merge_files("cpu/neighbors.cpp", output)
            merge_files("cuda/extra_data.cpp", output)
            merge_files("cuda/scan.cpp", output)
            merge_files("cuda/padding.cpp", output)
            merge_files("cuda/sort_pairs.cpp", output)
            merge_files("cuda/bruteforce.cpp", output)
            merge_files("cuda/cell_list.cpp", output)
            merge_files("cuda/verlet.cpp", output)
            merge_files("cuda/pick_algo.cpp", output)
            merge_files("cuda/neighbors.cpp", output)
            merge_files("vesin.cpp", output)

        ALREADY_SEEN.clear()
        with open(os.path.join(DIST, "vesin-single-build-nocuda.cpp"), "w") as output:
            add_version(output)
            merge_files("cpu/threadpool.cpp", output)
            merge_files("cpu/prefix_sum.cpp", output)
            merge_files("cpu/cell_list.cpp", output)
            merge_files("cpu/verlet.cpp", output)
            merge_files("cpu/neighbors.cpp", output)
            merge_files("cuda/cuda_stub.cpp", output)
            merge_files("vesin.cpp", output)

        shutil.copyfile(
            os.path.join(ROOT, "vesin", "include", "vesin.h"),
            os.path.join(DIST, "vesin.h"),
        )

        tarpath = os.path.join(DIST, f"vesin-single-build-v{version}.tar.gz")
        with tarfile.open(tarpath, "w:gz") as tar:
            tar.add(
                os.path.join(DIST, "vesin-single-build.cpp"),
                arcname="vesin-single-build.cpp",
            )
            tar.add(
                os.path.join(DIST, "vesin-single-build-nocuda.cpp"),
                arcname="vesin-single-build-nocuda.cpp",
            )
            tar.add(
                os.path.join(DIST, "vesin.h"),
                arcname="vesin.h",
            )

    print(f"created single build files in {DIST}/")
