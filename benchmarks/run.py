import argparse
import json
import os
import subprocess
import sys
import textwrap

from .cases import all_cases, get_case
from .code import all_implementations, default_implementations, get_implementation
from .utils import run_benchmark


try:
    import torch

    CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    CUDA_AVAILABLE = False


class HelpFormatter(argparse.HelpFormatter):
    """Keep the line breaks written in a help text, and wrap what is between them."""

    def _split_lines(self, text, width):
        return [
            wrapped
            for line in text.splitlines()
            for wrapped in (textwrap.wrap(line, width) or [""])
        ]


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Benchmark neighbor list implementations",
        formatter_class=HelpFormatter,
    )
    available = ", ".join(default_implementations())
    opt_in = [
        f"'{name}'"
        for name in all_implementations()
        if name not in default_implementations()
    ]
    opt_in_help = ""
    if opt_in:
        opt_in_help = (
            f"{', '.join(opt_in)} are also available but excluded from the default."
        )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file for benchmark results (default: no output)",
    )
    parser.add_argument(
        "--case",
        default="all",
        help="Benchmark case(s) to run (default: all available cases)",
    )
    parser.add_argument(
        "--device",
        nargs="*",
        default=["all"],
        help="List of devices to run on (default: all supported devices)",
    )
    parser.add_argument(
        "--max-time",
        type=float,
        default=10.0,
        help=(
            "Skip the remaining structures of a case for a given implementation and "
            "set of options once a single run takes more than this time, in seconds "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--max-cpu-memory-fraction",
        type=float,
        default=0.1,
        help=(
            "Skip the remaining structures of a case for a given implementation and "
            "set of options once it uses more than this fraction of the total "
            "available memory (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "implementations",
        nargs="*",
        default=["all"],
        help=(
            f"List of implementations to benchmark. The default is to "
            f"run the following: {available}.\n{opt_in_help}"
        ),
    )
    parser.add_argument(
        "--single",
        nargs=6,
        metavar=("IMPL", "DEVICE", "CASE", "IDX", "CUTOFF", "FULL_LIST"),
        help="Run a single benchmark in a subprocess for isolation",
    )
    return parser.parse_args(argv)


def select_tasks(arguments, devices):
    """Expand the requested implementations into (implementation, device) tasks."""
    algorithms = list(arguments)
    if algorithms == ["all"]:
        algorithms = default_implementations()

    explicit = not (not devices or devices == ["all"])
    if not devices or devices == ["all"]:
        devices = ["cpu", "cuda"]
    for device in devices:
        if device not in ("cpu", "cuda"):
            raise ValueError(f"Unknown device: {device}")
        if device == "cuda" and not CUDA_AVAILABLE:
            if explicit:
                raise ValueError("cuda is not available on this machine")
            continue

    tasks = []
    for algorithm in algorithms:
        implementation = get_implementation(algorithm)
        for device in implementation.devices:
            if device not in devices:
                continue
            if device == "cuda" and not CUDA_AVAILABLE:
                continue
            tasks.append((algorithm, device))
    return tasks


def check_pairs(impl, device, n_pairs, reference, case_name, idx, cutoff, full_list):
    """Compare an implementation pair count against the vesin reference."""
    if n_pairs != reference:
        print(
            f"WARNING: {impl} ({device}) reported {n_pairs} pairs, "
            f"expected {reference} (vesin) - case '{case_name}' #{idx}, "
            f"cutoff {cutoff}, full_list={full_list}",
            file=sys.stderr,
        )


def format_pairs(n_pairs):
    """Format a number of pairs in a compact way, e.g. 120, 2.8k, 523k or 34M"""
    for unit, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        # values just below the unit would be rounded to 1000 of the previous unit
        if n_pairs >= 0.9995 * unit:
            value = n_pairs / unit
            return f"{value:.1f}{suffix}" if value < 9.95 else f"{value:.0f}{suffix}"
    return str(n_pairs)


def main(argv=None):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    args = parse_args(argv)

    if args.single is not None:
        impl, device, case_name, idx, cutoff, full_list = args.single
        structure = get_case(case_name).structures()[int(idx)]
        timing, memory, n_pairs = run_benchmark(
            impl, device, structure.build(), float(cutoff), full_list == "True"
        )
        if n_pairs is None:
            print("nan nan nan")
        else:
            print(f"{n_pairs} {timing} {memory}")
        return

    if args.case == "all":
        cases = all_cases()
    else:
        cases = [get_case(args.case)]

    tasks = select_tasks(args.implementations, args.device)
    name_width = max(len(f"{impl} ({device})") for impl, device in tasks)

    # in bytes
    max_cpu_memory = (
        args.max_cpu_memory_fraction
        * os.sysconf("SC_PAGE_SIZE")
        * os.sysconf("SC_PHYS_PAGES")
    )

    data = {}
    for case in cases:
        case_data = {"n_atoms": []}
        for impl, device in tasks:
            if impl not in case_data:
                case_data[impl] = {"version": get_implementation(impl).version()}
            case_data[impl][device] = {}
            for option in case.options:
                list_kind = "full" if option.full_list else "half"
                option_key = f"cutoff_{option.cutoff}_{list_kind}"
                case_data[impl][device][option_key] = {
                    "timings_ms": [],
                    "memory_MiB": [],
                }
        data[case.name] = case_data

    vesin_pairs = {}
    pending = {}
    for case in cases:
        # why the remaining structures are skipped, for each implementation & options
        skipped = {}
        for idx, structure in enumerate(case.structures()):
            atoms = structure.build()
            print(f"\n# Benchmarking case '{case.name}' with {len(atoms)} atoms")
            data[case.name]["n_atoms"].append(len(atoms))

            for option in case.options:
                list_kind = "full" if option.full_list else "half"
                option_key = f"cutoff_{option.cutoff}_{list_kind}"
                # the number of pairs is added to this line after the first successful
                # run, messages from before that are delayed to not break the line.
                print(
                    f"Cutoff: {option.cutoff} Å, {list_kind} list", end="", flush=True
                )
                header_done = False
                delayed = []

                for impl, device in tasks:
                    if option.full_list not in get_implementation(impl).full_list:
                        continue

                    results = data[case.name][impl][device][option_key]
                    key = (case.name, idx, option.cutoff, option.full_list)
                    skip_key = (impl, device, option.cutoff, option.full_list)
                    if skip_key in skipped:
                        results["timings_ms"].append(float("nan"))
                        results["memory_MiB"].append(float("nan"))
                        message = (
                            f"    {f'{impl} ({device})':{name_width}} skipped, "
                            f"{skipped[skip_key]}"
                        )
                        if header_done:
                            print(message)
                        else:
                            delayed.append((message, sys.stdout))
                        continue

                    result = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "benchmarks.run",
                            "--single",
                            impl,
                            device,
                            case.name,
                            str(idx),
                            str(option.cutoff),
                            str(option.full_list),
                        ],
                        cwd=root,
                        capture_output=True,
                        text=True,
                    )

                    timing = float("nan")
                    memory = float("nan")
                    n_pairs = None
                    if result.returncode != 0 or not result.stdout.strip():
                        pass
                    else:
                        tokens = result.stdout.strip().split()
                        if len(tokens) == 3:
                            try:
                                n_pairs = int(tokens[0])
                                timing = float(tokens[1])
                                memory = float(tokens[2])
                            except ValueError:
                                n_pairs = None
                                timing = float("nan")
                                memory = float("nan")
                    results["timings_ms"].append(1e3 * timing)
                    results["memory_MiB"].append(memory / 1024**2)
                    label = f"{impl} ({device})"

                    for line in result.stderr.strip().splitlines():
                        delayed.append((f"+++ {line}", sys.stderr))
                    if n_pairs is None:
                        delayed.append(
                            (f"    {label:{name_width}} did not run", sys.stdout)
                        )
                    elif not header_done:
                        print(f", {format_pairs(n_pairs)} pairs", flush=True)
                        header_done = True

                    if header_done:
                        for message, file in delayed:
                            print(message, file=file, flush=True)
                        delayed = []

                    if n_pairs is not None:
                        # round to 4 significant digits, going back to float since
                        # `.4g` alone would print large values as 1.235e+04
                        timing_ms = float(f"{1e3 * timing:.4g}")
                        memory_mib = float(f"{memory / 1024**2:.4g}")
                        print(
                            f"    {label:{name_width}} took {timing_ms:g} ms, "
                            f"{memory_mib:g} MiB at peak"
                        )

                    if timing > args.max_time:
                        skipped[skip_key] = "too slow"
                    elif device == "cpu" and memory > max_cpu_memory:
                        skipped[skip_key] = "too much memory"

                    if skip_key in skipped:
                        print(
                            f"    {label:{name_width}} {skipped[skip_key]}, "
                            "skipping for next"
                        )

                    if n_pairs is None:
                        continue

                    if impl == "vesin":
                        if key not in vesin_pairs:
                            vesin_pairs[key] = n_pairs
                            for p_impl, p_device, p_npairs in pending.pop(key, []):
                                check_pairs(p_impl, p_device, p_npairs, n_pairs, *key)
                    else:
                        reference = vesin_pairs.get(key)
                        if reference is None:
                            pending.setdefault(key, []).append((impl, device, n_pairs))
                        else:
                            check_pairs(impl, device, n_pairs, reference, *key)

                if not header_done:
                    print(flush=True)
                    for message, file in delayed:
                        print(message, file=file, flush=True)

    if args.output is not None:
        json.dump(data, open(args.output, "w"), indent=4)


if __name__ == "__main__":
    main()
