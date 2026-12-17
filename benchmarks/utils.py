import resource
import sys
import threading
import time
from functools import partial

from .code import get_implementation


class PeakMemory:
    """Context manager getting the peak memory usage in bytes, stored in ``value``.

    This is the total memory usage, including the Python interpreter and all imported
    libraries. These take a few hundred MiB, and small neighbor lists can fit in memory
    already held by the process without changing the peak.

    On CPU, this is the peak resident memory since the process started, as recorded by
    the operating system. Each benchmark must run in its own process.

    On CUDA, this is the memory used on the device by *all* processes, so nothing else
    should be using the GPU. The driver does not record the peak, so it is sampled from
    a separate thread and very short-lived allocations can be missed.
    """

    def __init__(self, device):
        self.device = device
        self.value = None

    def __enter__(self):
        if self.device == "cuda":
            self.value = self._cuda_used()
            self._done = threading.Event()
            self._thread = threading.Thread(target=self._sample_cuda, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_):
        if self.device == "cuda":
            self._done.set()
            self._thread.join()
            self.value = max(self.value, self._cuda_used())
        elif sys.platform == "linux":
            # do not use ru_maxrss here: on Linux it can also include the memory of the
            # parent process, from before the call to exec
            with open("/proc/self/status") as fd:
                for line in fd:
                    if line.startswith("VmHWM:"):
                        self.value = 1024 * int(line.split()[1])
        elif sys.platform == "darwin":
            # this is in bytes on macOS
            self.value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        else:
            raise NotImplementedError(
                f"measuring memory usage is not implemented on {sys.platform}"
            )

    def _cuda_used(self):
        import torch

        free, total = torch.cuda.mem_get_info()
        return total - free

    def _sample_cuda(self):
        while not self._done.wait(1e-4):
            self.value = max(self.value, self._cuda_used())


def benchmark(neighbor_list, atoms, cutoff, full_list, device):
    """
    Get the time per run (in seconds), the peak memory usage of the process (in bytes),
    and the number of pairs for a neighbor list.
    """
    with PeakMemory(device) as memory:
        nl = neighbor_list(atoms, cutoff, full_list)

        # the first couple of runs will contain any JIT compilation timing,
        # and is excluded from the warmup.
        for _ in range(3):
            n_pairs = int(nl.run())

    # measure the time taken by a couple of warming up iterations
    # to decide how long to run the benchmark for. We spend at least 100ms warming up.
    n_warm = 0
    start = time.time()
    while True:
        nl.run()
        n_warm += 1
        end = time.time()
        if end - start > 0.1:
            break

    warmup = (end - start) / n_warm

    # dynamically pick the number of iterations to keep timing below 1s per test, while
    # also ensuring at least 3 repetitions
    n_iter = int(1.0 / warmup)
    if n_iter > 10000:
        n_iter = 10000
    elif n_iter < 3:
        n_iter = 3

    start = time.time()
    for _ in range(n_iter):
        nl.run()
    end = time.time()

    return (end - start) / n_iter, memory.value, n_pairs


def run_benchmark(impl, device, atoms, cutoff, full_list):
    neighbor_list = partial(get_implementation(impl), device=device)

    try:
        return benchmark(neighbor_list, atoms, cutoff, full_list, device)
    except Exception as e:
        print(f"+++ {impl} failed to run, error: {e}", file=sys.stderr)
        return float("nan"), float("nan"), None
