"""Default number of worker processes."""
import os


def available_cpu_count():
    """Number of logical CPU cores this process may use (respects CPU affinity, e.g. under a job scheduler
    or in a container); falls back to the machine's logical core count."""
    n = None
    if hasattr(os, "process_cpu_count"):          # Python 3.13+
        n = os.process_cpu_count()
    elif hasattr(os, "sched_getaffinity"):
        try:
            n = len(os.sched_getaffinity(0))
        except OSError:
            n = None
    return max(1, n or os.cpu_count() or 1)


def default_processes(processes=None):
    """`processes` if given, otherwise all available CPU cores."""
    return available_cpu_count() if processes is None else processes


class ChunkRunner:
    """Runs lists of tasks in one pool of worker processes kept for the whole run (the pool starts on first
    use and is shut down on exit). If worker processes cannot start (e.g. a script without the
    `if __name__ == "__main__":` guard where workers start a fresh interpreter), it prints `warning` once and
    runs the tasks sequentially from then on."""

    def __init__(self, workers, warning="[Warning] Multiprocessing unavailable. Running sequentially."):
        self.workers = max(1, int(workers))
        self.warning = warning
        self._pool = None
        self._sequential = False

    def map(self, func, tasks):
        if not self._sequential:
            try:
                if self._pool is None:
                    from concurrent.futures import ProcessPoolExecutor
                    self._pool = ProcessPoolExecutor(max_workers=self.workers)
                return list(self._pool.map(func, tasks))
            except RuntimeError:                      # includes BrokenProcessPool
                print(self.warning)
                self._sequential = True
                self.close()
        return [func(task) for task in tasks]

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
