"""Read clustering for multi-read decoding in the codec.

Clustered text format: each cluster starts with a header line beginning with ">cluster_", followed by the
reads of that cluster, one per line. Lines of the form "read_id<TAB>sequence" are also accepted (the last
field of the line is the read). Empty lines and lines beginning with "#" are ignored.

Unclustered reads are clustered with CD-HIT (cd-hit-est), which must be installed and on PATH.
"""
import os
import re
import shutil
import subprocess
import tempfile

from mgcp.utils.parallel import default_processes

CLUSTER_HEADER = ">cluster_"
CDHIT_EXECUTABLE = "cd-hit-est"
# Identity threshold, word size, full read names in the .clstr file, forward strand only
CDHIT_OPTIONS = ("-c", "0.80", "-n", "5", "-d", "0", "-r", "0")


def _content_lines(lines):
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#"):
            yield line


def is_clustered(lines):
    """True when the first content line is a '>cluster_' header."""
    for line in _content_lines(lines):
        return line.startswith(CLUSTER_HEADER)
    return False


def parse_clusters(lines):
    """Clusters (lists of reads) of a file in the clustered format; empty clusters are dropped."""
    clusters = []
    current = None
    for line in _content_lines(lines):
        if line.startswith(CLUSTER_HEADER):
            current = []
            clusters.append(current)
            continue
        if current is None:
            raise ValueError(f"Read found before the first '{CLUSTER_HEADER}' header: {line[:40]!r}")
        current.append(line.split()[-1])
    return [c for c in clusters if c]


def write_clusters(clusters, path):
    """Write clusters in the clustered format (>cluster_1, >cluster_2, ...)."""
    with open(path, "w", encoding="utf-8") as f:
        for i, reads in enumerate(clusters, start=1):
            f.write(f"{CLUSTER_HEADER}{i}\n")
            for read in reads:
                f.write(f"{read}\n")


def _memory_limit_mb():
    """90% of the physical memory in MB (0 = no limit, if it cannot be determined)."""
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return max(int(0.9 * total // (1024 * 1024)), 0)
    except (AttributeError, ValueError, OSError):
        return 0


def _parse_clstr(path, num_reads):
    clusters = []
    name = re.compile(r">read_(\d+)\.\.\.")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith(">Cluster"):
                clusters.append([])
                continue
            m = name.search(line)
            if m and clusters:
                idx = int(m.group(1))
                if 0 <= idx < num_reads:
                    clusters[-1].append(idx)
    return [c for c in clusters if c]


def cluster_with_cdhit(reads, processes=None):
    """Cluster reads with cd-hit-est (processes threads; default: all available CPU cores).
    Returns a list of clusters (lists of reads)."""
    executable = shutil.which(CDHIT_EXECUTABLE)
    if executable is None:
        raise RuntimeError(
            f"Multi-read decoding of unclustered reads needs CD-HIT: '{CDHIT_EXECUTABLE}' was not found on PATH. "
            "Install it (for example: conda install -c bioconda cd-hit), or provide the reads already clustered "
            f"(each cluster starting with a '{CLUSTER_HEADER}<number>' header line)."
        )
    reads = list(reads)
    if not reads:
        return []
    workdir = tempfile.mkdtemp(prefix="mgcp_cdhit_")
    try:
        fasta = os.path.join(workdir, "reads.fasta")
        out = os.path.join(workdir, "clusters")
        with open(fasta, "w", encoding="utf-8") as f:
            for i, read in enumerate(reads):
                f.write(f">read_{i}\n{read}\n")
        cmd = [executable, "-i", fasta, "-o", out, *CDHIT_OPTIONS,
               "-M", str(_memory_limit_mb()), "-T", str(max(1, int(default_processes(processes))))]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "").strip().splitlines()[-5:]
            raise RuntimeError(f"cd-hit-est failed (exit code {result.returncode}): " + " | ".join(detail))
        return [[reads[i] for i in members] for members in _parse_clstr(out + ".clstr", len(reads))]
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
