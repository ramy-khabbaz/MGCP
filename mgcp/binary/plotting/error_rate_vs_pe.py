# mgcp/dna/plotting/run_error_rate_vs_pe.py
import numpy as np
from mgcp.utils.compat import resolve_renamed
from mgcp.utils.decoding_depths import resolve_decoding_depths
import matplotlib.pyplot as plt
import time
import os
import math
from mgcp.utils.parallel import default_processes, ChunkRunner
from mgcp.binary.encode import encode as encode_binary
from mgcp.binary.decode import decode as decode_binary
from mgcp.utils.binary_channel import binary_channel
from mgcp.utils.loader import load_codebook_binary

def _process_chunk(args):
    """
    Worker function for multiprocessing.
    """
    pe, chunk_size, Pd_Pi_Ps_ratio, message_length, l, guess_parities_count, marker_period, check_parity_mode, check_parities_count, decoding_depths, soft_fallback = args
    Pd, Pi, Ps = [r * pe for r in Pd_Pi_Ps_ratio]
    success, fail, error = 0, 0, 0
    decoding_time = 0.0
    rng = np.random.default_rng()

    for _ in range(chunk_size):
        u = rng.integers(0, 2, message_length).tolist()
        encoded, meta = encode_binary(u, l, guess_parities_count, marker_period,
                                   check_parity_mode=check_parity_mode,
                                   check_parities_count=check_parities_count)
        noisy = binary_channel(encoded, Pd, Pi, Ps)
        start = time.perf_counter()
        decoded = decode_binary(noisy, meta, Pd=Pd, Pi=Pi, Ps=Ps, decoding_depths=decoding_depths, soft_fallback=soft_fallback)
        decoding_time += time.perf_counter() - start

        if decoded == u:
            success += 1
        elif not decoded:
            fail += 1
        else:
            error += 1

    return pe, success, fail, error, decoding_time

def error_rate_vs_pe(
    message_length,
    l,
    guess_parities_count=None,
    marker_period=None,
    Pe_range=np.arange(0.001, 0.011, 0.001),
    num_iterations=1000,
    Pd_Pi_Ps_ratio=(0.333, 0.333, 0.333),
    save_plot=True,
    processes=None,
    check_parity_mode="unprotected",
    check_parities_count=1,
    decoding_depths=None,
    soft_fallback=True,
    *,
    parities_count=None,
):
    """
    Function to compute and plot MGC+ error rate vs Pe.
    """
    guess_parities_count = resolve_renamed(guess_parities_count, parities_count, "guess_parities_count", "parities_count", "error_rate_vs_pe")
    if marker_period is None:
        raise TypeError("error_rate_vs_pe() missing required argument: 'marker_period'")
    if marker_period not in (0, 1, 2):
        raise ValueError("marker_period must be 0, 1, or 2.")

    # Offset-pattern search depths: marker period 0 only (None = decoder default)
    if decoding_depths is not None:
        decoding_depths = list(resolve_decoding_depths(decoding_depths, marker_period))
    depths_line = f"Decoding depths: {decoding_depths}\n" if decoding_depths is not None else ""
    if marker_period in (1, 2) and l in (7, 8):
        depths_line += f"Soft fallback: {'on' if soft_fallback else 'off'}\n"

    cwd = os.getcwd()
    log_path = os.path.join(cwd, "error_rate_vs_pe_log.txt")
    print(f"Logging results to: {log_path}")

    total_iter = int(num_iterations)
    processes = default_processes(processes)          # default: all available CPU cores
    CHUNK_SIZE = max(1, total_iter // (processes * 4))

    # Load codebook (for code rate calculation)
    codebook = load_codebook_binary()
    # Code rate from the actual codeword length (covers both check-parity modes)
    _, meta_rate = encode_binary([0] * message_length, l, guess_parities_count, marker_period,
                         check_parity_mode=check_parity_mode,
                         check_parities_count=check_parities_count)
    code_rate = message_length / (meta_rate["n"])

    results = []
    whole_start = time.perf_counter()

    # --- Log header ---
    with open(log_path, "w", encoding="utf-8") as log_file:
        header = (
            f"--- MGC+ Error Rate Vs. Pe Simulation ---\n"
            f"Message length: {message_length} (bits)\n"
            f"Codeword length: {meta_rate['n']} (bits)\n"
            f"Block size l: {l}\n"
            f"Guess parities count: {guess_parities_count}\n"
            f"Check parities count: {check_parities_count}\n"
            f"Marker period: {marker_period}\n"
            f"{depths_line}"
            f"Check parity mode: {check_parity_mode}\n"
            f"Code rate R: {code_rate:.4f}\n"
            f"Iterations per Pe: {num_iterations}\n"
            f"{'-'*40}\n"
        )
        print(header)
        log_file.write(header)

        # one pool of worker processes for the whole run (not one per point)
        with ChunkRunner(processes, warning='[Warning] Multiprocessing unavailable. Running sequentially.') as runner:
            for pe in Pe_range:
                # Prepare chunks
                num_chunks = (total_iter + CHUNK_SIZE - 1) // CHUNK_SIZE
                tasks = [
                    (pe, min(CHUNK_SIZE, total_iter - idx * CHUNK_SIZE),
                     Pd_Pi_Ps_ratio, message_length, l, guess_parities_count, marker_period, check_parity_mode,
                     check_parities_count, decoding_depths, bool(soft_fallback))
                    for idx in range(num_chunks)
                ]

                results_pe = runner.map(_process_chunk, tasks)

                # Aggregate results
                total_S = sum(r[1] for r in results_pe)
                total_F = sum(r[2] for r in results_pe)
                total_E = sum(r[3] for r in results_pe)
                total_T = sum(r[4] for r in results_pe)
                total = total_S + total_F + total_E

                error_rate = 1 - total_S / total
                fail_rate = total_F / total
                pure_error_rate = total_E / total
                avg_time = total_T / total

                results.append({
                    "Pe": pe,
                    "TotalErrorRate": error_rate,
                    "FailureRate": fail_rate,
                    "ErrorRate": pure_error_rate,
                    "AvgDecodeTime": avg_time,
                })

                msg = (
                    f"Pe={pe:.3f} | TotalErr={error_rate:.6f} | "
                    f"Fail={fail_rate:.6f} | ErrOnly={pure_error_rate:.6f} | "
                    f"AvgTime={avg_time:.4f}s"
                )
                print(msg)
                print(msg, file=log_file, flush=True)

        total_time_msg = f"\nTotal simulation time: {time.perf_counter() - whole_start:.2f} seconds\n"
        print(total_time_msg)
        print(total_time_msg, file=log_file, flush=True)

    # --- Plot ---
    Pe_values = [r["Pe"] for r in results]
    ErrorRates = [r["TotalErrorRate"] for r in results]
    plt.figure(figsize=(8, 5))
    plt.plot(Pe_values, ErrorRates, "o-", label="Error Rate")
    plt.xlabel("Pe (Error Probability)")
    plt.ylabel("Error Rate")
    plt.title(
        f"MGC+ FER vs Pe (k={message_length}, l={l}, p={guess_parities_count}, m={marker_period}, R={code_rate:.3f})"
    )
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    if save_plot:
        plot_path = os.path.join(cwd, f"mgcp_binary_FERvsPe_m{marker_period}.png")
        plt.savefig(plot_path, dpi=300)
        print(f"Plot saved to: {plot_path}")

    plt.show()
    return results