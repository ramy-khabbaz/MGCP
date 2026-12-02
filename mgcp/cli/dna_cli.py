import typer
from mgcp.utils.decoding_depths import DECODING_DEPTHS_HELP, parse_decoding_depths
import numpy as np
from typing import List, Optional
from mgcp.dna import encode as dna_encode, decode as dna_decode
from mgcp.dna.plotting import error_rate_vs_coderate, error_rate_vs_pe

app = typer.Typer(help="MGC+ DNA encode/decode and performance plots.")


# ======================== ENCODE / DECODE ======================== #

@app.command("encode")
def encode_cli(
    message: str = typer.Argument(..., help="Binary message as a string of 0s and 1s."),
    l: int = typer.Argument(..., help="Block size."),
    guess_parities_count: int = typer.Argument(..., help="Number of guess parities."),
    marker_period: int = typer.Argument(..., help="Marker period (0, 1, or 2)."),
    check_parity_mode: str = typer.Option(
        "unprotected", "--check-parity-mode",
        help="'unprotected' (default): check parities sent as ordinary blocks; "
             "'protected': check parity sent as an appended codebook word."),
    check_parities_count: int = typer.Option(
        1, "--check-parities-count",
        help="Number of check parities (default 1). Values other than 1 require --check-parity-mode unprotected."),
):
    """
    Encode a binary message into a DNA sequence using MGC+ encoding.
    """
    binary_message = [int(b) for b in message.strip()]
    codeword, metadata = dna_encode(binary_message, l, guess_parities_count, marker_period, export_json=True,
        check_parity_mode=check_parity_mode, check_parities_count=check_parities_count)

    typer.echo(f"DNA codeword:\n{''.join(codeword)}")


@app.command("decode")
def decode_cli(
    codewords: List[str] = typer.Argument(
        ..., help="DNA sequence (e.g., ACGT...). In multi-read mode, several reads of the same sequence separated by spaces."),
    meta_path: str = typer.Option(None, help="Path to metadata JSON (if not inline)."),
    pd: Optional[float] = typer.Option(None, "--pd", help="Known deletion probability. Use together with --pi and --ps."),
    pi: Optional[float] = typer.Option(None, "--pi", help="Known insertion probability. Use together with --pd and --ps."),
    ps: Optional[float] = typer.Option(None, "--ps", help="Known substitution probability. Use together with --pd and --pi."),
    decoding_mode: str = typer.Option(
        "single-read", "--decoding-mode",
        help="'single-read' (default): decode one read; 'multi-read': decode several reads of the same sequence "
             "jointly (marker period 1 or 2 and l=8 only; requires --pd, --pi and --ps)."),
    multi_read_processes: int = typer.Option(
        1, "--multi-read-processes",
        help="Worker processes used within the multi-read decoding of the sequence (default 1); "
             "multi-read mode only."),
    decoding_depths: Optional[str] = typer.Option(
        None, "--decoding-depths",
        help=DECODING_DEPTHS_HELP),
    no_soft_fallback: bool = typer.Option(
        False, "--no-soft-fallback",
        help="Turn off the soft fallback: by default, when the marker decoder fails, the sequence is decoded "
             "again with the soft decoder (BCJR + Chase; marker periods 1 and 2 with l=8 only)."),
):
    """
    Decode a DNA sequence (or several reads of it) back to binary.
    """

    try:
        known_rates_supplied = any(rate is not None for rate in (pd, pi, ps))
        decoded, diagnostics = dna_decode(
            codewords if decoding_mode == "multi-read" or len(codewords) > 1 else codewords[0],
            meta_path=meta_path,
            Pd=pd,
            Pi=pi,
            Ps=ps,
            return_diagnostics=True,
            decoding_mode=decoding_mode,
            multi_read_processes=multi_read_processes,
            decoding_depths=parse_decoding_depths(decoding_depths),
            soft_fallback=not no_soft_fallback,
        )
        if decoded is None:
            typer.echo("Decoding failed: no codeword found.")
            return
        decoded_str = "".join(map(str, decoded))
        typer.echo(f"Decoded binary message:\n{decoded_str}")
        if known_rates_supplied:
            profile = diagnostics["selected_profile"]
            typer.echo(
                "Decoder profile mode: known "
                f"(Pd={profile['Pd']:.6g}, Pi={profile['Pi']:.6g}, Ps={profile['Ps']:.6g})"
            )
    except Exception as e:
        typer.echo(f"Decoding failed: {e}")


def _cli_depths(text):
    try:
        return parse_decoding_depths(text)
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="--decoding-depths") from None

# =========================== PLOTS =========================== #

plot_app = typer.Typer(help="Plot FER vs. Pe or coderate for MGC+ DNA.")
app.add_typer(plot_app, name="plot")

@plot_app.command("fer-vs-coderate")
def plot_fer_vs_coderate(
    message_length: int = typer.Argument(..., help="Message length (bits)."),
    l: int = typer.Argument(..., help="Block size."),
    marker_period: int = typer.Argument(..., help="Marker period (0, 1, or 2)."),
    guess_parities: str = typer.Argument(..., help="Comma-separated list of guess parity counts, e.g. '1,2,3,4'."),
    pe: float = typer.Option(0.01, help="Base error probability Pe."),
    pd_pi_ps_ratio: str = typer.Option("0.447,0.026,0.527",help="Comma-separated Pd, Pi, Ps ratio (e.g. '0.447,0.026,0.527')."),
    num_iterations: int = typer.Option(1000, help="Number of iterations."),
    save_plot: bool = typer.Option(True, help="Save the generated plot."),
    processes: Optional[int] = typer.Option(None, help="Number of parallel processes (default: all available CPU cores)."),
    check_parity_mode: str = typer.Option(
        "unprotected", "--check-parity-mode",
        help="'unprotected' (default): check parities sent as ordinary blocks; "
             "'protected': check parity sent as an appended codebook word."),
    check_parities_count: int = typer.Option(
        1, "--check-parities-count",
        help="Number of check parities (default 1). Values other than 1 require --check-parity-mode unprotected."),
    number_of_reads: int = typer.Option(
        1, "--number-of-reads",
        help="Reads per simulated frame (default 1). More than one read uses multi-read decoding "
             "(marker period 1 or 2 and l=8 only)."),
    multi_read_processes: int = typer.Option(
        1, "--multi-read-processes",
        help="Processes used within the multi-read decoding of one frame (default 1); only with --number-of-reads > 1. "
             "--processes stays the total budget: processes // multi-read-processes frames run at the same time."),
    decoding_depths: Optional[str] = typer.Option(
        None, "--decoding-depths",
        help=DECODING_DEPTHS_HELP),
    no_soft_fallback: bool = typer.Option(
        False, "--no-soft-fallback",
        help="Turn off the soft fallback: by default, when the marker decoder fails, the sequence is decoded "
             "again with the soft decoder (BCJR + Chase; marker periods 1 and 2 with l=8 only)."),
):
    """
    Plot FER vs. coderate for DNA MGC+.
    """
    parities_list = [int(x) for x in guess_parities.split(",")]
    Pd_Pi_Ps_ratio = tuple(map(float, pd_pi_ps_ratio.split(",")))
    error_rate_vs_coderate(
        message_length=message_length,
        guess_parities_count_list=parities_list,
        l=l,
        marker_period=marker_period,
        Pe=pe,
        Pd_Pi_Ps_ratio=Pd_Pi_Ps_ratio,
        num_iterations=num_iterations,
        save_plot=save_plot,
        processes=processes,
        check_parity_mode=check_parity_mode,
        check_parities_count=check_parities_count,
        number_of_reads=number_of_reads,
        multi_read_processes=multi_read_processes,
        decoding_depths=_cli_depths(decoding_depths),
        soft_fallback=not no_soft_fallback,
    )


@plot_app.command("fer-vs-pe")
def plot_fer_vs_pe(
    message_length: int = typer.Argument(..., help="Message length (bits)."),
    l: int = typer.Argument(..., help="Block size."),
    guess_parities_count: int = typer.Argument(..., help="Number of guess parities."),
    marker_period: int = typer.Argument(..., help="Marker period (0, 1, or 2)."),
    pe_min: float = typer.Option(0.001, help="Minimum Pe."),
    pe_max: float = typer.Option(0.011, help="Maximum Pe."),
    pe_step: float = typer.Option(0.001, help="Step size for Pe range."),
    pd_pi_ps_ratio: str = typer.Option("0.447,0.026,0.527", help="Comma-separated Pd, Pi, Ps ratio (e.g. '0.447,0.026,0.527')."),
    num_iterations: int = typer.Option(1000, help="Number of iterations."),
    save_plot: bool = typer.Option(True, help="Save the plot."),
    processes: Optional[int] = typer.Option(None, help="Parallel processes (default: all available CPU cores)."),
    check_parity_mode: str = typer.Option(
        "unprotected", "--check-parity-mode",
        help="'unprotected' (default): check parities sent as ordinary blocks; "
             "'protected': check parity sent as an appended codebook word."),
    check_parities_count: int = typer.Option(
        1, "--check-parities-count",
        help="Number of check parities (default 1). Values other than 1 require --check-parity-mode unprotected."),
    number_of_reads: int = typer.Option(
        1, "--number-of-reads",
        help="Reads per simulated frame (default 1). More than one read uses multi-read decoding "
             "(marker period 1 or 2 and l=8 only)."),
    multi_read_processes: int = typer.Option(
        1, "--multi-read-processes",
        help="Processes used within the multi-read decoding of one frame (default 1); only with --number-of-reads > 1. "
             "--processes stays the total budget: processes // multi-read-processes frames run at the same time."),
    decoding_depths: Optional[str] = typer.Option(
        None, "--decoding-depths",
        help=DECODING_DEPTHS_HELP),
    no_soft_fallback: bool = typer.Option(
        False, "--no-soft-fallback",
        help="Turn off the soft fallback: by default, when the marker decoder fails, the sequence is decoded "
             "again with the soft decoder (BCJR + Chase; marker periods 1 and 2 with l=8 only)."),
):
    """
    Plot FER vs. Pe for DNA MGC+.
    """
    pe_range = np.arange(pe_min, pe_max, pe_step)
    Pd_Pi_Ps_ratio = tuple(map(float, pd_pi_ps_ratio.split(",")))
    error_rate_vs_pe(
        message_length=message_length,
        l=l,
        guess_parities_count=guess_parities_count,
        marker_period=marker_period,
        Pd_Pi_Ps_ratio=Pd_Pi_Ps_ratio,
        Pe_range=pe_range,
        num_iterations=num_iterations,
        save_plot=save_plot,
        processes=processes,
        check_parity_mode=check_parity_mode,
        check_parities_count=check_parities_count,
        number_of_reads=number_of_reads,
        multi_read_processes=multi_read_processes,
        decoding_depths=_cli_depths(decoding_depths),
        soft_fallback=not no_soft_fallback,
    )

if __name__ == "__main__":
    app()
