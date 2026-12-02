import typer
from mgcp.utils.decoding_depths import DECODING_DEPTHS_HELP, parse_decoding_depths
import numpy as np
from typing import Optional
from mgcp.binary import encode as binary_encode, decode as binary_decode
from mgcp.binary.plotting import error_rate_vs_coderate, error_rate_vs_pe

app = typer.Typer(help="MGC+ Binary encode/decode and performance plots.")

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
    Encode a binary message using MGC+ encoding.
    """
    binary_message = [int(b) for b in message.strip()]
    codeword, metadata = binary_encode(binary_message, l, guess_parities_count, marker_period, export_json=True,
        check_parity_mode=check_parity_mode, check_parities_count=check_parities_count)
    codeword_str = "".join(str(bit) for bit in codeword)

    typer.echo(f"Codeword:\n{codeword_str}")


@app.command("decode")
def decode_cli(
    codeword: str = typer.Argument(..., help="Encoded binary message."),
    meta_path: str = typer.Option(None, help="Path to metadata JSON (if not inline)."),
    pd: Optional[float] = typer.Option(None, "--pd", help="Known deletion probability. Use together with --pi and --ps."),
    pi: Optional[float] = typer.Option(None, "--pi", help="Known insertion probability. Use together with --pd and --ps."),
    ps: Optional[float] = typer.Option(None, "--ps", help="Known substitution probability. Use together with --pd and --pi."),
    decoding_depths: Optional[str] = typer.Option(
        None, "--decoding-depths",
        help=DECODING_DEPTHS_HELP),
    no_soft_fallback: bool = typer.Option(
        False, "--no-soft-fallback",
        help="Turn off the soft fallback: by default, when the marker decoder fails, the sequence is decoded "
             "again with the soft decoder (BCJR + Chase; marker periods 1 and 2 with l=7 or l=8 only)."),
):
    """
    Decode a binary sequence.
    """
    
    try:
        known_rates_supplied = any(rate is not None for rate in (pd, pi, ps))
        encoded_list = [int(b) for b in codeword.strip()]
        decoded, diagnostics = binary_decode(
            encoded_list,
            meta_path=meta_path,
            Pd=pd,
            Pi=pi,
            Ps=ps,
            return_diagnostics=True,
            decoding_depths=parse_decoding_depths(decoding_depths),
            soft_fallback=not no_soft_fallback,
        )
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

plot_app = typer.Typer(help="Plot FER vs. Pe or coderate for MGC+ Binary.")
app.add_typer(plot_app, name="plot")

@plot_app.command("fer-vs-coderate")
def plot_fer_vs_coderate_cli(
    message_length: int = typer.Argument(..., help="Message length (bits)."),
    l: int = typer.Argument(..., help="Block size."),
    marker_period: int = typer.Argument(..., help="Marker period (0, 1, or 2)."),
    guess_parities: str = typer.Argument(..., help="Comma-separated list of guess parity counts, e.g. '1,2,3,4'."),
    pe: float = typer.Option(0.01, help="Base error probability Pe."),
    pd_pi_ps_ratio: str = typer.Option("0.333,0.333,0.333",help="Comma-separated Pd, Pi, Ps ratio (e.g. '0.447,0.026,0.527')."),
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
    decoding_depths: Optional[str] = typer.Option(
        None, "--decoding-depths",
        help=DECODING_DEPTHS_HELP),
    no_soft_fallback: bool = typer.Option(
        False, "--no-soft-fallback",
        help="Turn off the soft fallback: by default, when the marker decoder fails, the sequence is decoded "
             "again with the soft decoder (BCJR + Chase; marker periods 1 and 2 with l=7 or l=8 only)."),
):
    """
    Plot FER vs. coderate for Binary MGC+.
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
        decoding_depths=_cli_depths(decoding_depths),
        soft_fallback=not no_soft_fallback,
    )

@plot_app.command("fer-vs-pe")
def plot_fer_vs_pe_cli(
    message_length: int = typer.Argument(..., help="Message length (bits)."),
    l: int = typer.Argument(..., help="Block size."),
    guess_parities_count: int = typer.Argument(..., help="Number of guess parities."),
    marker_period: int = typer.Argument(..., help="Marker period (0, 1, or 2)."),
    pe_min: float = typer.Option(0.001, help="Minimum Pe."),
    pe_max: float = typer.Option(0.011, help="Maximum Pe."),
    pe_step: float = typer.Option(0.001, help="Step size for Pe range."),
    pd_pi_ps_ratio: str = typer.Option("0.333,0.333,0.333", help="Comma-separated Pd, Pi, Ps ratio (e.g. '0.447,0.026,0.527')."),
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
    decoding_depths: Optional[str] = typer.Option(
        None, "--decoding-depths",
        help=DECODING_DEPTHS_HELP),
    no_soft_fallback: bool = typer.Option(
        False, "--no-soft-fallback",
        help="Turn off the soft fallback: by default, when the marker decoder fails, the sequence is decoded "
             "again with the soft decoder (BCJR + Chase; marker periods 1 and 2 with l=7 or l=8 only)."),
):
    """
    Plot FER vs. Pe for Binary MGC+.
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
        decoding_depths=_cli_depths(decoding_depths),
        soft_fallback=not no_soft_fallback,
    )

if __name__ == "__main__":
    app()
