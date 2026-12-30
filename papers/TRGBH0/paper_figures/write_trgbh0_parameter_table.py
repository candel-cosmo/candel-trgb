#!/usr/bin/env python
"""Write the rows of the TRGBH0 nuisance-parameter table (evidence-weighted).

Replaces everything between the first \\midrule and \\bottomrule of
TRGBH0_parameter_table.tex; the header and the caption are kept.
"""
import sys
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(SCRIPT_DIR), str(SCRIPT_DIR.parent)]

from stack_fields import (evidence_weights, field_paths,  # noqa: E402
                          stacked_samples, weighted_summary)
from trgbh0_plot_style import PAPER_DIR, TRGBH0_TABLE_RESULTS  # noqa: E402
from write_trgbh0_variants_table import (BMIN, K48, K192, ST,  # noqa: E402
                                         ga, st)

GROUPS = [
    (r"\textbf{\textit{Redshift likelihood} ($48$-pixel sky exposure)}", [
        ("Gaussian", "4", ga(4, K192)),
        ("Student-$t$ (baseline)", "4", st(4, K192))]),
    (r"\textbf{\textit{Density smoothing} (Student-$t$)}", [
        (r"$8\Mpch$ smoothing", "8", st(8, K192))]),
    (r"\textbf{\textit{Angular sky exposure} (Student-$t$)}", [
        ("No sky exposure", "4", st(4, "")),
        (r"$12$-pixel ($N_{\rm side}=1$)", "4", st(4, K48))]),
    (r"\textbf{\textit{Flow sector} (Student-$t$, $48$-pixel sky exposure)}", [
        ("Velocity monopole", "4", st(4, K192, extra="Vmono_")),
        ("No reconstruction", "--",
         TRGBH0_TABLE_RESULTS / f"EDD_TRGB_{ST}{BMIN}_Vext_main.hdf5")]),
]


@lru_cache(maxsize=None)
def load(source):
    """All scalar samples per field, and the log-evidences, of one variant."""
    paths = (field_paths(source) if "field*" in source.name
             else [str(source)])
    chains, lnz = [], []
    for path in paths:
        with h5py.File(path, "r") as f:
            lnz.append(float(f["gof/lnZ_harmonic"][()]))
            chains.append({k: v[...].astype(float)
                           for k, v in f["samples"].items() if v.ndim == 1})
    return chains, np.array(lnz)


def summarise(source, key):
    """Evidence-weighted median and standard deviation, or None if absent."""
    chains, lnz = load(source)
    if key not in chains[0]:
        return None
    values = [c[key] for c in chains]
    if key == "Vext_ell":  # unwrap about the dominant field's direction
        ref = np.median(values[int(np.argmax(lnz))])
        values = [(v - ref + 180) % 360 - 180 + ref for v in values]
    return weighted_summary(*stacked_samples(values, evidence_weights(lnz)[0]))


def cell(source, key, digits):
    value = summarise(source, key)
    if value is None:
        return "--"
    # "+ 0.0" turns a rounded -0 into 0.
    median, std = (round(v, digits) + 0.0 for v in value)
    return rf"${median:.{digits}f}\pm{std:.{digits}f}$"


def stacked(cells):
    if all(c == "--" for c in cells):
        return "--"
    inner = r",\\".join(cells)
    return rf"\begin{{tabular}}[t]{{@{{}}c@{{}}}}{inner}\end{{tabular}}"


def row(label, smoothing, source):
    def c(key, digits=2):
        return cell(source, key, digits)
    smoothing = smoothing if smoothing == "--" else f"${smoothing}$"
    return "\n".join([
        rf"{label} & {smoothing} & {c('c_star')} & {c('mu_LMC')} & "
        rf"{c('mu_N4258')}",
        " & " + stacked([c("mag_lim_TRGB"), c("mag_lim_TRGB_width")]),
        " & " + stacked([c("alpha_low"), c("alpha_high"), c("log_rho_t"),
                         c("log_rho_width")]),
        f" & {c('nu_cz')}",
        " & " + stacked([c("Vext_mag", 0), c("Vext_ell", 0), c("Vext_b", 0),
                         c("Vext_mono", 0)]) + r" \\"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path,
                        default=PAPER_DIR / "TRGBH0_parameter_table.tex")
    parser.add_argument("--output", type=Path,
                        help="Defaults to overwriting --table.")
    args = parser.parse_args()
    text = args.table.read_text()
    head, rest = text.split("\\midrule\n", 1)
    tail = rest[rest.index("\\bottomrule"):]
    groups = []
    for title, rows in GROUPS:
        body = "\n\\addlinespace\n".join(row(*entry) for entry in rows)
        groups.append(rf"\multicolumn{{9}}{{@{{}}l}}{{{title}}} \\"
                      + f"\n{body}\n")
    out = args.output or args.table
    out.write_text(head + "\\midrule\n" + "\\midrule\n".join(groups) + tail)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
