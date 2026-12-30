#!/usr/bin/env python
"""Compare the TRGBH0 baseline before and after the two referee changes.

July: LMC tip 14.456 +- 0.018, narrow sigma_int prior (TRGBH0_single_smoothed).
(a):  LMC tip 14.439 +- 0.030, narrow prior (TRGBH0_newLMC_narrow).
(b):  LMC tip 14.439 +- 0.030, Maxwell prior (TRGBH0_newLMC_maxwell).
cut:  as (a) without the hosts fainter than m_obs = 26 (TRGBH0_faint_cut).

A rerun `<chain>_long.hdf5` replaces the original chain of that field. Every
field gets the same weight in the equal-weight stack whatever its chain length.
Partial ensembles are compared on the fields they share. Prints markdown.
"""
import sys
from argparse import ArgumentParser
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from numpyro.diagnostics import summary

PLOT_DIR = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PLOT_DIR), str(PLOT_DIR / "paper_figures")]

from stack_fields import (LN10, evidence_weights,  # noqa: E402
                          field_median_scatter, matched_field_dlogz,
                          stacked_samples, weighted_summary)
from trgbh0_plot_style import TRGBH0_RESULTS_JULY  # noqa: E402

STEM = ("EDD_TRGB_rhoSmoothR4_cz-student_t_MAS-PCS_sel-TRGB_magnitude_bmin10"
        "_skyhp_nside2_k192_ManticoreLocalCOLA_field{:02d}_{}")
SETS = {"July": ("single_fields_smoothed", "single_smoothed"),
        "(a)": ("baseline_newLMC_narrow", "newLMC_narrow"),
        "(b)": ("baseline_newLMC_maxwell", "newLMC_maxwell"),
        "cut": ("faint_cut_mobs26", "faint_cut")}
KEYS = ("H0", "M_TRGB", "sigma_int", "sigma_v", "nu_cz")
DERIVED = ("Vext", "TRGB_sky_exposure_baseline_fraction",
           "TRGB_sky_exposure_ratio", "TRGB_sky_exposure_theta_full")


def read_chain(path):
    """Samples, lnZ, and worst split R-hat over all sampled parameters."""
    with h5py.File(path, "r") as f:
        s = {k: v[...].astype(float) for k, v in f["samples"].items()
             if k not in DERIVED}
        lnz = float(f["gof/lnZ_harmonic"][()])
        err = float(f["gof/err_lnZ_harmonic"][()])
    diag = summary({k: v[None] for k, v in s.items() if np.ptp(v) > 0},
                   prob=0.9)
    rhat, worst = max((float(np.nanmax(d["r_hat"])), k)
                      for k, d in diag.items())
    return {**{k: s[k] for k in KEYS if k in s}, "lnz": lnz, "err": err,
            "rhat": rhat, "worst": worst,
            "neff": min(float(np.nanmin(d["n_eff"])) for d in diag.values()),
            "rhat_H0": float(diag["H0"]["r_hat"]) if "H0" in diag else 1.0}


def load(folder, tag):
    """{field: chain dict} of one ensemble, preferring the long reruns."""
    out = {}
    for field in range(80):
        path = TRGBH0_RESULTS_JULY / folder / f"{STEM.format(field, tag)}.hdf5"
        long = path.with_name(path.stem + "_long.hdf5")
        path = long if long.exists() else path
        if not path.exists():
            continue
        out[field] = {**read_chain(path), "long": path == long}
    return out


def col(chains, key, fields=None, stat=np.median):
    return np.array([stat(chains[i][key]) for i in fields or sorted(chains)])


def ensemble(chains):
    fields = sorted(chains)
    lnz = np.array([chains[i]["lnz"] for i in fields])
    w, n_eff, log_z = evidence_weights(lnz)
    order = np.argsort(np.where(np.isfinite(lnz), lnz, -np.inf))[::-1]
    row = {"n": len(fields), "n_eff": n_eff, "log_z_ens": log_z,
           "dominant": fields[order[0]], "second": fields[order[1]],
           "lead": (lnz[order[0]] - lnz[order[1]]) / LN10,
           "scatter": field_median_scatter([chains[i]["H0"] for i in fields]),
           "single": col(chains, "H0", stat=np.std).mean(),
           "err": np.nanmedian([abs(chains[i]["err"]) for i in fields]) / LN10}
    for key in KEYS:
        x = [chains[i][key] for i in fields]
        row[f"eq_{key}"] = weighted_summary(*stacked_samples(x))
        row[f"ev_{key}"] = weighted_summary(*stacked_samples(x, w))
    return row


def print_table(rows, digits):
    names = list(rows)
    print("| | " + " | ".join(f"{n} ({rows[n]['n']})" for n in names) + " |")
    print("|---" * (len(names) + 1) + "|")

    def line(label, fmt):
        print(f"| {label} | " + " | ".join(fmt(rows[n]) for n in names) + " |")
    for key in KEYS:
        d = digits[key]
        for kind, text in (("eq", "equal-weight"),
                           ("ev", "evidence-weighted")):
            line(f"{key}, {text}", lambda r: "{:.{d}f} ± {:.{d}f}".format(
                *r[f"{kind}_{key}"], d=d))
    line("N_eff", lambda r: f"{r['n_eff']:.2f}")
    line("dominant realisation", lambda r: f"{r['dominant']}")
    line("log10 Z lead over runner-up",
         lambda r: f"{r['lead']:.2f} (over {r['second']})")
    line("scatter of H0 medians", lambda r: f"{r['scatter']:.2f}")
    line("mean single-field sd(H0)", lambda r: f"{r['single']:.2f}")
    line("median error of log10 Z", lambda r: f"{r['err']:.2f}")


def print_shift(label, a, b):
    shared = sorted(set(a) & set(b))
    for key, d in (("H0", 2), ("M_TRGB", 4)):
        x = col(b, key, shared) - col(a, key, shared)
        print(f"| {label} | {key} | {x.mean():+.{d}f} | {x.std(ddof=1):.{d}f} "
              f"| {(x < 0).sum()}/{len(x)} | {x.min():+.{d}f} "
              f"| {x.max():+.{d}f} |")


def corr(x, y):
    return np.corrcoef(x, y)[0, 1]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Scatter plot file name.")
    args = parser.parse_args()
    sets = {k: load(*v) for k, v in SETS.items()}
    sets = {k: v for k, v in sets.items() if len(v) > 2}

    print("## Ensembles\n")
    rows = {k: ensemble(v) for k, v in sets.items()}
    print_table(rows, {"H0": 2, "M_TRGB": 3, "sigma_int": 3, "sigma_v": 1,
                       "nu_cz": 2})

    print("\n## Field-by-field shifts of the medians\n\n"
          "| | | mean | sd | down | min | max |\n"
          "|---|---|---|---|---|---|---|")
    for x, y in (("July", "(a)"), ("(a)", "(b)"), ("July", "(b)"),
                 ("(a)", "cut"), ("July", "cut")):
        if x in sets and y in sets:
            print_shift(f"{x} to {y}", sets[x], sets[y])

    if "(a)" in sets and "(b)" in sets:
        a, b = sets["(a)"], sets["(b)"]
        shared = sorted(set(a) & set(b))
        lz = [np.array([c[i]["lnz"] for i in shared]) for c in (b, a)]
        mean, sd = matched_field_dlogz(np.array(shared), lz[0],
                                       np.array(shared), lz[1])
        ens = evidence_weights(lz[0])[2] - evidence_weights(lz[1])[2]
        print(f"\nlog10 Z of (b) minus (a), {len(shared)} fields: "
              f"field {mean:+.2f} ± {sd:.2f}, ensemble {ens:+.2f}")

    if "(b)" in sets:
        b = sets["(b)"]
        med = {k: col(b, k) for k in KEYS}
        si = med["sigma_int"]
        print("\n## (b), per-field medians\n")
        for k, d in (("sigma_int", 3), ("sigma_v", 1)):
            q = np.percentile(med[k], [0, 16, 50, 84, 100])
            print(f"- {k}: min, 16, 50, 84, max = "
                  + ", ".join(f"{v:.{d}f}" for v in q))
        print(f"- median sigma_int > 0.15 mag: {(si > 0.15).sum()}, "
              f"> 0.20 mag: {(si > 0.20).sum()}, "
              f"0.05-0.10 mag: {((si >= 0.05) & (si <= 0.10)).sum()} "
              f"of {len(si)}")
        print(f"- across fields: corr(sigma_int, sigma_v) = "
              f"{corr(si, med['sigma_v']):+.2f}, corr(sigma_int, H0) = "
              f"{corr(si, med['H0']):+.2f}")
        for k in ("sigma_v", "H0", "M_TRGB"):
            r = np.array([corr(c["sigma_int"], c[k]) for c in b.values()])
            print(f"- within a chain: corr(sigma_int, {k}) = "
                  f"{r.mean():+.2f} ± {r.std(ddof=1):.2f}")
        print("\n| field | sigma_int | sigma_v | H0 | M0 |\n"
              "|---|---|---|---|---|")
        for i in sorted(b):
            c = b[i]
            print(f"| {i} | {np.median(c['sigma_int']):.3f} ± "
                  f"{np.std(c['sigma_int']):.3f} | "
                  f"{np.median(c['sigma_v']):.0f} ± {np.std(c['sigma_v']):.0f}"
                  f" | {np.median(c['H0']):.1f} ± {np.std(c['H0']):.1f} | "
                  f"{np.median(c['M_TRGB']):.3f} ± "
                  f"{np.std(c['M_TRGB']):.3f} |")
        if args.plot:
            fig, ax = plt.subplots(figsize=(3.6, 2.9))
            im = ax.scatter(med["sigma_v"], si, c=med["H0"], s=16)
            ax.set_xlabel(r"$\sigma_v~[\mathrm{km\,s^{-1}}]$")
            ax.set_ylabel(r"$\sigma_{\rm int}~[\mathrm{mag}]$")
            # The handoff asks for the points to be coloured by H0.
            fig.colorbar(im, label=(
                r"$H_0~[\mathrm{km\,s^{-1}\,Mpc^{-1}}]$"))
            fig.tight_layout()
            fig.savefig(args.plot, dpi=200)

    print("\n## Convergence\n")
    for name, chains in sets.items():
        bad = {i: c for i, c in chains.items() if c["rhat"] > 1.01}
        print(f"- {name}: max R-hat "
              f"{max(c['rhat'] for c in chains.values()):.4f}, max for H0 "
              f"{max(c['rhat_H0'] for c in chains.values()):.4f}, "
              f"min n_eff {min(c['neff'] for c in chains.values()):.0f}, "
              f"long reruns {[i for i, c in chains.items() if c['long']]}, "
              f"above 1.01: " + (", ".join(
                  f"{i} ({c['worst']} {c['rhat']:.3f}, n_eff {c['neff']:.0f})"
                  for i, c in bad.items()) or "none"))


if __name__ == "__main__":
    main()
