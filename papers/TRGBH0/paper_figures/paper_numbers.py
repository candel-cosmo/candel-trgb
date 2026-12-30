#!/usr/bin/env python
"""Print every chain-derived number quoted in the prose of the TRGBH0 paper.

Grouped by section, from the ensembles of write_trgbh0_variants_table.py, so
that the text, the tables and the figures share one set of chains.
"""
import sys
from pathlib import Path

import h5py
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(SCRIPT_DIR), str(SCRIPT_DIR.parent)]

import candel  # noqa: E402
from stack_fields import (LN10, evidence_weights,  # noqa: E402
                          field_median_scatter, field_paths,
                          matched_field_dlogz, stacked_samples,
                          weighted_summary)
from trgbh0_plot_style import OUTPUT_DIR, TRGBH0_RESULTS  # noqa: E402
from write_trgbh0_variants_table import (BMIN, K48, K192, MANTICORE,  # noqa
                                         ST, ga, st, unsmoothed)

KEYS = ("H0", "M_TRGB", "sigma_int", "sigma_v", "nu_cz", "mag_lim_TRGB",
        "mag_lim_TRGB_width", "alpha_low", "Vext_mag", "Vext_mono")
CUT = (TRGBH0_RESULTS / "faint_cut_mobs26" /
       f"EDD_TRGB_rhoSmoothR4_{ST}MAS-PCS_{BMIN}{K192}_{MANTICORE}"
       "_field*_faint_cut.hdf5")


class Ensemble:
    def __init__(self, pattern):
        self.samples, lnz, err = {k: [] for k in KEYS}, [], []
        self.vext = []
        for path in field_paths(pattern):
            with h5py.File(path, "r") as f:
                for k in KEYS:
                    if f"samples/{k}" in f:
                        self.samples[k].append(
                            f[f"samples/{k}"][...].astype(float).reshape(-1))
                self.vext.append(f["samples/Vext"][...].astype(float))
                lnz.append(float(f["gof/lnZ_harmonic"][()]))
                err.append(abs(float(f["gof/err_lnZ_harmonic"][()])))
        self.lnz, self.err = np.array(lnz), np.array(err)
        self.n = len(lnz)
        self.weights, self.n_eff, self.log_z = evidence_weights(self.lnz)
        self.order = np.argsort(self.lnz)[::-1]

    def med(self, key):
        return np.array([np.median(x) for x in self.samples[key]])

    def ev(self, key):
        return weighted_summary(*stacked_samples(self.samples[key],
                                                 self.weights))

    def eq(self, key):
        return weighted_summary(*stacked_samples(self.samples[key]))


def pm(x, d=2):
    return f"{x[0]:.{d}f} +- {x[1]:.{d}f}"


def both(label, e, key, d=2):
    print(f"  {label}: evidence {pm(e.ev(key), d)}, equal {pm(e.eq(key), d)}")


def dlogz(label, a, b):
    idx = np.arange(a.n)
    print(f"  dlogZ {label}: field "
          f"{pm(matched_field_dlogz(idx, a.lnz, idx, b.lnz), 1)}, "
          f"ens {a.log_z - b.log_z:+.1f}")


def shift(label, a, b, key="H0", d=2):
    x = a.med(key) - b.med(key)
    print(f"  {label}: {key} {x.mean():+.{d}f} +- {x.std(ddof=1):.{d}f}, "
          f"up {100 * np.mean(x > 0):.0f}% ({(x < 0).sum()} down), "
          f"max|.| {abs(x).max():.{d}f}, largest rise {x.max():+.{d}f}, "
          f"at dominant field {x[a.order[0]]:+.{d}f}")


def main():
    base = Ensemble(st(4, K192))
    print(f"Results: {TRGBH0_RESULTS}\n\nBaseline ({base.n} fields)")
    for k, d in (("H0", 2), ("M_TRGB", 3), ("sigma_int", 3), ("sigma_v", 1),
                 ("nu_cz", 2), ("mag_lim_TRGB", 2), ("mag_lim_TRGB_width", 2),
                 ("alpha_low", 2), ("Vext_mag", 0)):
        both(k, base, k, d)
    sd = np.array([np.std(x) for x in base.samples["H0"]])
    print("  H0 field-median scatter "
          f"{field_median_scatter(base.samples['H0']):.2f}, mean "
          f"single-field sd {sd.mean():.2f}, at the dominant field "
          f"{sd[base.order[0]]:.2f}")
    lead = (base.lnz[base.order[0]] - base.lnz[base.order[1]]) / LN10
    print(f"  N_eff {base.n_eff:.2f}, dominant {base.order[0]}, runner-up "
          f"{base.order[1]}, lead {lead:.1f}, scatter of logZ "
          f"{base.lnz.std(ddof=1) / LN10:.1f}")
    print("  H0 medians of the next four fields:",
          np.round(base.med("H0")[base.order[1:5]], 1))
    print(f"  median harmonic error of logZ {np.median(base.err) / LN10:.2f}"
          f" (of lnZ {np.median(base.err):.2f})")
    s = np.array([np.polyfit(m, h, 1)[0] / h.mean() for m, h in zip(
        base.samples["M_TRGB"], base.samples["H0"])])
    print(f"  dlnH0/dM0 within a field {s.mean():.2f} +- {s.std(ddof=1):.2f}")
    si = base.med("sigma_int")
    print(f"  sigma_int field medians {si.min():.3f} to {si.max():.3f}, "
          f"above 0.15: {(si > 0.15).sum()}")
    for k in ("ev", "eq"):
        sv, nu = getattr(base, k)("sigma_v")[0], getattr(base, k)("nu_cz")[0]
        print(f"  Student-t rms ({k}) {sv * np.sqrt(nu / (nu - 2)):.0f}")

    gauss = Ensemble(ga(4, K192))
    print("\nRedshift likelihood")
    both("Gaussian H0", gauss, "H0")
    both("Gaussian sigma_v", gauss, "sigma_v", 0)
    dlogz("Student-t minus Gaussian", base, gauss)
    shift("Student-t minus Gaussian", base, gauss)
    for name, e in (("evidence", gauss.ev("sigma_v")),
                    ("equal", gauss.eq("sigma_v"))):
        print(f"  Gaussian sigma_v against 173 +- 27: "
              f"{(173 - e[0]) / np.hypot(27, e[1]):.1f} sigma ({name})")

    r8, r0 = Ensemble(st(8, K192)), Ensemble(unsmoothed(ST, K192))
    print("\nSmoothing")
    for name, e in (("8 Mpc/h", r8), ("none", r0)):
        both(f"{name} H0", e, "H0")
        both(f"{name} alpha_low", e, "alpha_low")
        dlogz(f"4 Mpc/h minus {name}", base, e)
        shift(f"{name} minus 4 Mpc/h", e, base)

    none, pix12 = Ensemble(st(4, "")), Ensemble(st(4, K48))
    print("\nSky exposure")
    dlogz("48 pixels minus none", base, none)
    dlogz("48 minus 12 pixels", base, pix12)
    shift("48 pixels minus none", base, none)
    shift("48 minus 12 pixels", base, pix12)

    mono = Ensemble(st(4, K192, extra="Vmono_"))
    print("\nVelocity monopole")
    both("H0", mono, "H0")
    both("V_mono", mono, "Vext_mono", 1)
    dlogz("monopole minus baseline", mono, base)
    shift("monopole minus baseline", mono, base)
    print(f"  evidence-weighted H0 shift "
          f"{mono.ev('H0')[0] - base.ev('H0')[0]:+.1f}")

    variants = {"base": base, "ga": gauss, "st8": r8, "st0": r0,
                "st none": none, "st 12": pix12,
                "ga8": Ensemble(ga(8, K192)),
                "ga0": Ensemble(unsmoothed("", K192)),
                "ga none": Ensemble(ga(4, "")), "ga 12": Ensemble(ga(4, K48))}
    ev = {k: v.ev("H0")[0] for k, v in variants.items()}
    lo, hi = min(ev, key=ev.get), max(ev, key=ev.get)
    print("\nFixed-flow variants")
    print(f"  evidence-weighted H0 spans {ev[lo]:.1f} ({lo}) to {ev[hi]:.1f} "
          f"({hi})")
    for k, v in variants.items():
        if k != "base":
            shift(f"{k} minus baseline", v, base)
    for key, d in (("M_TRGB", 3), ("sigma_int", 3)):
        x = [v.eq(key) for v in (*variants.values(), mono)]
        print(f"  equal-weight {key} across variants "
              f"{min(a[0] for a in x):.{d}f} to {max(a[0] for a in x):.{d}f}")

    print("\nFaint cut")
    cut = Ensemble(CUT)
    both("H0", cut, "H0")
    print(f"  dominant field {cut.order[0]}")
    shift("cut minus baseline", cut, base)

    print("\nExternal flow")
    for name, e in (("evidence", base.ev("Vext_mag")),
                    ("equal", base.eq("Vext_mag"))):
        print(f"  |Vext| against 258 +- 66: "
              f"{(e[0] - 258) / np.hypot(66, e[1]):.1f} sigma ({name})")
    cache = OUTPUT_DIR / "manticore_cola_velocity.npz"
    if cache.exists():
        with np.load(cache) as f:
            v_obs = f["v_obs"]
        v = np.array([x.mean(axis=0) for x in base.vext])
        print("  Pearson r of v_obs and Vext (x, y, z):", np.round(
            [np.corrcoef(v_obs[:, i], v[:, i])[0, 1] for i in range(3)], 2))
        total = np.concatenate([x + o for x, o in zip(base.vext, v_obs)])
        mag, ell, b = (float(np.ravel(q)[0]) for q in
                       candel.radec_cartesian_to_galactic(
                           *total.mean(axis=0)[:, None]))
        a, c = (np.ravel(candel.galactic_to_radec_cartesian(*q))
                for q in ((ell, b), (271.9, 29.6)))
        angle = np.rad2deg(np.arccos(np.clip(a @ c, -1, 1)))
        print(f"  mean LG dipole {mag:.0f} km/s towards ({ell:.0f}, {b:.0f}), "
              f"{angle:.1f} deg from Planck")
    else:
        print("  run manticore_local_velocity.py first for the LG dipole")


if __name__ == "__main__":
    main()
