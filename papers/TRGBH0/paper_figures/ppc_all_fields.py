#!/usr/bin/env python
"""KS p-values of the baseline posterior predictive check on every realisation.

The paper shows the check at the highest-evidence realisation only. This
repeats it on all 80, each with its own posterior and density field.
"""
import sys
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(SCRIPT_DIR), str(SCRIPT_DIR.parent)]

import candel  # noqa: E402
from candel_trgb import generate_trgb_ppc  # noqa: E402
from plot_trgbh0_ppc import (GENERATED, SEED, VARIANTS,  # noqa: E402
                             load_observed_data)


def one(args):
    variant, field = args
    stem, posterior, dominant = VARIANTS[variant]
    config = candel.load_config(str(GENERATED / f"{stem}.toml"),
                                replace_los_prior=False)
    path = str(posterior).replace(f"_field{dominant}_", f"_field{field:02d}_")
    ppc = generate_trgb_ppc(
        candel.read_samples("", path), load_observed_data(config), config,
        seed=SEED, field_index=field, n_workers=1, progress=False)
    return field, *(ks_2samp(ppc[f"{k}_obs"], ppc[f"{k}_sim"]).pvalue
                    for k in ("mag", "cz"))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("fiducial", "noexp"),
                        default="fiducial")
    parser.add_argument("--fields", type=int, nargs="*", default=range(80))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    jobs = [(args.variant, i) for i in args.fields]
    with ProcessPoolExecutor(args.workers,
                             mp_context=get_context("spawn")) as pool:
        rows = np.array(list(pool.map(one, jobs)))
    for field, mag, cz in rows:
        print(f"field {int(field):2d}  KS p mag {mag:.4f}  cz {cz:.4f}")
    for name, p in (("mag", rows[:, 1]), ("cz", rows[:, 2])):
        q = np.percentile(p, [16, 50, 84])
        print(f"{args.variant} {name}: median {q[1]:.3f}, 16-84% "
              f"{q[0]:.3f}-{q[2]:.3f}, p < 0.05 in {(p < 0.05).sum()} "
              f"of {len(p)}")


if __name__ == "__main__":
    main()
