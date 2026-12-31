#!/usr/bin/env python
"""Impose the upper limit of the sigma_int prior on finished chains.

Restricting a prior to sigma_int <= HIGH restricts the posterior in the same
way, so a chain run with the untruncated Maxwell prior becomes one with the
truncated prior once its samples above HIGH are dropped. The evidence changes
by the posterior fraction kept over the prior fraction kept. Only meant for
chains with few samples above HIGH: files losing more than 5% are refused and
have to be rerun. Originals are kept in uncut_sigma_int/ beside the chain.

Usage: truncate_sigma_int.py ROOT [--dry-run]
"""
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import maxwell

SCALE, HIGH = 0.0627, 0.25


def truncate(path, dry_run=False):
    """Return the fraction of samples dropped from the chain at `path`."""
    with h5py.File(path, "r") as f:
        keep = f["samples/sigma_int"][...] <= HIGH
    lost = 1 - keep.mean()
    if lost == 0 or lost > 0.05 or dry_run:
        return lost
    backup = path.parent / "uncut_sigma_int"
    backup.mkdir(exist_ok=True)
    if not (backup / path.name).exists():
        shutil.copy2(path, backup / path.name)
    tmp = path.with_suffix(".tmp")
    with h5py.File(path, "r") as f, h5py.File(tmp, "w") as g:
        def copy(name, obj):
            if isinstance(obj, h5py.Group):
                new = g.require_group(name)
            else:
                x = obj[()]
                if np.ndim(x) and len(x) == len(keep):
                    x = x[keep]
                if name.startswith("gof/lnZ"):
                    x = x + np.log(keep.mean() / maxwell.cdf(HIGH, scale=SCALE))
                new = g.create_dataset(name, data=x, dtype=obj.dtype)
            new.attrs.update(obj.attrs)
        g.attrs.update(f.attrs)
        f.visititems(copy)
    tmp.replace(path)
    return lost


if __name__ == "__main__":
    dry_run = "--dry-run" in sys.argv
    refused = 0
    for path in sorted(Path(sys.argv[1]).glob("*/EDD_TRGB_*.hdf5")):
        lost = truncate(path, dry_run)
        if lost > 0:
            refused += lost > 0.05
            print(f"{lost:6.1%} {'REFUSED' if lost > 0.05 else 'dropped'} "
                  f"{path.parent.name}/{path.name}")
    sys.exit(int(refused > 0))
