#!/usr/bin/env python
"""Run one per-field TRGB config with the NUTS metric of a pilot chain.

The realisations of one model variant share the data, so their posteriors have
nearly the same covariance. Most of the wall time of a cold chain goes into
the first few hundred warm-up steps, while NumPyro learns that covariance.
Here the metric is fixed to the unconstrained-space covariance of a finished
chain of the same variant and only the step size is adapted. The target
distribution, the starting point and the numbers of warm-up steps and samples
are unchanged. Per-chain corner plots are skipped.

Usage: run_field_warmstart.py CONFIG [PILOT.hdf5 | cold]
Without a pilot argument, see find_pilots; if nothing suitable has finished the
chain runs cold, exactly as with the core's main.py.
"""
import re
import sys
import time
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from numpyro import handlers
from numpyro.distributions import biject_to
from numpyro.infer import MCMC, NUTS

import candel
import candel_trgb.model as trgb_model
from candel import fprint
from candel.inference import inference
from candel.util import galactic_to_radec

cold_nuts = inference._run_nuts_mcmc


def raw_samples(path):
    """Saved samples mapped back to the sites the model samples."""
    with h5py.File(path, "r") as f:
        s = {k: v[...].astype(float) for k, v in f["samples"].items()}
    ra, dec = galactic_to_radec(s["Vext_ell"], s["Vext_b"])
    s["Vext_phi"] = np.deg2rad(ra)
    s["Vext_cos_theta"] = np.sin(np.deg2rad(dec))
    s["alpha_high_frac"] = s["alpha_high"] / s["alpha_low"]
    return s


def unconstrained_blocks(s, model, model_kwargs, sites):
    """Unconstrained samples per site, for the sites present in `s`."""
    # The supports do not depend on parameter values, so any draw will do.
    trace = handlers.trace(handlers.seed(model, 0)).get_trace(**model_kwargs)
    out = {}
    for k in sites:
        if k not in s or np.shape(s[k][0]) != np.shape(trace[k]["value"]):
            continue    # absent, or e.g. a sky map of another resolution
        to_constrained = biject_to(trace[k]["fn"].support)
        x = np.asarray(jax.vmap(to_constrained.inv)(jnp.asarray(s[k])))
        out[k] = x.reshape(len(x), -1)
    if out:    # e.g. a pilot run with a wider prior
        inside = np.all([np.isfinite(x).all(axis=1) for x in out.values()],
                        axis=0)
        out = {k: x[inside] for k, x in out.items()}
    return out


def covariance(blocks):
    x = np.concatenate(list(blocks.values()), axis=1)
    x = x[np.isfinite(x).all(axis=1)]
    return np.cov(x, rowvar=False).reshape(x.shape[1], -1), len(x)


def unconstrained_cov(chains, model, model_kwargs, sites, same_field=None,
                      from_same_field=()):
    """Metric for `sites` (in order), or None if it cannot be built.

    The mean of the within-chain covariances of `chains` (finished chains of
    the variant), except that the sites `from_same_field` take their joint
    covariance from `same_field`, a finished chain of the same realisation in
    a neighbouring variant. The two groups are treated as uncorrelated.
    """
    same = ({} if same_field is None else unconstrained_blocks(
        same_field, model, model_kwargs,
        [k for k in sites if k in from_same_field]))
    rest = [k for k in sites if k not in same]
    groups = [same] if same else []
    covs = [covariance(same)] if same else []
    if rest:
        pool = [unconstrained_blocks(s, model, model_kwargs, rest)
                for s in chains]
        pool = [b for b in pool if len(b) == len(rest)]
        if not pool:
            fprint("no usable pilot; running cold.")
            return None
        each = [covariance(b) for b in pool]
        groups.append(pool[0])
        covs.append((np.mean([c for c, _ in each], axis=0),
                     sum(n for _, n in each)))
    offset, where, start = {}, [], 0
    for blocks in groups:
        for k, x in blocks.items():
            offset[k] = np.arange(start, start + x.shape[1])
            start += x.shape[1]
    full = np.zeros((start, start))
    start = 0
    for cov, n in covs:
        d = len(cov)
        if n < 5 * d or not np.all(np.linalg.eigvalsh(cov) > 0):
            fprint("pilot covariance unusable; running cold.")
            return None
        full[start:start + d, start:start + d] = cov
        start += d
    where = np.concatenate([offset[k] for k in sites])
    return jnp.asarray(full[np.ix_(where, where)])


def fixed_metric_mcmc(model, model_kwargs, kwargs, sites, cov, init_strategy,
                      progress_bar, jit_model_args):
    kernel = NUTS(model, init_strategy=init_strategy, dense_mass=[sites],
                  inverse_mass_matrix={sites: cov}, adapt_mass_matrix=False,
                  max_tree_depth=kwargs.get("max_tree_depth", 10),
                  target_accept_prob=kwargs.get("target_accept_prob", 0.8))
    mcmc = MCMC(kernel, num_warmup=kwargs["num_warmup"],
                num_samples=kwargs["num_samples"],
                num_chains=kwargs["num_chains"],
                chain_method=kwargs["chain_method"],
                progress_bar=progress_bar, jit_model_args=jit_model_args)
    mcmc.run(jax.random.key(kwargs["seed"]), **model_kwargs)
    return mcmc


def run_nuts(pilots, same_field=None, from_same_field=()):
    """Replacement for the core's NUTS driver, warm-started from files."""
    def run(model, model_kwargs, kwargs, init_params, site_names,
            init_strategy, progress_bar, jit_model_args=False):
        sites = tuple(sorted(site_names))
        cov = unconstrained_cov(
            [raw_samples(p) for p in pilots], model, model_kwargs, sites,
            raw_samples(same_field) if same_field else None, from_same_field)
        if cov is None:
            return cold_nuts(model, model_kwargs, kwargs, init_params,
                             site_names, init_strategy, progress_bar,
                             jit_model_args=jit_model_args)
        fprint(f"NUTS metric fixed: {cov.shape[0]} dimensions, "
               f"{len(pilots)} pilot(s) of the variant, same-field sites "
               f"{list(from_same_field) if same_field else 'none'}.")
        return fixed_metric_mcmc(model, model_kwargs, kwargs, sites, cov,
                                 init_strategy, progress_bar, jit_model_args)
    return run


def run_nuts_self_pilot():
    """As run_nuts, but the first chain of the process is the pilot."""
    state = {}

    def run(model, model_kwargs, kwargs, init_params, site_names,
            init_strategy, progress_bar, jit_model_args=False):
        sites = tuple(sorted(site_names))
        if state.get("sites") == sites:
            return fixed_metric_mcmc(
                model, model_kwargs, kwargs, sites, state["cov"],
                init_strategy, progress_bar, jit_model_args)
        mcmc = cold_nuts(model, model_kwargs, kwargs, init_params, site_names,
                         init_strategy, progress_bar,
                         jit_model_args=jit_model_args)
        cov = unconstrained_cov([mcmc.get_samples()], model, model_kwargs,
                                sites)
        if cov is not None:
            state.update(sites=sites, cov=cov)
        return mcmc
    return run


UNCUT = "uncut_sigma_int"
VEXT = ("Vext_cos_theta", "Vext_mag", "Vext_phi")
BIAS = ("alpha_high_frac", "alpha_low", "log_rho_t", "log_rho_width")
ANCHOR = ("H0", "M_TRGB", "c_bar", "c_star", "mag_lim_TRGB",
          "mag_lim_TRGB_width", "mu_LMC", "mu_N4258", "nu_cz", "sigma_int",
          "sigma_v", "w_c", "TRGB_sky_exposure_theta")


def finished(path):
    try:
        with h5py.File(path, "r") as f:
            return "gof/lnZ_harmonic" in f
    except OSError:
        return False


def inside_sigma_int_prior(path, config, n_min=500):
    """Whether enough samples of a finished chain obey the current prior."""
    high = config["model"]["priors"]["sigma_int"].get("high", np.inf)
    with h5py.File(path, "r") as f:
        return np.sum(f["samples/sigma_int"][...] < high) >= n_min


def find_pilots(config_path, n_max=6):
    """Finished chains of the variant, and the same field elsewhere.

    Chains run before the upper limit on sigma_int (folder UNCUT) also serve:
    below the limit their samples follow the current posterior.

    The external flow differs between realisations, so its covariance is taken
    from the same realisation: of the Gaussian 4 Mpc/h run for the other
    Gaussian variants, of the baseline otherwise. The remaining parameters
    follow it too where the variant leaves them comparable.
    """
    config = candel.load_config(config_path, replace_los_prior=False)
    out = Path(config["io"]["fname_output"])
    pattern = re.sub(r"_field\d+_", "_field[0-9][0-9]_", out.name)
    pattern = pattern.replace("_long.hdf5", ".hdf5")
    pilots = [p for folder in (out.parent, out.parent / UNCUT)
              for p in sorted(folder.glob(pattern))
              if p != out and finished(p)
              and inside_sigma_int_prior(p, config)][:n_max]
    field = re.search(r"_field(\d+)_", out.name).group(1)
    tail = ("MAS-PCS_sel-TRGB_magnitude_bmin10_skyhp_nside2_k192_"
            f"ManticoreLocalCOLA_field{field}_single_smoothed.hdf5")
    folder = out.parent.parent / "single_fields_smoothed"
    base = folder / f"EDD_TRGB_rhoSmoothR4_cz-student_t_{tail}"
    gauss = folder / f"EDD_TRGB_rhoSmoothR4_{tail}"
    student = "cz-student_t" in out.name
    same = base if student else gauss
    sites = VEXT + ANCHOR
    if "rhoSmoothR4" in out.name:
        sites += BIAS
    if "faint_cut" in out.name:
        sites = tuple(k for k in sites if not k.startswith("mag_lim"))
    if "Vmono" in out.name or same == out or not finished(same):
        same, sites = base, VEXT
    if same == out or not finished(same):
        same, sites = None, ()
    return pilots, same, sites


def main():
    config_path = sys.argv[1]
    choice = sys.argv[2] if len(sys.argv) > 2 else None
    # A `_long` config is the rerun of a chain that failed its checks: adapt
    # the metric from scratch there.
    cold = choice == "cold" or Path(config_path).stem.endswith("_long")
    pilots, same_field, sites = (
        ([], None, ()) if cold else ([Path(choice)], None, ()) if choice
        else find_pilots(config_path))
    inference.plot_corner = lambda *args, **kwargs: None
    trgb_model.TRGBModel.extra_plots = lambda self, samples, fname: []
    if pilots or same_field:
        inference._run_nuts_mcmc = run_nuts(pilots, same_field, sites)
    start = time.time()
    candel.get_probe("EDD_TRGB").run(config_path)
    stats = jax.local_devices()[0].memory_stats() or {}
    print(f"[warmstart] {len(pilots)} pilot(s), same field "
          f"{same_field.name if same_field else 'none'}; "
          f"{time.time() - start:.0f} s; peak device memory "
          f"{stats.get('peak_bytes_in_use', 0) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
