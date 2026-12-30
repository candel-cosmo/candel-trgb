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
Without a pilot argument, any finished chain of the same variant is used; if
there is none the chain runs cold, exactly as with the core's main.py.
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


def unconstrained_cov(s, model, model_kwargs, sites):
    """Covariance of samples of the sampled sites in the unconstrained space.

    Returns None (the chain then runs cold) if a site is missing or the
    covariance is not usable as a metric.
    """
    missing = [k for k in sites if k not in s]
    if missing:
        fprint(f"pilot lacks {missing}; running cold.")
        return None
    first = {k: jnp.asarray(s[k][0]) for k in sites}
    trace = handlers.trace(handlers.seed(
        handlers.substitute(model, data=first), 0)).get_trace(**model_kwargs)
    columns = []
    for k in sites:
        to_constrained = biject_to(trace[k]["fn"].support)
        x = np.asarray(jax.vmap(to_constrained.inv)(jnp.asarray(s[k])))
        columns.append(x.reshape(len(x), -1))
    x = np.concatenate(columns, axis=1)
    x = x[np.isfinite(x).all(axis=1)]
    cov = np.cov(x, rowvar=False)
    if len(x) < 5 * cov.shape[0] or not np.all(np.linalg.eigvalsh(cov) > 0):
        fprint("pilot covariance unusable; running cold.")
        return None
    return jnp.asarray(cov)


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


def run_nuts(pilot):
    """Replacement for the core's NUTS driver, warm-started from a file."""
    def run(model, model_kwargs, kwargs, init_params, site_names,
            init_strategy, progress_bar, jit_model_args=False):
        sites = tuple(sorted(site_names))
        cov = unconstrained_cov(raw_samples(pilot), model, model_kwargs, sites)
        if cov is None:
            return cold_nuts(model, model_kwargs, kwargs, init_params,
                             site_names, init_strategy, progress_bar,
                             jit_model_args=jit_model_args)
        fprint(f"NUTS metric fixed to the pilot {pilot.name} "
               f"({cov.shape[0]} dimensions).")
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
        cov = unconstrained_cov(mcmc.get_samples(), model, model_kwargs, sites)
        if cov is not None:
            state.update(sites=sites, cov=cov)
        return mcmc
    return run


def find_pilot(config_path):
    config = candel.load_config(config_path, replace_los_prior=False)
    out = Path(config["io"]["fname_output"])
    pattern = re.sub(r"_field\d+_", "_field[0-9][0-9]_", out.name)
    pattern = pattern.replace("_long.hdf5", ".hdf5")
    done = [p for p in sorted(out.parent.glob(pattern)) if p != out]
    return done[0] if done else None


def main():
    config_path = sys.argv[1]
    choice = sys.argv[2] if len(sys.argv) > 2 else None
    # A `_long` config is the rerun of a chain that failed its checks: adapt
    # the metric from scratch there.
    cold = choice == "cold" or Path(config_path).stem.endswith("_long")
    pilot = (None if cold else Path(choice) if choice
             else find_pilot(config_path))
    inference.plot_corner = lambda *args, **kwargs: None
    trgb_model.TRGBModel.extra_plots = lambda self, samples, fname: []
    if pilot is not None:
        inference._run_nuts_mcmc = run_nuts(pilot)
    start = time.time()
    candel.get_probe("EDD_TRGB").run(config_path)
    stats = jax.local_devices()[0].memory_stats() or {}
    print(f"[warmstart] pilot {pilot.name if pilot else 'none (cold)'}; "
          f"{time.time() - start:.0f} s; peak device memory "
          f"{stats.get('peak_bytes_in_use', 0) / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
