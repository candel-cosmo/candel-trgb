#!/usr/bin/env python
"""Sample several realisations of one TRGB model variant in one vectorised run.

The configs must differ only in the field index (and output name), so the
models share everything but the density and velocity arrays. The NUTS kernels
of all fields advance in lockstep on one GPU, each with its own data, starting
point, step size and fixed metric (see run_field_warmstart.find_pilots). The
target distributions and the numbers of warm-up steps and samples are those of
the configs. Starting points are the medians of the chains the metric comes
from.

Usage: run_fields_vectorised.py CONFIG [CONFIG ...]
"""
import copy
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from numpyro import handlers
from numpyro.distributions import biject_to
from numpyro.infer.hmc import hmc
from numpyro.infer.util import constrain_fn, log_density, potential_energy

import candel
import candel_trgb.model as trgb_model
from candel import fprint
from candel.inference import inference
from run_field_warmstart import (find_pilots, raw_samples,
                                 unconstrained_blocks, unconstrained_cov)


def dynamic_kwargs(model):
    """The arrays that differ between fields, as arguments of the model."""
    return {**model.dynamic_volume_model_kwargs(),
            "los_delta": model.f_host_los_delta.f,
            "los_velocity": model.f_host_los_velocity.f}


def shared_model(template):
    def model(los_delta, los_velocity, **volume):
        delta = copy.copy(template.f_host_los_delta)
        velocity = copy.copy(template.f_host_los_velocity)
        delta.f, velocity.f = los_delta, los_velocity
        return template(f_host_los_delta=delta, f_host_los_velocity=velocity,
                        **volume)
    return model


def starting_point(chains, same, from_same, model, kwargs, sites):
    """Unconstrained medians, from the same field where the metric is."""
    out = {}
    if same is not None:
        out = unconstrained_blocks(same, model, kwargs,
                                   [k for k in sites if k in from_same])
    pool = unconstrained_blocks(chains[0], model, kwargs,
                                [k for k in sites if k not in out]) \
        if any(k not in out for k in sites) else {}
    return {k: jnp.median(jnp.asarray({**pool, **out}[k]), axis=0)
            for k in sites}


def main():
    paths = sys.argv[1:]
    start = time.time()
    inference.plot_corner = lambda *args, **kwargs: None
    trgb_model.TRGBModel.extra_plots = lambda self, samples, fname: []
    probe = candel.get_probe("EDD_TRGB")
    models = [probe.build_model(p, probe.load_data(p)) for p in paths]
    model = shared_model(models[0])
    kwargs = [dynamic_kwargs(m) for m in models]
    config = models[0].config["inference"]
    sites = tuple(sorted(inference._get_sample_site_names(model, kwargs[0])))

    covs, starts = [], []
    for path, kw in zip(paths, kwargs):
        pilots, same_path, from_same = find_pilots(path)
        chains = [raw_samples(p) for p in pilots]
        same = raw_samples(same_path) if same_path else None
        cov = unconstrained_cov(chains, model, kw, sites, same, from_same)
        if cov is None:
            raise SystemExit(f"no pilot for {path}")
        covs.append(cov)
        starts.append(starting_point(chains, same, from_same, model, kw,
                                     sites))
    # Scalars were flattened to length one for the covariance.
    shapes = {k: np.shape(v) for k, v in jax.eval_shape(
        lambda kw: inference_sites(model, kw, sites), kwargs[0]).items()}
    starts = [{k: v.reshape(shapes[k]) for k, v in s.items()} for s in starts]

    def stack(trees):
        return jax.tree.map(lambda *x: jnp.stack(x), *trees)

    kwargs_all, z0, cov_all = stack(kwargs), stack(starts), jnp.stack(covs)
    n_warmup, n_samples = config["num_warmup"], config["num_samples"]
    keys = jax.random.split(jax.random.key(config["seed"]), len(paths))

    def potential_gen(**kw):
        return lambda z: potential_energy(model, (), kw, z)

    init_kernel, sample_kernel = hmc(potential_fn_gen=potential_gen,
                                     algo="NUTS")

    def init_one(z, cov, kw, key):
        return init_kernel(
            z, n_warmup, inverse_mass_matrix={sites: cov},
            dense_mass=[sites], adapt_mass_matrix=False,
            target_accept_prob=config.get("target_accept_prob", 0.8),
            max_tree_depth=config.get("max_tree_depth", 10),
            model_kwargs=kw, rng_key=key)

    step = jax.vmap(lambda state, kw: sample_kernel(state, (), kw))

    @jax.jit
    def run(z, cov, kw, key):
        state = jax.vmap(init_one)(z, cov, kw, key)
        state, _ = jax.lax.scan(lambda s, _: (step(s, kw), None), state,
                                None, length=n_warmup)

        def body(s, _):
            s = step(s, kw)
            return s, (s.z, s.num_steps, s.diverging)
        return jax.lax.scan(body, state, None, length=n_samples)[1]

    t = time.time()
    z, steps, diverging = jax.block_until_ready(
        run(z0, cov_all, kwargs_all, keys))
    fprint(f"sampled {len(paths)} fields in {time.time() - t:.0f} s; mean "
           f"steps {np.round(np.mean(steps, axis=0), 1).tolist()}, "
           f"divergences {np.sum(diverging, axis=0).tolist()}")

    @jax.jit
    def finish(z, kw):
        def one(zi):
            values = constrain_fn(model, (), kw, zi, return_deterministic=True)
            lp, _ = log_density(model, (), kw, {k: values[k] for k in sites})
            return values, lp
        return jax.lax.map(one, z, batch_size=10)

    for i, (path, m) in enumerate(zip(paths, models)):
        samples, lp = finish(jax.tree.map(lambda x: x[:, i], z), kwargs[i])
        inference.get_log_density = lambda *args, lp=lp, **kw: lp
        samples = {k: v for k, v in samples.items()}
        settings = {**m.config["inference"]}
        settings.setdefault("num_chains_harmonic", 10)
        out = inference._postprocess_inference_run(
            m, {}, samples, settings, set(sites))
        inference._save_inference_outputs(m, out[0], out[1], None, *out[2:])
    stats = jax.local_devices()[0].memory_stats() or {}
    print(f"[vectorised] {len(paths)} fields in {time.time() - start:.0f} s; "
          f"peak device memory {stats.get('peak_bytes_in_use', 0) / 1e9:.2f} "
          "GB")


def inference_sites(model, kw, sites):
    """Values of the sampled sites in the unconstrained space, for shapes."""
    trace = handlers.trace(handlers.seed(model, 0)).get_trace(**kw)
    return {k: biject_to(trace[k]["fn"].support).inv(trace[k]["value"])
            for k in sites}


if __name__ == "__main__":
    main()
