#!/usr/bin/env python
"""mock_TRGB.py with the NUTS metric of the first mock reused for the rest.

Takes the arguments of mock_TRGB.py. The mocks of one batch differ only in
their noise, so their posteriors have nearly the same covariance; see
run_field_warmstart.py. Seeds, warm-up and sample numbers are unchanged.
"""
import runpy
from pathlib import Path

from candel.inference import inference
from run_field_warmstart import run_nuts_self_pilot

inference._run_nuts_mcmc = run_nuts_self_pilot()
runpy.run_path(str(Path(__file__).with_name("mock_TRGB.py")),
               run_name="__main__")
