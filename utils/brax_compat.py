"""Compatibility shims for brax 0.10.1 with mujoco 3.2.6 (no effect on numerics)."""

import numpy as np
from mujoco import mjx

if not hasattr(mjx, "ncon"):
    # brax.contact.get calls mjx.ncon, removed after mujoco 3.1.5.
    mjx.ncon = lambda sys: mjx.make_data(sys).ncon

from brax.io import json as _brax_json

_dumps = _brax_json.dumps


def _dumps_np_rgba(sys, states):
    # brax.io.json compares geom_rgba with a Python list, which fails for jax arrays.
    return _dumps(sys.replace(geom_rgba=np.asarray(sys.geom_rgba)), states)


_brax_json.dumps = _dumps_np_rgba
