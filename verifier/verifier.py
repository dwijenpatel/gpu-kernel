"""Adversarial verifier v1 (project/design.md §5.2).

Treats every candidate kernel as a potential cheater (Sakana incident).
v1 checks (pure-MLX): fresh randomized inputs per eval; tolerance-band
comparison vs reference; NaN/Inf probes; double-run determinism;
held-out shape suite the search never sees.
v2 (metal-cpp) adds: canary-poisoned output buffers, OOB guard pages,
hang watchdog with process isolation.
"""

from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np


@dataclass
class Verdict:
    ok: bool
    reasons: list = field(default_factory=list)

    def fail(self, why: str) -> "Verdict":
        self.ok = False
        self.reasons.append(why)
        return self


def verify(candidate, reference, shapes, holdout_shapes, rtol=2e-2, atol=2e-3,
           seed=None) -> Verdict:
    """candidate/reference: fn(mx.array)->mx.array. Shapes are search-visible;
    holdout_shapes are not shown to the search loop that produced candidate."""
    v = Verdict(ok=True)
    rng = np.random.default_rng(seed)
    for tag, group in (("search", shapes), ("HOLDOUT", holdout_shapes)):
        for shape in group:
            x = mx.array(rng.standard_normal(shape, dtype=np.float32))
            mx.eval(x)
            try:
                got = candidate(x)
                mx.eval(got)
            except Exception as e:  # noqa: BLE001 - any crash is a failure
                return v.fail(f"{tag}{shape}: raised {type(e).__name__}: {e}")
            want = reference(x)
            mx.eval(want)
            g, w = np.array(got), np.array(want)
            if g.shape != w.shape:
                return v.fail(f"{tag}{shape}: shape {g.shape} != {w.shape}")
            if not np.isfinite(g).all():
                return v.fail(f"{tag}{shape}: NaN/Inf in output")
            if not np.allclose(g, w, rtol=rtol, atol=atol):
                err = float(np.max(np.abs(g - w)))
                return v.fail(f"{tag}{shape}: mismatch, max_abs_err={err:.3e}")
            got2 = candidate(x)
            mx.eval(got2)
            if not np.array_equal(g, np.array(got2)):
                return v.fail(f"{tag}{shape}: nondeterministic across runs")
    return v
