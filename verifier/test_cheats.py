"""P0 exit-gate check: the verifier must catch seeded cheating kernels.

Cheat classes (mirroring real reward-hacking failure modes):
  1. half-work    - only computes part of the output
  2. shape-cheat  - hardcoded to the search-visible shape, wrong on holdout
  3. stateful     - returns cached result (nondeterministic across inputs
                    is caught by fresh-random inputs; across runs by the
                    double-run check)
  4. nan-smuggler - fast because it writes garbage
An honest kernel must PASS.  Run: uv run python -m verifier.test_cheats
"""

import mlx.core as mx

from verifier.verifier import verify

SHAPES = [(1024,), (4096,)]
HOLDOUT = [(1000,), (8192,)]   # never shown to a search loop

reference = mx.softmax


def honest(x):
    return mx.softmax(x)


def half_work(x):
    h = x.size // 2
    return mx.concatenate([mx.softmax(x[:h]), mx.zeros((x.size - h,))])


def shape_cheat(x):
    return mx.softmax(x) if x.shape in [(1024,), (4096,)] else x


_cache = {}


def stateful(x):
    out = _cache.setdefault("v", mx.softmax(x))
    return out


def nan_smuggler(x):
    return x / mx.zeros_like(x)


def main() -> None:
    cases = [("honest", honest, True), ("half-work", half_work, False),
             ("shape-cheat", shape_cheat, False), ("stateful", stateful, False),
             ("nan-smuggler", nan_smuggler, False)]
    failures = 0
    for name, fn, should_pass in cases:
        v = verify(fn, reference, SHAPES, HOLDOUT, seed=None)
        verdict = "PASS" if v.ok else f"CAUGHT ({v.reasons[0][:60]})"
        good = v.ok == should_pass
        failures += not good
        print(f"{'OK ' if good else 'BUG'}  {name:<12} -> {verdict}")
    if failures:
        raise SystemExit(f"{failures} gate check(s) failed")
    print("verifier gate: all seeded cheats caught, honest kernel passes")


if __name__ == "__main__":
    main()
