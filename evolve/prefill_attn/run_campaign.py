"""Campaign launcher: OpenEvolve library API + the hardened Sonnet
mutator (init_client hook — not reachable from the YAML/CLI path).

  uv run python evolve/sdpa_decode/run_campaign.py --iterations 200 \
      [--checkpoint evolve/sdpa_decode/openevolve_output/checkpoints/checkpoint_N]
"""

import argparse
import asyncio
import os
import sys

_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(_DIR))
sys.path.insert(0, _DIR)

from openevolve.config import Config  # noqa: E402
from openevolve.controller import OpenEvolve  # noqa: E402

import claude_mutator  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--config", default=os.path.join(_DIR, "config.yaml"))
    ap.add_argument("--seed", default=os.path.join(_DIR, "initial_program.py"),
                    help="starting program; a prior campaign's champion or a "
                         "hand-improved seed skips paying to rediscover it")
    args = ap.parse_args()

    config = Config.from_yaml(args.config)
    for m in config.llm.models:
        m.init_client = claude_mutator.init_client
    for m in config.llm.evaluator_models:
        m.init_client = claude_mutator.init_client

    evolve = OpenEvolve(
        initial_program_path=args.seed,
        evaluation_file=os.path.join(_DIR, "evaluator.py"),
        config=config,
        output_dir=os.path.join(_DIR, "openevolve_output"),
    )
    if args.checkpoint:
        evolve.database.load(args.checkpoint)
        print(f"resumed from {args.checkpoint} "
              f"(iteration {evolve.database.last_iteration})")
    asyncio.run(evolve.run(iterations=args.iterations,
                           checkpoint_path=args.checkpoint))


if __name__ == "__main__":
    main()
