"""Command line:

  python -m gomoku_exp check-pi  --config config.toml   # one tiny call to verify Pi works
  python -m gomoku_exp pilot     --config config.toml   # proposal Section 7
  python -m gomoku_exp run       --config config.toml   # full experiment (States 0-9)
  python -m gomoku_exp analyze   runs/main              # metrics + tests -> runs/main/results
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config


def _ints(text: str | None) -> list[int] | None:
    return None if text is None else [int(x) for x in text.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gomoku_exp")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--config", default="config.toml")
        p.add_argument("--mock", action="store_true", help="use the fake LLM (no API calls)")
        p.add_argument("--out", help="run directory (default: <output_dir>/<name>)")

    p_check = sub.add_parser("check-pi", help="send one short request through Pi")
    p_check.add_argument("--config", default="config.toml")

    p_pilot = sub.add_parser("pilot", help="run the pilot and print the go/no-go summary")
    common(p_pilot)

    p_run = sub.add_parser("run", help="run the experiment state machine")
    common(p_run)
    p_run.add_argument("--conditions", help="comma-separated condition indices (0-5), default all")
    p_run.add_argument("--reps", help="comma-separated replicate indices, default all")
    p_run.add_argument("--skip-baseline", action="store_true")
    p_run.add_argument("--skip-perception", action="store_true")
    p_run.add_argument("--analyze", action="store_true", help="run the analysis afterwards")

    p_an = sub.add_parser("analyze", help="compute metrics and tests from completed logs")
    p_an.add_argument("run_dir")

    args = parser.parse_args(argv)

    if args.command == "analyze":
        from .analysis.report import analyze
        print(f"Wrote {analyze(args.run_dir)}")
        return 0

    cfg = load_config(args.config if Path(args.config).exists() else None)

    if args.command == "check-pi":
        from .agent_tools import query_pi
        reply = query_pi('Reply with exactly {"move": "H8", "confidence": 0.5}',
                         system_prompt="You reply with JSON only.", provider=cfg.model.provider,
                         model=cfg.model.model, timeout=cfg.model.timeout, thinking=cfg.model.thinking)
        print(reply)
        return 0

    if args.mock:
        cfg.mock = True

    if args.command == "pilot":
        from .pilot import run_pilot
        run_dir = Path(args.out or Path(cfg.experiment.output_dir) / ("pilot-mock" if cfg.mock else "pilot"))
        print(Path(run_pilot(cfg, run_dir)).read_text())
        return 0

    if args.command == "run":
        from .experiment import Experiment, RunOptions
        run_dir = Path(args.out or Path(cfg.experiment.output_dir) / cfg.experiment.name)
        opts = RunOptions(conditions=_ints(args.conditions), reps=_ints(args.reps),
                          skip_baseline=args.skip_baseline, skip_perception=args.skip_perception)
        Experiment(cfg, run_dir, opts).run()
        if args.analyze:
            from .analysis.report import analyze
            print(f"Wrote {analyze(run_dir)}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
