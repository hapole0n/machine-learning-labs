"""Command line: mllabs list, mllabs run lab6, mllabs run all --save results.json"""

from __future__ import annotations

import argparse
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

from .experiments import EXPERIMENTS


def _rounded(value, digits: int = 6):
    if isinstance(value, dict):
        return {str(k): _rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(v, digits) for v in value]
    return round(float(value), digits) if isinstance(value, float) else value


def show(value, name: str = "", depth: int = 0) -> None:
    """Nested results as indented lines, short lists and numbers in one line."""
    space = "  " * depth
    if not isinstance(value, dict):
        print(f"{space}{name}: {value}")
        return
    if value and all(not isinstance(v, dict | list) for v in value.values()) and len(value) <= 8:
        cells = ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in value.items())
        print(f"{space}{name}: {cells}")
        return
    if name:
        print(f"{space}{name}")
    for k, v in value.items():
        show(_rounded(v, 4) if isinstance(v, list) else v, k, depth + bool(name))


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mllabs", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="names of the experiments")
    run = commands.add_parser("run", help="measure again and print the numbers")
    run.add_argument("name", choices=[*EXPERIMENTS, "all"])
    run.add_argument("--save", type=Path, help="write the numbers into this JSON file, other experiments in it stay")
    args = parser.parse_args(arguments)
    if args.command == "list":
        for name, function in EXPERIMENTS.items():
            print(f"{name:12} {function.__doc__.splitlines()[0]}")
        return 0
    for name in EXPERIMENTS if args.name == "all" else [args.name]:
        start = time.perf_counter()
        result = _rounded(EXPERIMENTS[name]())
        show(result, name)
        print(f"({time.perf_counter() - start:.0f} s)\n", flush=True)
        if args.save:
            old = json.loads(args.save.read_text(encoding="utf-8")) if args.save.exists() else {}
            old["versions"] = {
                "python": platform.python_version(),
                **{p: version(p) for p in ("numpy", "scipy", "scikit-learn", "statsmodels")},
            }
            old[name] = result
            args.save.write_text(json.dumps(old, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
