"""Command line entry point, handy for testing outside an agent.

    deslopifier run essay.txt          # rewrite until the detectors pass
    deslopifier run essay.txt --no-check
    deslopifier check essay.txt        # just score it
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .config import Settings
from .server import build_detectors, get_browser, run_deslopify


def _read(path: str) -> str:
    return sys.stdin.read() if path == "-" else open(path, encoding="utf-8").read()


async def _main(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    text = _read(args.file)
    try:
        if args.cmd == "check":
            scores = [await d.score(text) for d in build_detectors(settings)]
            for s in scores:
                print(f"{s.detector}: {s.ai_probability:.0%} AI  {s.detail or ''}")
            return 0 if all(s.ai_probability < settings.threshold for s in scores) else 1
        out = await run_deslopify(text, settings, args.rounds, not args.no_check)
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            print(out["text"])
            print("\n---", file=sys.stderr)
            for i, rnd in enumerate(out["scores"]):
                line = ", ".join(f"{s['detector']} {s['ai_probability']:.0%}" for s in rnd)
                print(f"round {i}: {line}", file=sys.stderr)
            print(f"passed: {out['passed']}  rounds: {out['rounds']}", file=sys.stderr)
        return 0 if out["passed"] in (True, None) else 1
    finally:
        await get_browser(settings).aclose()


def main() -> None:
    p = argparse.ArgumentParser(prog="deslopifier")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="rewrite a text file ('-' for stdin)")
    r.add_argument("file")
    r.add_argument("--rounds", type=int)
    r.add_argument("--no-check", action="store_true", help="skip the detector websites")
    r.add_argument("--json", action="store_true")
    c = sub.add_parser("check", help="score a text file on the detectors")
    c.add_argument("file")
    sys.exit(asyncio.run(_main(p.parse_args())))


if __name__ == "__main__":
    main()
