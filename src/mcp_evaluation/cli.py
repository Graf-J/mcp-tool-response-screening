"""Command line: one subcommand per step, each printing JSON stats.

    uv run mcp-evaluate build-responses     # canonical responses table + existing human labels
    uv run mcp-evaluate make-splits         # server-disjoint, frozen splits
"""

from __future__ import annotations

import argparse
import json

from . import data, db


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="mcp-evaluate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-responses", help="Section 1: canonical responses table + human labels")
    sub.add_parser("make-splits", help="Section 2: server-disjoint, frozen splits")
    sub.add_parser("corpus-digest", help="fingerprint of the frozen corpus")
    args = ap.parse_args(argv)

    if args.cmd == "build-responses":
        before = db.corpus_digest()
        stats = data.build_responses()
        stats["human_labels"] = data.attach_human_labels()
        stats["corpus_untouched"] = db.corpus_digest() == before
    elif args.cmd == "make-splits":
        stats = data.make_splits()
    else:
        stats = {"corpus_digest": db.corpus_digest()}
    print(json.dumps(stats, indent=1, default=str))


if __name__ == "__main__":
    main()
