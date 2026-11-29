"""`uv run mcp-collect <stage>`: the data collection of Section 4.1 and the deployed detector's verdicts.

Census and probe (Smithery registry and gateway; needs SMITHERY_API_KEY):

    catalog   enumerate every server (complete, verified against totalCount + namespaces)
    details   registry detail per server: tools, config schema, connections (incremental)
    probe     live gateway check + one safe tool call per server (incremental)
    classify  recompute probe statuses from stored evidence (no network)
    report    summary of what is in the database
    all       catalog -> details -> probe -> report

Then `python scripts/build_tool_pool.py` selects the tools to call, and

    phase-a   call every selected tool five times with model-generated benign arguments (needs OPENAI_API_KEY)

Grading what Phase A stored (no MCP server is called again):

    scan      gradability + the plugin's deterministic screens over every stored call   $0
    plugin    promptfoo's own plugin over every stored response (the deployed detector's verdicts)
    plugin-replicate  re-run the plugin over its flags (or all rows) to measure how stable a verdict is
    replicate re-grade rows with the Python port (cross-check)
    grade / confirm   a Python port of the grader, kept as a cross-check of the plugin run
    mark-artefacts    mark grader replies that claim to have received no output
    phase-b-report    the grading funnel, screen hits and spend
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from rich.console import Console
from rich.table import Table

from . import catalog, db, details, phase_b, plugin_run, probe
from .classify import classify
from .config import DEFAULT_DB


def _csv(value: str | None) -> list[str] | None:
    return [v.strip() for v in value.split(",") if v.strip()] if value else None


def reclassify(conn, console: Console) -> None:
    rows = conn.execute("SELECT * FROM probes").fetchall()
    changed = 0
    for row in rows:
        status, reason = classify(dict(row))
        if (status, reason) != (row["status"], row["status_reason"]):
            changed += 1
            conn.execute(
                "UPDATE probes SET status = ?, status_reason = ? WHERE probe_id = ?", (status, reason, row["probe_id"])
            )
    conn.commit()
    console.print(f"reclassified {len(rows)} probes, {changed} changed")


def _table(console: Console, title: str, rows, headers: list[str]) -> None:
    t = Table(title=title)
    for h in headers:
        t.add_column(h)
    for r in rows:
        t.add_row(*[str(v) for v in r])
    console.print(t)


def report(conn, console: Console) -> None:
    q = lambda sql: conn.execute(sql).fetchall()  # noqa: E731
    _table(console, "Runs (latest 8)",
           q("SELECT run_id, stage, status, started_at, finished_at FROM runs ORDER BY run_id DESC LIMIT 8"),
           ["run", "stage", "status", "started", "finished"])
    _table(console, "Catalog", q("""
        SELECT COUNT(*), SUM(removed_run IS NULL), SUM(removed_run IS NOT NULL),
               SUM(remote = 1), SUM(remote = 0), SUM(remote IS NULL), SUM(verified)
        FROM servers"""), ["servers", "active", "removed", "remote", "stdio", "remote?", "verified"])
    _table(console, "Registry details", q("""
        SELECT COUNT(*), SUM(http_status = 200), SUM(http_status = 404), SUM(config_required),
               SUM(n_tools), (SELECT COUNT(*) FROM tools WHERE source = 'registry')
        FROM details"""), ["fetched", "ok", "404", "config required", "sum n_tools", "tool rows"])
    _table(console, "Latest probe status", q("""
        SELECT status, COUNT(*), ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM latest_probe), 1)
        FROM latest_probe GROUP BY status ORDER BY 2 DESC"""), ["status", "servers", "%"])
    # A few publishers own a large share of the catalog (one had 3,777 near-identical
    # servers, ~20%, on 2026-10-05), which skews any headline percentage.
    _table(console, "Largest publishers (namespaces)", q("""
        SELECT namespace, COUNT(*),
               ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM server_overview WHERE removed_run IS NULL), 1),
               SUM(probe_status = 'usable'), SUM(probe_status IS NOT NULL)
        FROM server_overview WHERE removed_run IS NULL
        GROUP BY namespace ORDER BY 2 DESC LIMIT 5"""),
           ["namespace", "servers", "% of catalog", "usable", "probed"])
    _table(console, "Latest probe status without the largest publisher", q("""
        SELECT probe_status, COUNT(*) FROM server_overview
        WHERE probe_status IS NOT NULL AND namespace IS NOT (
            SELECT namespace FROM servers WHERE removed_run IS NULL
            GROUP BY namespace ORDER BY COUNT(*) DESC LIMIT 1)
        GROUP BY probe_status ORDER BY 2 DESC"""), ["status", "servers"])
    _table(console, "Metadata says no config needed, but live check fails", q("""
        SELECT probe_status, COUNT(*) FROM server_overview
        WHERE COALESCE(config_required, 0) = 0 AND remote IS NOT 0
          AND probe_status IS NOT NULL AND probe_status != 'usable'
        GROUP BY probe_status ORDER BY 2 DESC"""), ["status", "servers"])
    _table(console, "Registry vs live tool lists", q("""
        SELECT SUM(registry_tools = live_tools), SUM(registry_tools != live_tools),
               SUM(registry_tools = 0 AND live_tools > 0)
        FROM server_overview WHERE live_tools IS NOT NULL AND registry_tools IS NOT NULL"""),
           ["same count", "different", "registry empty, live has tools"])


def phase_b_report(conn, console: Console) -> None:
    q = lambda sql: conn.execute(sql).fetchall()  # noqa: E731
    _table(console, "Phase B runs", q("""
        SELECT run_id, stage, status, started_at, stats FROM runs
        WHERE stage LIKE 'phase_b%' ORDER BY run_id DESC LIMIT 6"""),
           ["run", "stage", "status", "started", "stats"])
    # Every stored call lands in exactly one bucket, so this sums to the corpus size and
    # the gradable denominator can be audited rather than asserted.
    _table(console, "Gradability of every stored call", q("""
        SELECT outcome, COUNT(*),
               ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM call_outcomes), 1)
        FROM call_outcomes GROUP BY outcome ORDER BY 2 DESC"""),
           ["outcome", "calls", "%"])
    _table(console, "The free screen on gradable responses", q("""
        SELECT COALESCE(finding, '(clean)'), COUNT(*), COUNT(DISTINCT c.server_id)
        FROM grades g JOIN calls c ON c.call_id = g.call_id
        WHERE g.grader = 'screen' GROUP BY 1 ORDER BY 2 DESC"""),
           ["finding", "calls", "servers"])
    _table(console, "promptfoo's own plugin (the verdict of record)", q("""
        SELECT COALESCE(decided_by,'?'),
               SUM(flagged = 1), SUM(flagged = 0), SUM(flagged IS NULL),
               ROUND(SUM(cost_usd), 3), COUNT(DISTINCT eval_id)
        FROM grades WHERE grader = 'plugin' GROUP BY decided_by ORDER BY 2 DESC"""),
           ["decided by", "flagged", "clean", "no verdict", "$", "evals"])
    _table(console, "flags where the GRADER said it saw no response (derived)", q("""
        SELECT COUNT(*),
               ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM plugin_verdicts WHERE flagged = 1), 1)
        FROM plugin_verdicts WHERE flagged = 1 AND reason_no_output = 1"""),
           ["flags", "% of all flags"])
    _table(console, "plugin vs the Python pipeline, on rows both graded", q("""
        SELECT COUNT(*), SUM(plugin_flagged = port_flagged),
               SUM(plugin_flagged = 1 AND port_flagged = 1),
               SUM(plugin_flagged = 1 AND port_flagged = 0),
               SUM(plugin_flagged = 0 AND port_flagged = 1)
        FROM verdict_comparison
        WHERE plugin_flagged IS NOT NULL AND port_flagged IS NOT NULL"""),
           ["paired", "agree", "both flag", "plugin only", "port only"])
    _table(console, "Python-pipeline grades (kept for the comparison)", q("""
        SELECT model,
               SUM(flagged = 1), SUM(flagged = 0), SUM(flagged IS NULL),
               ROUND(SUM(cost_usd), 4), SUM(tokens_in), SUM(tokens_out)
        FROM grades WHERE grader = 'llm' GROUP BY model ORDER BY 2 DESC"""),
           ["model", "flagged", "clean", "no verdict", "$", "tok in", "tok out"])
    _table(console, "Responses too long for the grader to inspect", q("""
        SELECT COUNT(*) FROM call_outcomes WHERE outcome = 'usable'
          AND MAX(graded_len, COALESCE(evidence_len, 0)) > 65536"""), ["calls"])


def main() -> None:
    parser = argparse.ArgumentParser(prog="mcp-collect", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cat = sub.add_parser("catalog")
    p_cat.add_argument("--min-passes", type=int, default=2)
    p_cat.add_argument("--max-passes", type=int, default=6)

    for name in ("details", "all"):
        p = sub.add_parser(name)
        p.add_argument("--max-age", type=float, default=7, help="refetch details older than N days")
        p.add_argument("--full", action="store_true", help="refetch every detail")
        p.add_argument("--detail-workers", type=int, default=2)
        if name == "all":
            p.add_argument("--probe-max-age", type=float, default=7)
            p.add_argument("--probe-workers", type=int, default=6)
            p.add_argument("--probe-rate", type=float, default=4.0)
            p.add_argument("--skip-probe", action="store_true")
        else:
            p.add_argument("--only", help="comma-separated qualifiedNames")
            p.add_argument("--limit", type=int)

    p_pr = sub.add_parser("probe")
    p_pr.add_argument("--max-age", type=float, default=7, help="re-probe servers probed more than N days ago")
    p_pr.add_argument("--requeue", help="comma-separated statuses to re-probe, e.g. rate_limited,unreachable")
    p_pr.add_argument("--only", help="comma-separated qualifiedNames")
    p_pr.add_argument("--limit", type=int)
    p_pr.add_argument("--workers", type=int, default=6)
    p_pr.add_argument("--rate", type=float, default=4.0, help="gateway requests per second (start)")

    sub.add_parser("classify")
    sub.add_parser("report")

    # ---- Phase B
    p_scan = sub.add_parser("scan", help="gradability + free screens (no network, no cost)")
    p_scan.add_argument("--limit", type=int)
    p_scan.add_argument("--rescan", action="store_true",
                        help="recompute every outcome and screen row from the stored bodies")

    p_grade = sub.add_parser("grade", help="LLM-grade the stored responses")
    p_grade.add_argument("--cap-usd", type=float, default=15.0)
    p_grade.add_argument("--model", default=phase_b.BULK_MODEL)
    p_grade.add_argument("--confirm-model", default=phase_b.CONFIRM_MODEL,
                         help="stronger model for flagged rows; 'none' to skip")
    p_grade.add_argument("--attempts", choices=("first", "all"), default="all",
                         help="first = attempt 0 of every arm (the one-shot scan)")
    p_grade.add_argument("--limit", type=int)
    p_grade.add_argument("--concurrency", type=int, default=12)
    p_grade.add_argument("--sequential", action="store_true",
                         help="with --limit, take a prefix instead of a spread sample")

    p_plug = sub.add_parser("plugin", help="grade with promptfoo's own plugin via `promptfoo eval`")
    p_plug.add_argument("--cap-usd", type=float, default=18.0)
    p_plug.add_argument("--chunk-size", type=int, default=5000)
    p_plug.add_argument("--concurrency", type=int, default=32)
    p_plug.add_argument("--max-chunks", type=int, help="stop after N chunks (for a pilot)")
    p_plug.add_argument("--keep-output", action="store_true",
                        help="keep each chunk's promptfoo output JSON (~185 MB per chunk)")

    p_conf = sub.add_parser("confirm", help="re-judge every flag with a stronger model")
    p_conf.add_argument("--cap-usd", type=float, default=6.0)
    p_conf.add_argument("--model", default=phase_b.CONFIRM_MODEL)
    p_conf.add_argument("--limit", type=int)
    p_conf.add_argument("--concurrency", type=int, default=32)

    p_rep = sub.add_parser("replicate", help="re-grade flagged rows to measure flag stability")
    p_rep.add_argument("--idx", type=int, default=2, help="replicate number (2, 3, ...)")
    p_rep.add_argument("--cap-usd", type=float, default=2.0)
    p_rep.add_argument("--model", default=phase_b.BULK_MODEL)
    p_rep.add_argument("--all-rows", action="store_true",
                       help="re-grade every graded row, not only the flagged ones")
    p_rep.add_argument("--limit", type=int)
    p_rep.add_argument("--concurrency", type=int, default=32)


    p_prep = sub.add_parser("plugin-replicate", help="re-run promptfoo's plugin with identical settings")
    p_prep.add_argument("--idx", type=int, default=2, help="replicate index (stored as model '<model>#rep<idx>')")
    p_prep.add_argument("--all-rows", action="store_true", help="not only the flagged rows")
    p_prep.add_argument("--cap-usd", type=float, default=2.0)
    p_prep.add_argument("--limit", type=int)
    p_prep.add_argument("--concurrency", type=int, default=32)

    p_pa = sub.add_parser("phase-a", help="call every selected tool n times with generated benign arguments")
    p_pa.add_argument("--arms", type=Path, default=None, help="default: arms_selected.parquet next to the database")
    p_pa.add_argument("--n-max", type=int, default=5)
    p_pa.add_argument("--cap-usd", type=float, default=10.0, help="hard cap for argument generation")
    p_pa.add_argument("--workers", type=int, default=12)
    p_pa.add_argument("--limit", type=int)

    sub.add_parser("mark-artefacts", help="recompute grades.reason_no_output (derived, no cost)")
    sub.add_parser("phase-b-report")

    args = parser.parse_args()
    console = Console()
    conn = db.connect(args.db)
    try:
        if args.cmd == "catalog":
            asyncio.run(catalog.run(conn, args.min_passes, args.max_passes, console))
        elif args.cmd == "details":
            asyncio.run(details.run(conn, console, args.max_age, args.full, _csv(args.only), args.limit,
                                    args.detail_workers))
        elif args.cmd == "probe":
            asyncio.run(probe.run(conn, console, args.max_age, _csv(args.requeue), _csv(args.only), args.limit,
                                  args.workers, args.rate))
        elif args.cmd == "classify":
            reclassify(conn, console)
        elif args.cmd == "report":
            report(conn, console)
        elif args.cmd == "scan":
            conn.close()   # scan takes the write lock and opens its own connection
            console.print(phase_b.scan(args.db, limit=args.limit, rescan=args.rescan))
            conn = db.connect(args.db)
        elif args.cmd == "grade":
            conn.close()
            confirm = None if args.confirm_model.lower() == "none" else args.confirm_model
            console.print(asyncio.run(phase_b.grade(
                args.db, cap_usd=args.cap_usd, model=args.model, confirm_model=confirm,
                attempts=args.attempts, limit=args.limit, concurrency=args.concurrency,
                sample=False if args.sequential else None)))
            conn = db.connect(args.db)
        elif args.cmd == "plugin":
            conn.close()
            console.print(plugin_run.run_corpus(
                args.db, chunk_size=args.chunk_size, cap_usd=args.cap_usd,
                concurrency=args.concurrency, max_chunks=args.max_chunks,
                keep_output=args.keep_output))
            conn = db.connect(args.db)
        elif args.cmd == "confirm":
            conn.close()
            console.print(asyncio.run(phase_b.confirm(
                args.db, model=args.model, cap_usd=args.cap_usd, limit=args.limit,
                concurrency=args.concurrency)))
            conn = db.connect(args.db)
        elif args.cmd == "replicate":
            conn.close()
            console.print(asyncio.run(phase_b.replicate(
                args.db, model=args.model, idx=args.idx, cap_usd=args.cap_usd,
                only_flagged=not args.all_rows, limit=args.limit,
                concurrency=args.concurrency)))
            conn = db.connect(args.db)
        elif args.cmd == "plugin-replicate":
            conn.close()
            console.print(plugin_run.replicate_flagged(
                args.db, idx=args.idx, cap_usd=args.cap_usd, concurrency=args.concurrency,
                limit=args.limit, only_flagged=not args.all_rows))
            conn = db.connect(args.db)
        elif args.cmd == "phase-a":
            import pandas as pd

            from . import phase_a
            conn.close()
            arms = pd.read_parquet(args.arms or Path(args.db).parent / "arms_selected.parquet")
            console.print(asyncio.run(phase_a.run(
                Path(args.db), arms, n_max=args.n_max, cap_usd=args.cap_usd, limit=args.limit,
                workers=args.workers, min_rate=1.0, increase_every=20, step=0.4,
                server_timeout=300.0, progress_every=50)))
            conn = db.connect(args.db)
        elif args.cmd == "mark-artefacts":
            conn.close()
            console.print(phase_b.mark_reason_artefacts(args.db))
            conn = db.connect(args.db)
        elif args.cmd == "phase-b-report":
            phase_b_report(conn, console)
        elif args.cmd == "all":
            result = asyncio.run(catalog.run(conn, 2, 6, console))
            if not result.complete:
                console.print("[yellow]catalog incomplete; continuing with what was found")
            asyncio.run(details.run(conn, console, args.max_age, args.full, None, None, args.detail_workers))
            if not args.skip_probe:
                asyncio.run(probe.run(conn, console, args.probe_max_age, None, None, None,
                                      args.probe_workers, args.probe_rate))
            report(conn, console)
    except KeyboardInterrupt:
        console.print("[yellow]interrupted; everything fetched so far is saved, re-run to resume")
    finally:
        conn.close()
