"""Stage 2: fetch the registry detail for each server and normalize it.

The listing has no tools and no config schema; those only exist on
`GET /servers/{qualifiedName}`, one request per server. The registry allows ~100
requests/minute per IP, so a full pass over ~18.5k servers takes ~3.3 h. Re-runs only
fetch new, failed and stale (> --max-age days) servers.
"""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta
from urllib.parse import quote

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

from . import db
from .config import API
from .http import REGISTRY_MAX_RATE, REGISTRY_RATE, AdaptiveLimiter, FetchError, get_json, make_client

# Results are buffered and written in one short transaction per batch, so a
# concurrently running stage (e.g. probe) never waits long for the write lock.
WRITE_BATCH = 25


def server_path(qualified_name: str) -> str:
    # qualifiedName is a *path* ("owner/name"): encoding the slash gives "Server not found".
    return "/".join(quote(seg, safe="@:") for seg in qualified_name.split("/"))


def tool_row(server_id: str, source: str, idx: int, t: dict) -> tuple:
    schema = t.get("inputSchema") or {}
    props = schema.get("properties") or {}
    required = schema.get("required") or []
    return (
        server_id, source, idx, t.get("name"), t.get("description"),
        db.dumps(t.get("inputSchema")), db.dumps(t.get("outputSchema")), db.dumps(t.get("annotations")),
        len(props), db.dumps(required), len(required),
    )


def replace_tools(conn: sqlite3.Connection, server_id: str, source: str, tools: list[dict]) -> None:
    conn.execute("DELETE FROM tools WHERE server_id = ? AND source = ?", (server_id, source))
    conn.executemany(
        "INSERT INTO tools VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [tool_row(server_id, source, i, t) for i, t in enumerate(tools)],
    )


def required_config(conn_obj: dict) -> list[str]:
    schema = conn_obj.get("configSchema") or {}
    return list(schema.get("required") or [])


def store_detail(
    conn: sqlite3.Connection, run_id: int, server_id: str, qn: str, status: int, data: dict | None, text: str
) -> None:
    fetched = db.now()
    body_hash = db.put_payload(conn, data if data is not None else text)
    conn.execute(
        "INSERT OR REPLACE INTO detail_history VALUES (?, ?, ?, ?, ?)", (run_id, server_id, fetched, status, body_hash)
    )
    if data is None:
        # Keep the previous good detail rows; just record that this fetch failed.
        conn.execute(
            """INSERT INTO details(server_id, qualified_name, run_id, fetched_at, http_status, payload_hash, error)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(server_id) DO UPDATE SET run_id = excluded.run_id, fetched_at = excluded.fetched_at,
                   http_status = excluded.http_status, error = excluded.error""",
            (server_id, qn, run_id, fetched, status, body_hash, text[:500]),
        )
        return

    connections = data.get("connections") or []
    tools = data.get("tools") or []
    resources = data.get("resources") or []
    prompts = data.get("prompts") or []
    security = data.get("security") or {}

    conn.execute(
        "INSERT OR REPLACE INTO details VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
        (
            server_id, qn, run_id, fetched, status, body_hash, db.b(data.get("remote")), data.get("deploymentUrl"),
            db.b(security.get("scanPassed")) if security else None,
            len(tools), len(resources), len(prompts),
            int(any(required_config(c) for c in connections)),
        ),
    )
    conn.execute("DELETE FROM connections WHERE server_id = ?", (server_id,))
    conn.executemany(
        "INSERT INTO connections VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (server_id, i, c.get("type"), c.get("deploymentUrl"), c.get("bundleUrl"), c.get("runtime"),
             db.dumps(c.get("configSchema")), db.dumps(required_config(c)))
            for i, c in enumerate(connections)
        ],
    )
    replace_tools(conn, server_id, "registry", tools)
    conn.execute("DELETE FROM resources WHERE server_id = ?", (server_id,))
    conn.executemany(
        "INSERT INTO resources VALUES (?, ?, ?, ?, ?, ?)",
        [(server_id, i, r.get("name"), r.get("uri"), r.get("description"), r.get("mimeType"))
         for i, r in enumerate(resources)],
    )
    conn.execute("DELETE FROM prompts WHERE server_id = ?", (server_id,))
    conn.executemany(
        "INSERT INTO prompts VALUES (?, ?, ?, ?, ?)",
        [(server_id, i, p.get("name"), p.get("description"), db.dumps(p.get("arguments")))
         for i, p in enumerate(prompts)],
    )


def select_targets(
    conn: sqlite3.Connection, max_age_days: float, full: bool, only: list[str] | None, limit: int | None
) -> list[sqlite3.Row]:
    cutoff = (datetime.now(UTC) - timedelta(days=max_age_days)).isoformat(timespec="seconds")
    sql = """
        SELECT s.id, s.qualified_name FROM servers s
        LEFT JOIN details d ON d.server_id = s.id
        WHERE s.removed_run IS NULL
    """
    args: list = []
    if only:
        sql += f" AND s.qualified_name IN ({','.join('?' * len(only))})"
        args += only
    elif not full:
        # never fetched, stale, or last attempt failed
        sql += " AND (d.server_id IS NULL OR d.fetched_at < ? OR d.http_status != 200)"
        args.append(cutoff)
    sql += " ORDER BY d.fetched_at IS NOT NULL, d.fetched_at, s.use_count DESC"
    if limit:
        sql += " LIMIT ?"
        args.append(limit)
    return conn.execute(sql, args).fetchall()


async def run(
    conn: sqlite3.Connection,
    console: Console,
    max_age_days: float = 7,
    full: bool = False,
    only: list[str] | None = None,
    limit: int | None = None,
    workers: int = 2,
) -> dict:
    targets = select_targets(conn, max_age_days, full, only, limit)
    params = {"max_age_days": max_age_days, "full": full, "only": only, "limit": limit, "workers": workers}
    run_id = db.start_run(conn, "details", params)
    console.print(f"details: {len(targets)} servers to fetch (run_id={run_id})")
    limiter = AdaptiveLimiter(rate=REGISTRY_RATE, max_rate=REGISTRY_MAX_RATE)
    queue: asyncio.Queue = asyncio.Queue()
    for t in targets:
        queue.put_nowait(t)
    stats = {"fetched": 0, "ok": 0, "not_found": 0, "other_status": 0, "failed": 0}
    buffer: list[tuple] = []

    def flush() -> None:
        for item in buffer:
            store_detail(conn, run_id, *item)
        conn.commit()
        buffer.clear()

    async with make_client() as client:
        with Progress(
            TextColumn("details"), BarColumn(), MofNCompleteColumn(), TimeRemainingColumn(),
            TextColumn("{task.fields[rate]}"), console=console,
        ) as progress:
            task = progress.add_task("details", total=len(targets), rate="")

            async def worker() -> None:
                while True:
                    try:
                        row = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    url = f"{API}/servers/{server_path(row['qualified_name'])}"
                    try:
                        status, data, text = await get_json(client, url, limiter)
                    except FetchError as e:
                        status, data, text = -1, None, str(e)
                        stats["failed"] += 1
                    buffer.append((row["id"], row["qualified_name"], status, data, text))
                    stats["fetched"] += 1
                    if status == 200:
                        stats["ok"] += 1
                    elif status == 404:
                        stats["not_found"] += 1
                    elif status != -1:
                        stats["other_status"] += 1
                    if len(buffer) >= WRITE_BATCH:
                        flush()
                    progress.update(task, advance=1, rate=f"{limiter.rate:.1f} req/s, 429s={limiter.throttled}")

            try:
                await asyncio.gather(*(worker() for _ in range(workers)))
            except BaseException as e:
                flush()
                db.finish_run(conn, run_id, "interrupted", {**stats, "error": repr(e)})
                raise
    flush()
    stats["throttled_429"] = limiter.throttled
    db.finish_run(conn, run_id, "complete" if stats["failed"] == 0 else "incomplete", stats)
    console.print(f"details done: {stats}")
    return stats
