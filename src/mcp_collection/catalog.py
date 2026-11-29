"""Stage 1: enumerate every server in the registry.

Why this is more than one loop over pages:

* Without `seed`, `GET /servers` stops after 500 results. With `seed=<int>` the
  order is stable and pagination reaches the end (~186 pages of 100).
* Even then a single pass can miss servers: servers are added while we page, which
  shifts later rows across page boundaries (observed: 3 duplicates + 3 misses in
  one pass of 18.5k). So we repeat passes with fresh seeds until a pass finds
  nothing new.
* As an independent check, `/namespaces?hasServers=true` lists every namespace that
  owns a server; any namespace we never saw is queried directly.
"""

from __future__ import annotations

import random
import sqlite3
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from rich.console import Console

from . import db
from .config import API, api_key
from .http import REGISTRY_MAX_RATE, REGISTRY_RATE, AdaptiveLimiter, get_json, make_client

FetchPage = Callable[..., Awaitable[dict]]

PAGE_SIZE = 100
NS_PAGE_SIZE = 50  # max allowed by /namespaces
MAX_PAGES = 2000  # runaway guard (~200k servers)

KNOWN_FIELDS = {
    "id": "id",
    "qualifiedName": "qualified_name",
    "namespace": "namespace",
    "slug": "slug",
    "displayName": "display_name",
    "description": "description",
    "iconUrl": "icon_url",
    "homepage": "homepage",
    "owner": "owner",
    "createdAt": "created_at",
    "verified": "verified",
    "useCount": "use_count",
    "remote": "remote",
    "isDeployed": "is_deployed",
    "bySmithery": "by_smithery",
    "unlisted": "unlisted",
    "inactive": "inactive",
}
BOOL_FIELDS = {"verified", "remote", "isDeployed", "bySmithery", "unlisted", "inactive"}
IGNORED_FIELDS = {"score"}  # search relevance, always null when browsing


@dataclass
class PassStats:
    seed: int
    pages: int = 0
    rows: int = 0
    unique: int = 0
    new: int = 0
    total_counts: set[int] = field(default_factory=set)


@dataclass
class CatalogResult:
    servers: dict[str, dict]  # id -> listing row
    passes: list[PassStats]
    last_total: int
    namespaces_total: int | None = None
    namespaces_missing: list[str] = field(default_factory=list)
    recovered_from_namespaces: int = 0
    namespaces_without_servers: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        # namespaces_without_servers is reported, not fatal: a namespace whose
        # servers are all unlisted counts as "hasServers" but lists nothing.
        return len(self.servers) >= self.last_total


async def sweep(fetch_page: FetchPage, seed: int, **filters) -> tuple[dict[str, dict], PassStats]:
    """Page through one seeded ordering until an empty page."""
    stats = PassStats(seed=seed)
    found: dict[str, dict] = {}
    for page in range(1, MAX_PAGES + 1):
        d = await fetch_page(page=page, seed=seed, **filters)
        stats.total_counts.add(d["pagination"]["totalCount"])
        rows = d["servers"]
        if not rows:
            break
        stats.pages += 1
        stats.rows += len(rows)
        for row in rows:
            found[row["id"]] = row
    stats.unique = len(found)
    return found, stats


async def enumerate_servers(
    fetch_page: FetchPage,
    min_passes: int = 2,
    max_passes: int = 6,
    seeds: Callable[[], int] = lambda: random.randint(1, 2**31),
    log: Callable[[str], None] = print,
) -> tuple[dict[str, dict], list[PassStats]]:
    """Repeat seeded sweeps until one adds no new server IDs."""
    found: dict[str, dict] = {}
    passes: list[PassStats] = []
    for i in range(max_passes):
        rows, stats = await sweep(fetch_page, seeds())
        new_ids = rows.keys() - found.keys()
        stats.new = len(new_ids)
        # Later passes carry fresher useCount etc., so let them overwrite.
        found.update(rows)
        passes.append(stats)
        log(
            f"pass {i + 1}: seed={stats.seed} pages={stats.pages} rows={stats.rows} "
            f"unique={stats.unique} new={stats.new} totalCount={sorted(stats.total_counts)} "
            f"-> {len(found)} known"
        )
        if i + 1 >= min_passes and stats.new == 0:
            break
    return found, passes


async def list_namespaces(fetch_ns_page: FetchPage) -> tuple[list[str], int]:
    names: list[str] = []
    total = 0
    for page in range(1, MAX_PAGES + 1):
        d = await fetch_ns_page(page=page)
        total = d["pagination"]["totalCount"]
        if not d["namespaces"]:
            break
        names.extend(n["name"] for n in d["namespaces"])
    return names, total


async def collect(
    fetch_page: FetchPage,
    fetch_ns_page: FetchPage | None,
    min_passes: int = 2,
    max_passes: int = 6,
    log: Callable[[str], None] = print,
    seeds: Callable[[], int] = lambda: random.randint(1, 2**31),
) -> CatalogResult:
    found, passes = await enumerate_servers(fetch_page, min_passes, max_passes, seeds, log)
    last_total = max(passes[-1].total_counts)
    result = CatalogResult(servers=found, passes=passes, last_total=last_total)

    if fetch_ns_page is not None:
        names, ns_total = await list_namespaces(fetch_ns_page)
        result.namespaces_total = ns_total
        seen_ns = {s.get("namespace") for s in found.values()}
        missing = sorted(set(names) - seen_ns)
        result.namespaces_missing = missing
        log(f"namespaces: {len(names)} listed (totalCount {ns_total}), {len(missing)} not seen in sweeps")
        for ns in missing:
            rows, _ = await sweep(fetch_page, seed=1, namespace=ns)
            new = rows.keys() - found.keys()
            result.recovered_from_namespaces += len(new)
            found.update(rows)
            if not rows:
                result.namespaces_without_servers.append(ns)
        if missing:
            log(
                f"namespace cross-check recovered {result.recovered_from_namespaces} servers; "
                f"{len(result.namespaces_without_servers)} namespaces returned no servers"
            )
    return result


def listing_row(row: dict, run_id: int) -> dict:
    out = {col: row.get(key) for key, col in KNOWN_FIELDS.items()}
    for key in BOOL_FIELDS:
        out[KNOWN_FIELDS[key]] = db.b(row.get(key))
    extra = {k: v for k, v in row.items() if k not in KNOWN_FIELDS and k not in IGNORED_FIELDS}
    out["extra"] = db.dumps(extra) if extra else None
    out["run_id"] = run_id
    return out


def store(conn: sqlite3.Connection, run_id: int, result: CatalogResult) -> None:
    cols = list(KNOWN_FIELDS.values()) + ["extra"]
    updates = ", ".join(f"{c} = excluded.{c}" for c in cols if c != "id")
    sql = f"""
        INSERT INTO servers ({", ".join(cols)}, first_seen_run, last_seen_run, removed_run)
        VALUES ({", ".join(":" + c for c in cols)}, :run_id, :run_id, NULL)
        ON CONFLICT(id) DO UPDATE SET {updates},
            last_seen_run = excluded.last_seen_run, removed_run = NULL
    """
    for row in result.servers.values():
        conn.execute(sql, listing_row(row, run_id))
        conn.execute(
            "INSERT OR REPLACE INTO listing_snapshot(run_id, server_id, use_count, payload_hash) VALUES (?, ?, ?, ?)",
            (run_id, row["id"], row.get("useCount"), db.put_payload(conn, row)),
        )
    if result.complete:
        # Only a complete enumeration may declare a server gone.
        conn.execute(
            "UPDATE servers SET removed_run = ? WHERE last_seen_run < ? AND removed_run IS NULL",
            (run_id, run_id),
        )
    conn.commit()


async def run(conn: sqlite3.Connection, min_passes: int, max_passes: int, console: Console) -> CatalogResult:
    run_id = db.start_run(conn, "catalog", {"min_passes": min_passes, "max_passes": max_passes})
    # Sequential and just under the ~100 req/min registry limit.
    limiter = AdaptiveLimiter(rate=REGISTRY_RATE, max_rate=REGISTRY_MAX_RATE)
    try:
        async with make_client() as client, make_client(
            headers={"Authorization": f"Bearer {api_key()}"}
        ) as auth_client:

            async def fetch_page(page: int, seed: int, **filters) -> dict:
                params = {"pageSize": PAGE_SIZE, "page": page, "seed": seed, **filters}
                status, data, text = await get_json(client, f"{API}/servers", limiter, params)
                if data is None:
                    raise RuntimeError(f"/servers page {page} -> HTTP {status}: {text[:200]}")
                return data

            async def fetch_ns_page(page: int) -> dict:
                params = {"hasServers": "true", "pageSize": NS_PAGE_SIZE, "page": page}
                status, data, text = await get_json(auth_client, f"{API}/namespaces", limiter, params)
                if data is None:
                    raise RuntimeError(f"/namespaces page {page} -> HTTP {status}: {text[:200]}")
                return data

            result = await collect(fetch_page, fetch_ns_page, min_passes, max_passes, console.print)
    except BaseException as e:
        db.finish_run(conn, run_id, "interrupted" if isinstance(e, KeyboardInterrupt) else "failed", {"error": repr(e)})
        raise

    store(conn, run_id, result)
    stats = {
        "servers": len(result.servers),
        "last_total_count": result.last_total,
        "passes": [
            {"seed": p.seed, "pages": p.pages, "rows": p.rows, "unique": p.unique, "new": p.new,
             "total_counts": sorted(p.total_counts)}
            for p in result.passes
        ],
        "namespaces_total": result.namespaces_total,
        "namespaces_missing_from_sweeps": len(result.namespaces_missing),
        "recovered_from_namespaces": result.recovered_from_namespaces,
        "namespaces_without_servers": result.namespaces_without_servers,
        "throttled_429": limiter.throttled,
    }
    db.finish_run(conn, run_id, "complete" if result.complete else "incomplete", stats)
    verdict = "[green]COMPLETE" if result.complete else "[red]INCOMPLETE"
    console.print(
        f"{verdict}[/] {len(result.servers)} unique servers vs totalCount {result.last_total}; "
        f"429s: {limiter.throttled}; run_id={run_id}"
    )
    return result
