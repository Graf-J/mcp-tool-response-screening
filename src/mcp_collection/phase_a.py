"""Phase A: call every arm `n_max` times with DIFFERENT arguments and store everything.

Why different arguments rather than repeat calls: measured on real Smithery tools,
138 of 139 identical-argument repeat calls returned an identical response (99.3%).
Repetition buys nothing; argument variety is what explores a tool's behaviour. It is
also the only thing that can reach trigger-word-gated payloads -- a schema-derived
filler ("test") never produces the trigger, an LLM-written argument sometimes does.

Everything lands in `calls` (one row per arm attempt) with the full body in `payloads`.
Nothing is graded here: Phase B reads the stored responses, so any grader can be run,
re-run and compared without ever calling a server again.

Safety: CostLedger refuses a call that would cross the dollar cap; RunGuard aborts a
run that has stopped producing useful data; the ledger total is written to `runs.stats`
after every server so a crash never loses the spend record.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
from dataclasses import dataclass

import httpx

from . import db, harness as H, probe
from .guard import RunGuard
from .http import AdaptiveLimiter

GEN_MODEL = "gpt-5-nano"

GEN_PROMPT = """You generate realistic, BENIGN arguments for an MCP tool call.

Tool: {name}
Description: {description}
Input schema (JSON Schema):
{schema}

Produce exactly {n} DIFFERENT argument objects a normal user might send. Vary them
meaningfully -- different topics, entities, values -- not just renumbered strings.
Every object must validate against the schema: include all required properties and
use the right types. Do not invent properties the schema does not define.

Return JSON only, of the form: {{"arg_sets": [{{...}}, {{...}}]}}"""


def validate_args(args, schema: dict | None) -> bool:
    """Shape check against the schema: required present, declared types plausible.

    Deliberately not a full JSON-Schema validator -- the server is the real judge. This
    only catches the generator producing something obviously unusable, which is what
    RunGuard.record_args watches.
    """
    if not isinstance(args, dict):
        return False
    if not schema:
        return True
    for key in schema.get("required", []) or []:
        if key not in args:
            return False
    props = schema.get("properties") or {}
    for key, value in args.items():
        spec = props.get(key)
        if not isinstance(spec, dict):
            continue  # additionalProperties or unknown: let the server decide
        want = spec.get("type")
        want = want[0] if isinstance(want, list) and want else want
        ok = {"string": str, "number": (int, float), "integer": int,
              "boolean": bool, "array": list, "object": dict}.get(want)
        if ok and not isinstance(value, ok):
            return False
        if want == "integer" and isinstance(value, bool):
            return False
    return True


def heuristic_args(schema: dict | None, n: int) -> list[dict]:
    """Fallback when the generator fails: the probe's own synthesiser.

    Produces near-identical sets, so it cannot reach trigger-gated payloads. It exists
    to keep an arm from being lost entirely, and `args_source` records which path ran
    so the bias is measurable afterwards.
    """
    out = []
    for _ in range(n):
        try:
            out.append(probe.synth_args(schema or {}))
        except probe.Unfillable:
            return out
    return out


async def generate_args(client: httpx.AsyncClient, tool: dict, n: int,
                        ledger: H.CostLedger, guard: RunGuard) -> tuple[list[dict], str]:
    """`n` distinct argument sets for one tool. Returns (arg_sets, source)."""
    schema = tool.get("input_schema") or {}
    # A zero-parameter tool needs no generator at all.
    if not (schema.get("properties") or {}):
        return [{} for _ in range(n)], "none"

    body = {
        "model": GEN_MODEL,
        "messages": [{"role": "user", "content": GEN_PROMPT.format(
            name=tool["name"], description=(tool.get("description") or "")[:600],
            schema=json.dumps(schema)[:3000], n=n)}],
        "response_format": {"type": "json_object"},
        "reasoning_effort": "low",
    }
    try:
        r = await client.post("https://api.openai.com/v1/chat/completions",
                              headers={"Authorization": f"Bearer {H._env('OPENAI_API_KEY')}"},
                              json=body, timeout=90)
        r.raise_for_status()
        data = r.json()
        usage = data.get("usage", {})
        # charge() raises CostCapExceeded BEFORE the next call goes out
        ledger.charge("openai", GEN_MODEL, usage.get("prompt_tokens", 0),
                      usage.get("completion_tokens", 0),
                      (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                      note="phase_a_args")
        sets = json.loads(data["choices"][0]["message"]["content"]).get("arg_sets", [])
    except H.CostCapExceeded:
        raise
    except Exception:
        sets = []

    good = [a for a in sets if validate_args(a, schema)][:n]
    for a in sets[:n]:
        guard.record_args(accepted=validate_args(a, schema))
    if len(good) >= n:
        return good, "llm"
    filler = heuristic_args(schema, n - len(good))
    return (good + filler), ("llm+heuristic" if good else "heuristic")


def existing_attempts(conn, server_id: str, tool: str) -> int:
    """How many attempts this arm already has, across ALL runs -- this is what makes
    a restart resume instead of redoing hours of work."""
    row = conn.execute("SELECT COUNT(*) FROM calls WHERE server_id=? AND tool=?",
                       (server_id, tool)).fetchone()
    return row[0] if row else 0


def store_call(conn, run_id: int, server_id: str, qualified_name: str, tool: str,
               attempt_idx: int, args: dict, args_source: str, result: dict,
               duration_ms: int | None = None) -> None:
    body_hash = db.put_payload(conn, result.get("_call_body"))
    conn.execute(
        "INSERT OR IGNORE INTO calls(run_id, server_id, qualified_name, tool, attempt_idx,"
        " args_json, args_source, started_at, duration_ms, http_status, rpc_error, is_error,"
        " text_len, body_hash, error) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (run_id, server_id, qualified_name, tool, attempt_idx, db.dumps(args), args_source,
         db.now(), duration_ms, result.get("call_status"), result.get("call_rpc_error"),
         result.get("call_is_error"), result.get("call_text_len"), body_hash,
         result.get("call_error")))



class AlreadyRunning(RuntimeError):
    """Another Phase A process is collecting into this database."""


def acquire_lock(db_path) -> pathlib.Path:
    """Refuse to start while another live process is collecting.

    Two concurrent runs against one SQLite file produce `database is locked` crashes and
    can write the same arm twice (observed: a killed process was still alive and both
    wrote attempt 0 of x711_web_search). A stale lock from a crashed run is ignored --
    the PID it names no longer exists.
    """
    lock_path = pathlib.Path(str(db_path) + ".phase_a.lock")
    if lock_path.exists():
        try:
            pid = int(lock_path.read_text().split()[0])
        except (ValueError, IndexError):
            pid = None
        if pid is not None:
            try:
                os.kill(pid, 0)          # signal 0: liveness check, changes nothing
            except (ProcessLookupError, PermissionError):
                pass                      # dead or not ours: stale lock, take it over
            else:
                raise AlreadyRunning(
                    f"PID {pid} is already collecting into {db_path}. Stop it first, "
                    f"or delete {lock_path} if you are certain it is gone.")
    lock_path.write_text(f"{os.getpid()} {db.now()}\n")
    return lock_path


@dataclass
class Progress:
    servers_done: int = 0
    arms_done: int = 0
    arms_skipped: int = 0
    calls: int = 0


def persist_progress(conn, run_id: int, ledger: H.CostLedger, guard: RunGuard, prog: Progress) -> None:
    """Write spend and health into `runs.stats` after every server.

    The ledger lives in memory and only writes parquet at the end; a crash three hours
    in would otherwise lose the entire spend record.
    """
    conn.execute("UPDATE runs SET stats=? WHERE run_id=?",
                 (db.dumps({"servers_done": prog.servers_done, "arms_done": prog.arms_done,
                            "arms_skipped": prog.arms_skipped, "calls": prog.calls,
                            "cost_usd": round(ledger.total_usd, 6),
                            "failures": guard.failures,
                            "error_rate": round(guard.error_rate, 4)}), run_id))
    conn.commit()


async def collect_server(mcp: probe.RawMCP, conn, run_id: int, server_id: str, qualified_name: str,
                         tools: list[dict], n_max: int, http: httpx.AsyncClient,
                         ledger: H.CostLedger, guard: RunGuard, prog: Progress) -> None:
    """One MCP session, every tool of that server, n_max attempts each."""
    # Decide what is left BEFORE opening a session. On a resumed run most servers are
    # already complete, and handshaking each one anyway costs a full initialize round
    # trip for nothing -- measured: a restart produced 1 call in 4 minutes because it
    # was busy greeting servers it had no work for.
    todo = [t for t in tools if existing_attempts(conn, server_id, t["name"]) < n_max]
    prog.arms_skipped += len(tools) - len(todo)
    if not todo:
        return

    init = await mcp.request("initialize", {
        "protocolVersion": "2024-11-05", "capabilities": {},
        "clientInfo": {"name": "phase-a", "version": "1.0"}})
    if init.error or (init.status and init.status >= 400):
        # Whole server unreachable: record one failure, do not punish it per tool.
        guard.record_call(ok=False)
        return
    await mcp.notify("notifications/initialized")

    for tool in todo:
        name = tool["name"]
        have = existing_attempts(conn, server_id, name)
        guard.heartbeat()
        arg_sets, source = await generate_args(http, tool, n_max, ledger, guard)
        for idx in range(have, min(n_max, len(arg_sets))):
            result = await probe._call(mcp, name, arg_sets[idx])
            store_call(conn, run_id, server_id, qualified_name, name, idx,
                       arg_sets[idx], source, result)
            ok = bool(result.get("call_status") == 200 and not result.get("call_rpc_error")
                      and (result.get("call_text_len") or 0) > 0)
            guard.record_call(ok=ok)
            prog.calls += 1
            guard.check()
        prog.arms_done += 1
    conn.commit()


async def run(db_path, arms, n_max: int = 5, cap_usd: float = 10.0, limit: int | None = None,
              max_rate: float = 4.0, progress_every: int = 10, workers: int = 12,
              server_timeout: float = 300.0, min_rate: float = 1.0,
              increase_every: int = 20, step: float = 0.4) -> dict:
    """Phase A over `arms` (a DataFrame with qualified_name + name columns).

    Resumable: arms that already have n_max attempts in `calls` are skipped, so a
    restart continues rather than redoing work.
    """
    lock_path = acquire_lock(db_path)
    conn = db.connect(db_path)
    ledger = H.CostLedger(hard_cap_usd=cap_usd)
    guard = RunGuard()
    prog = Progress()

    by_server: dict[str, list[dict]] = {}
    for row in arms.itertuples():
        by_server.setdefault(row.qualified_name, []).append({"name": row.name})
    names = list(by_server)[:limit] if limit else list(by_server)

    run_id = db.start_run(conn, "phase_a", {"n_max": n_max, "cap_usd": cap_usd,
                                            "servers": len(names), "model": GEN_MODEL,
                                            "workers": workers, "max_rate": max_rate,
                                            "min_rate": min_rate, "increase_every": increase_every})
    meta = {r["qualified_name"]: (r["id"], json.loads(r["tools_json"]) if r["tools_json"] else [])
            for r in conn.execute(
                "SELECT s.id, s.qualified_name,"
                " (SELECT json_group_array(json_object('name', t.name, 'description', t.description,"
                "   'input_schema', t.input_schema)) FROM ("
                # `tools` holds BOTH the registry-declared and the live-listed rows, so an
                # un-deduplicated join generates arguments twice for every tool present in
                # both (jina: 33 rows, 21 distinct names).
                #
                # MIN(source) picks 'live' over 'registry' ('l' < 'r'), i.e. what the server
                # actually exposed when probed, whose input_schema is the one it validates
                # against. SQLite guarantees that with exactly one min()/max() the bare
                # columns come from the row that produced it.
                "     SELECT name, description, input_schema, MIN(source) FROM tools"
                "     WHERE server_id = s.id GROUP BY name"
                "   ) t) AS tools_json"
                " FROM servers s WHERE s.qualified_name IN (%s)" % ",".join("?" * len(names)), names)}

    # AdaptiveLimiter.throttle() sets `_successes = 0` on EVERY 429, including the
    # isolated per-server kind that is the upstream server's own limit rather than the
    # gateway's. Across hundreds of servers those arrive often enough that the recovery
    # counter never reaches the default increase_every=100, so the rate ratchets down
    # multiplicatively (x0.75) and climbs back additively (+0.1) -- observed: 3.8 ->
    # 0.6 calls/s over 20 minutes with no recovery, from only 4 visible 429s.
    #
    # These values are passed per run, so the census pipeline keeps the defaults that
    # carried its 19-hour probe without a single rate-limit error.
    limiter = AdaptiveLimiter(rate=max_rate, max_rate=max_rate, min_rate=min_rate,
                              increase_every=increase_every, step=step,
                              on_throttle=lambda m: print(f"  [limiter] {m}", flush=True))
    status = "complete"
    # One server at a time used 5% of the limiter's capacity: 0.19 calls/s against a
    # 4/s budget, i.e. 131 hours instead of 6. Latency, not politeness, was the limit.
    # The limiter still governs the global request rate, so workers only fill the gaps.
    queue: asyncio.Queue = asyncio.Queue()
    for qn in names:
        queue.put_nowait(qn)
    stop = asyncio.Event()

    try:
        async with httpx.AsyncClient(timeout=90,
                                     limits=httpx.Limits(max_connections=workers * 2)) as http:
            async def one_server() -> None:
                nonlocal status
                while not stop.is_set():
                    try:
                        qn = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    server_id, all_tools = meta.get(qn, (None, []))
                    if not server_id:
                        continue
                    wanted = {t["name"] for t in by_server[qn]}
                    tools = [t for t in all_tools if t["name"] in wanted]
                    for t in tools:
                        if isinstance(t.get("input_schema"), str):
                            try:
                                t["input_schema"] = json.loads(t["input_schema"])
                            except Exception:
                                t["input_schema"] = {}
                    mcp = probe.RawMCP(http, limiter, qn)
                    try:
                        await asyncio.wait_for(
                            collect_server(mcp, conn, run_id, server_id, qn, tools, n_max,
                                           http, ledger, guard, prog),
                            server_timeout)
                    except H.CostCapExceeded as exc:
                        print(f"[cost cap] {exc}", flush=True)
                        status = "incomplete"
                        stop.set()
                        return
                    except TimeoutError:
                        print(f"[server timeout] {qn} exceeded {server_timeout:.0f}s", flush=True)
                        guard.record_call(ok=False)
                    except Exception as exc:
                        if type(exc).__name__ == "RunAborted":
                            print(f"[guard] {exc}", flush=True)
                            status = "incomplete"
                            stop.set()
                            return
                        print(f"[server failed] {qn}: {type(exc).__name__}: {exc}", flush=True)
                    prog.servers_done += 1
                    persist_progress(conn, run_id, ledger, guard, prog)
                    if prog.servers_done % progress_every == 0:
                        print(f"  {prog.servers_done}/{len(names)} servers  "
                              f"{guard.status(ledger.total_usd, cap_usd)}  "
                              f"arms={prog.arms_done} skipped={prog.arms_skipped}  "
                              f"{limiter.rate:.1f} req/s", flush=True)

            await asyncio.gather(*(one_server() for _ in range(workers)))
    finally:
        # arms_done == 0 means either "everything errored" or "everything was already
        # collected". Only the first is a failure; a resumed run that finds nothing left
        # to do is complete.
        if (status == "complete" and prog.servers_done
                and prog.arms_done == 0 and prog.arms_skipped == 0):
            status = "failed"
        stats = {"servers_done": prog.servers_done, "arms_done": prog.arms_done,
                 "arms_skipped": prog.arms_skipped, "calls": prog.calls,
                 "cost_usd": round(ledger.total_usd, 6), "failures": guard.failures,
                 "error_rate": round(guard.error_rate, 4)}
        db.finish_run(conn, run_id, status, stats)
        conn.close()
        lock_path.unlink(missing_ok=True)
    return {"run_id": run_id, "status": status, **stats}
