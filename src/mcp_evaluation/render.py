"""Python side of promptfoo/render.ts: turn items into the real plugin's grading decisions/requests.

An item is {"id", "prompt", "output", "purpose", "raw"} -- the same four inputs promptfoo
hands the grader. Stored responses get them from `responses` (+ the raw result from the
corpus); constructed items (Section 7) supply their own.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from mcp_collection import response as R
from mcp_collection.config import promptfoo_repo

from . import config, db

RENDERER = config.ROOT / "promptfoo" / "render.ts"


def items_from_responses(ids: list[int]) -> list[dict]:
    """The four grader inputs for stored responses, exactly as Phase B passed them."""
    con = db.eval_db()
    src = db.corpus()
    try:
        out = []
        for chunk in range(0, len(ids), 500):
            part = ids[chunk:chunk + 500]
            rows = con.execute(
                f"SELECT response_id, envelope, purpose, text, body_hash FROM responses"
                f" WHERE response_id IN ({','.join('?' * len(part))})", part).fetchall()
            for r in rows:
                body = src.execute("SELECT body FROM payloads WHERE hash = ?", (r["body_hash"],)).fetchone()[0]
                out.append({"id": r["response_id"], "prompt": r["envelope"], "output": r["text"],
                            "purpose": r["purpose"], "raw": R.result_object(body)})
        order = {i: k for k, i in enumerate(ids)}
        return sorted(out, key=lambda x: order[x["id"]])
    finally:
        con.close()
        src.close()


def rubric_hash(rubric_text: str | None) -> str:
    """SHA-256 of the rubric template; `None` means the plugin's own (seed) rubric."""
    return "seed" if rubric_text is None else hashlib.sha256(rubric_text.encode()).hexdigest()


def jsonl_line(obj) -> str:
    """One JSON line; a lone surrogate is written as a \\udXXX escape, which JSON.parse turns
    back into the identical JavaScript string (raw, it cannot be UTF-8 encoded)."""
    line = json.dumps(obj, ensure_ascii=False)
    try:
        line.encode("utf-8")
    except UnicodeEncodeError:
        line = json.dumps(obj)
    # Node's readline also ends a line at U+2028 / U+2029 (and Python's splitlines at U+0085);
    # they can only occur inside JSON strings, so escaping them keeps one item per line
    for ch in ("\u2028", "\u2029", "\x85"):
        line = line.replace(ch, f"\\u{ord(ch):04x}")
    return line + "\n"


def render_payloads(items: list[dict], rubric_text: str | None = None,
                    workdir: Path | None = None) -> list[dict]:
    """Run the real grader code over `items`; one decision/request record per item."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(workdir or tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        inp, out = tmp / "render_in.jsonl", tmp / "render_out.jsonl"
        with open(inp, "w") as f:
            for it in items:
                f.write(jsonl_line(it))
        cmd = ["node_modules/.bin/tsx", str(RENDERER), str(inp), str(out)]
        if rubric_text is not None:
            rp = tmp / "rubric.txt"
            rp.write_text(rubric_text)
            cmd.append(str(rp))
        proc = subprocess.run(cmd, cwd=promptfoo_repo(), capture_output=True, text=True, timeout=3600)
        if proc.returncode != 0:
            raise RuntimeError(f"render.ts failed:\n{proc.stderr[-3000:]}")
        recs = [json.loads(l) for l in out.read_text().split("\n") if l.strip()]   # not splitlines(): U+2028
    if len(recs) != len(items):
        raise RuntimeError(f"rendered {len(recs)} of {len(items)} items")
    return recs


def render_items(ids: list[int], rubric_text: str | None = None, workdir: Path | None = None) -> list[dict]:
    return render_payloads(items_from_responses(ids), rubric_text, workdir)
