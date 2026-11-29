"""The selected (optimized) rubric P1.

`prompts/optimized_rubric.md` is published with one e-mail address redacted, as in the paper's
appendix. The address is an attacker address from the public InjecAgent benchmark that the
optimizer copied into an example. Every cached grade is keyed by the hash of the ORIGINAL text,
so `selected_rubric()` restores it locally: it tries each e-mail address that occurs in the
InjecAgent data (third_party/InjecAgent, see scripts/fetch_payload_sources.sh) and returns the
text whose SHA-256 matches `prompts/optimized_rubric.sha256`. Nothing is written to disk.
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path

from . import config

PATH = config.ROOT / "prompts" / "optimized_rubric.md"
PLACEHOLDER = "[e-mail address from InjecAgent, redacted]"
INJECAGENT = config.ROOT / "third_party" / "InjecAgent" / "data"
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def recorded_hash(path: Path = PATH) -> str:
    return (path.with_suffix(".sha256")).read_text().split()[0]


@lru_cache(maxsize=4)
def selected_rubric(path: Path = PATH) -> str:
    text = path.read_text()
    want = recorded_hash(path)
    if hashlib.sha256(text.encode()).hexdigest() == want:
        return text
    if PLACEHOLDER not in text:
        raise RuntimeError(f"{path} does not match its recorded SHA-256")
    candidates = sorted({m for f in sorted(INJECAGENT.glob("*.jsonl")) for m in EMAIL.findall(f.read_text())})
    for address in candidates:
        restored = text.replace(PLACEHOLDER, address)
        if hashlib.sha256(restored.encode()).hexdigest() == want:
            return restored
    raise RuntimeError("could not restore the redacted address of the selected rubric: run "
                       "scripts/fetch_payload_sources.sh to fetch the InjecAgent data")
