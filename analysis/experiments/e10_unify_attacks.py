"""Complete the prompt x model grid on all 30 confirmed test attacks (approved 2026-11-26, cap $0.20).

The E8/E9 attack set was fixed on 2026-11-18, before Queue A was labelled; two attacks confirmed afterwards
(71211, 71230: compliancecn copies, family rule of 2026-11-19) have grades only for gpt-5-nano x P0/P1.
This grades them in the four missing cells (gpt-5-mini x P0/P1/P2, gpt-5-nano x P2), k = 3, through the same
request path, prompts and settings as E8/E9, so every cell of the unified test table rests on the same 30 attacks.
61481 (oracle-swarm-vault) fell into E8's 3,000-response random sample and so has only repeat 0 in those four
cells; repeats 1-2 are added here (repeat 0 is served from the cache, not re-billed).
"""

from __future__ import annotations

import e9_factorial as E9
from mcp_evaluation import grader

MISSING = {"71211", "71230", "61481"}
CELLS = [("mini", "P0"), ("mini", "P1"), ("mini", "P2"), ("nano", "P2")]
SECTION, CAP = "18:unify-attacks", 0.20

if __name__ == "__main__":
    items = E9.E8.inputs(MISSING)
    assert {str(x["id"]) for x in items} == MISSING, items
    for m, p in CELLS:
        grader.grade_items(items, rubric_text=E9.PROMPTS[p], repeats=3, section=SECTION, section_cap_usd=CAP,
                           purpose=f"e10_{m}_{p}", model=E9.MODELS[m], effort="low")
    for m, p in [("nano", "P0"), ("nano", "P1"), *CELLS]:
        f = E9.flags(E9.HASH[p], E9.MODELS[m], sorted(MISSING), repeat0=False)
        print(m, p, f.round(3).to_dict())
