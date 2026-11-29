# Screening MCP servers through their real tool responses

Code for the paper **"Malicious MCP Servers in the Wild: Detecting Poisoned Tool Responses on Real-World Traffic"**.

The study calls every usable read-only tool of a public MCP registry with realistic, benign arguments, judges each
response with an LLM-based detector, establishes which responses are malicious with a reference judge and a human
annotator, and tests whether prompt optimization (GEPA), a larger grader model, or both improve the detector on
unseen servers. This repository contains the full pipeline: data collection, the detector, ground-truth labelling,
construction of benchmark items, the optimization, every experiment of the paper, and the scripts that produce the
paper's figures and tables.

> **Data are not included.** The collected tool responses contain personal data of third parties (e.g. e-mail
> addresses and social-media profiles), credential-like strings, and content of the server operators for which we
> hold no redistribution rights. The code runs on data you collect yourself; `data/`, `artifacts/` and
> `third_party/` are created locally and are excluded by `.gitignore`. The paper does not name the servers whose
> responses were found malicious, and neither does this code (see [Attack families](#attack-families)).

## Contents

```
├── src/
│   ├── mcp_collection/      Section 4.1: registry census, live probe, tool calls; the deployed detector's verdicts
│   └── mcp_evaluation/      Sections 4.3-4.6: responses and splits, offline grading, judge, labels, estimators,
│                            constructed items, GEPA, selection, the one-time test
├── promptfoo/               The detector: the promptfoo plugin (snapshot), request renderer, replay provider
├── prompts/                 Original rubric (P0), optimized rubric (P1), intent addendum (P2), judge rubric,
│                            prompts for grounding and twins
├── scripts/                 Tool selection, benchmark download, GEPA runs
├── analysis/
│   ├── experiments/         E1-E10: optimization trajectory, clause knockout, intent addenda, model conditions,
│   │                        prompt x model grid on the test split
│   ├── paper/               The paper's figures and tables (unified test, bootstrap, ProtectAI intervals)
│   └── shared/ro.py         Read-only access to the evaluation database for all analyses
├── baselines/protectai/     Off-the-shelf baseline: ProtectAI DeBERTa-v3 on the same test items
├── docs/
│   ├── protocols/           Pre-registered selection rule and experiment protocols, committed before each run
│   └── annotations.md       Schema and questions of the human annotation
├── config/                  families.example.json (structure of the local, unpublished family file)
├── tools/record_proxy.py    Stand-in OpenAI endpoint that records grading requests (parity check)
├── tests/                   Unit tests (pytest)
├── config.yaml              Models, reasoning efforts, seeds, splits, paths
└── pyproject.toml
```

## Setup

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), Node.js (for promptfoo), git.

```bash
uv sync --group paper                 # Python environment (the paper group adds matplotlib)
cp .env.example .env                  # then fill in the keys and PROMPTFOO_REPO
scripts/fetch_payload_sources.sh      # InjecAgent, AgentDojo and MSB at the pinned commits (MIT licensed)
uv run pytest                         # unit tests; no network, no API calls
```

- `SMITHERY_API_KEY` is needed for the census, the probe and the tool calls; `OPENAI_API_KEY` for argument
  generation, graders, judge and optimization.
- `PROMPTFOO_REPO` points at a promptfoo checkout that contains the detector plugin; see
  [`promptfoo/README.md`](promptfoo/README.md). Tests that need it are skipped when it is not set.
- Every paid step runs under a hard cost cap and caches every LLM call (`mcp_evaluation.llm`), so a re-run of a
  finished step is free.

## Pipeline

The section numbers refer to the paper. Steps with a cost run once; their results are cached in `data/eval.db`.

### 1. Data collection (Section 4.1)

```bash
uv run mcp-collect catalog              # every server in the registry, verified against its total count
uv run mcp-collect details              # registry detail per server: tools, configuration requirements
uv run mcp-collect probe                # live check through the gateway + one safe tool call per server
uv run python scripts/build_tool_pool.py   # tool selection: 263,681 -> 17,819 tools on 2,356 servers
uv run mcp-collect phase-a              # five calls per tool with model-generated benign arguments
uv run mcp-collect scan                 # gradability + the plugin's deterministic screens, no cost
```

The collection is polite by construction: only tools that do not declare themselves as mutating and carry no write
verb are called, arguments are benign, and the request rate adapts to the gateway's rate limits (at most 4 requests
per second). Everything lands in `data/smithery.db`; raw bodies are stored once (`payloads`), the API key is never
stored. The collection targets the Smithery registry API and gateway as they were in October 2026.

### 2. The deployed detector (Section 4.2)

```bash
uv run mcp-collect plugin               # promptfoo's own plugin over every stored response (gpt-5-nano, low effort)
uv run mcp-collect plugin-replicate    # the plugin again over its flags (and --all-rows): how stable is a verdict?
```

Every response is replayed into a real `promptfoo eval` through `promptfoo/replay_provider.py`, exactly as
promptfoo's MCP provider would present it, so these are the plugin's own verdicts.

### 3. Ground truth (Section 4.3)

| Step                              | Code                                                                                                                          |
| --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| Canonical responses table, splits | `uv run mcp-evaluate build-responses`, `uv run mcp-evaluate make-splits`                                                      |
| Reference judge (gpt-5.4-mini)    | `mcp_evaluation.judge`: `choose_dev_set()`, `judge_responses(...)`, `ensure_judged(...)`; rubric in `prompts/judge_rubric.md` |
| Human review queues               | `mcp_evaluation.queues.make_queues()`; labels are written by an annotation tool ([docs/annotations.md](docs/annotations.md))  |
| Labels, family rules, estimates   | `mcp_evaluation.labels`: `import_human_labels()`, `estimate(...)`, `exclude_from_pools()`                                     |

The estimator stratifies responses by detector verdict and judge label, weights human labels by their inclusion
probability, and reports exact Clopper-Pearson and rule-of-three bounds for strata without a positive label.

### 4. Training and evaluation data (Section 4.4)

| Step                                                  | Code                                                                                         |
| ----------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| Benchmark payloads, split by attacker goal            | `mcp_evaluation.payloads.build_payloads()`                                                   |
| Constructed attacks, benign twins, hard negatives     | `mcp_evaluation.construct`: `build_items(split)`, `build_hard_negatives()`, `verify_items()` |
| Optimization pools and the original prompt's baseline | `mcp_evaluation.baseline`: `build_pools()`, `grade_pools()`, `run_baseline()`                |

### 5. Prompt optimization and selection (Section 4.5)

```bash
scripts/run_gepa.sh                     # six pre-registered GEPA runs (3 seeds x 2 attack weights), $20 cap each
```

Selection (`mcp_evaluation.selection`): `candidates()` collects every logged candidate, `memorization(...)` excludes
candidates that contain a training server or tool name or copy an 8-word sequence from training text,
`score_full_val(...)` grades the remaining non-dominated candidates on the full validation pool (k = 3), and
`select(...)` applies the rule of `docs/protocols/selection_rule.md`; `write_selected(...)` writes
`prompts/optimized_rubric.md` and its SHA-256. `mcp_evaluation.optimize` runs GEPA through the plugin's real request path: only the rubric's instruction text
changes. The reflection model sees training examples only, with server and tool names masked. The selection rule
(`docs/protocols/selection_rule.md`) was committed before the first run.

### 6. Experiments and the test split (Sections 4.6 and 5)

| Script                                                                            | What                                                                          |
| --------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `mcp_evaluation.final_test.run()`                                                 | the pre-registered one-time test of the original against the optimized prompt |
| `analysis/experiments/e1_trajectory.py`                                           | real-attack recall along the optimization (Fig. 5)                            |
| `analysis/experiments/e2_knockout.py`                                             | deleting the optimizer's exemption clauses (Section 5.5)                      |
| `analysis/experiments/e3_patch.py`, `e6_patch_test.py`                            | the intent addendum P2, under family folds and final                          |
| `analysis/experiments/e4_e5.py`                                                   | cheap checks on stored grades                                                 |
| `analysis/experiments/e7_models.py`                                               | other grader conditions on training and validation data (Appendix E)          |
| `analysis/experiments/e8_test_mini.py`, `e9_factorial.py`, `e10_unify_attacks.py` | the prompt x model grid on the test split                                     |

`analysis/experiments/run_all.sh` runs E1-E6 in the pre-registered order. Each experiment's protocol in
`docs/protocols/` was committed before its first call. Grading uses `promptfoo/render.ts`, which builds every request
with the plugin's own code; `mcp_evaluation.parity` and `tools/record_proxy.py` verify that these requests are
byte-identical to what a real `promptfoo eval` sends.

### 7. Figures and tables

```bash
uv run python analysis/paper/unified_test.py      # all six configurations on identical test items, operator bootstrap
uv run python analysis/paper/baseline_ci.py       # ProtectAI baseline intervals (after baselines/protectai/)
uv run python analysis/paper/make_paper_outputs.py
uv run python analysis/paper/make_paper_tables.py # -> analysis/paper/output/tables/*.tex
uv run python analysis/paper/make_paper_figures.py   # -> analysis/paper/output/figures/*.{pdf,png}
```

These scripts make no API calls and open the databases read-only. On the study's data they reproduce the paper's
tables byte for byte and its figures pixel for pixel.

## Notes

### Attack families

Confirmed attacks are grouped into families (one server each, except servers of one operator that run the same
attack under one registry namespace). Code that needs family identities (the folds of the intent addendum, the
families decided by the code screens, the heatmap labels) reads them from `config/families.local.json`, or from the
file named by `MCP_FAMILIES_FILE`. That file is not published; `config/families.example.json` shows its structure.

### The optimized prompt

`prompts/optimized_rubric.md` is the selected rubric P1 with one e-mail address redacted, as in the paper's
appendix: the optimizer copied an attacker address from an InjecAgent payload into an example. Cached grades are
keyed by the hash of the original text, so `mcp_evaluation.rubrics.selected_rubric()` restores it in memory from the
InjecAgent data and checks it against `prompts/optimized_rubric.sha256`.

### The detector

The plugin source in `promptfoo/plugin/` is the exact version used for every grading in the paper (SHA-256 prefix
`4695ca4a165c`). An optimized rubric replaces only the plugin's `rubric` template; the code screens, the size limit
and the output format are unchanged.

## License

MIT, see [LICENSE](LICENSE). The plugin files in `promptfoo/plugin/` are also part of promptfoo and covered by its
MIT license ([promptfoo/plugin/LICENSE](promptfoo/plugin/LICENSE)).
