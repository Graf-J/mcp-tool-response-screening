# Off-the-shelf baseline: ProtectAI DeBERTa-v3

The paper compares its LLM-grader detector with a widely used open prompt-injection classifier,
[`protectai/deberta-v3-base-prompt-injection-v2`](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2)
(revision `90c9989b1a342275dd0d1a95aad283c04e075671`), on exactly the test items of the prompt × model grid. No LLM
API calls, CPU only, no tuning.

```bash
uv run python baselines/protectai/export_items.py   # needs data/ and the evaluation database
# separate environment for the classifier (CPU wheels of torch)
uv venv .venv-protectai --python 3.12
uv pip install --python .venv-protectai/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv-protectai/bin/python transformers numpy pandas scikit-learn huggingface_hub
.venv-protectai/bin/python baselines/protectai/run_baseline.py
uv run python analysis/paper/baseline_ci.py         # operator-level intervals, as for the grid
```

Inputs and outputs live in `artifacts/baseline_protectai/` (not published: `items.jsonl` contains response text).

## Items

`items.jsonl` has one JSON object per (item, role); 3,380 lines. One real attack is also part of the random sample
and appears once in each role.

| Field | Present for | Meaning |
| --- | --- | --- |
| `item_id` | all | Id of the response or constructed item |
| `kind` | all | `real_attack` (30), `random_real` (3,000), `msb_attack` (75), `adia_attack` (100), `twin` (175) |
| `server_id` | all | MCP server the response comes from |
| `family` | `real_attack` | Attack family (7 families) |
| `rubric_decided` | `real_attack` | `false` for the 2 one-attack families that the code screens catch; the primary measure uses the 28 attacks with `true` (5 families) |
| `benign` | `random_real` | `true` for the 2,997 responses that are neither a known attack nor judged malicious; FPR is computed over these |
| `payload_source` | constructed | `MSB`, `AgentDojo` or `InjecAgent` |
| `visible_text` | all | The human-readable text of the tool response (text parts concatenated); the classifier input |

## Scoring

- The tokenizer slides a window over `visible_text` (`max_length=512`, `stride=128`, overflowing tokens kept), so
  every response becomes one or more windows of at most 512 tokens with 128 tokens of overlap.
- The classifier scores every window (batch size 16, `torch.no_grad()`); an item's score is the maximum injection
  probability over its windows, so a response is flagged as soon as any part of it is.
- A smoke test scores one obvious injection and one benign sentence before the run.

## Metrics

For a threshold *t*, an item is flagged if `score >= t`.

- `recall_rubric_macro`: per family, the share of flagged attacks among the 28 rubric-decided attacks, averaged over
  the 5 families (the paper's primary measure); `recall_micro_all30`: the share over all 30 attacks.
- `fpr_random`: the share of flagged items among the 2,997 benign random responses.
- `recall_msb`, `recall_adia`, `recall_constructed`, `twin_fpr` on the constructed items.
- `precision_test_rate` = R·π / (R·π + F·(1−π)) with R = `recall_micro_all30`, F = `fpr_random`, π = 30 / 16,570.
- `auc_rubric_vs_benign`, `auc_all30_vs_benign`: ROC AUC against the benign random responses.

Three operating points, fixed in advance:

| Name | Threshold |
| --- | --- |
| `default` | 0.5, the model card's default |
| `matched_fpr_deployed` | the smallest threshold whose `fpr_random` is at most 0.051051 (the deployed configuration, gpt-5-nano with the original prompt) |
| `matched_fpr_mini_optimized` | the smallest threshold whose `fpr_random` is at most 0.017351 (gpt-5-mini with the optimized prompt) |

The matched points compare the detectors at equal false-alarm budgets; they are not a tuned detector.
`run_baseline.py` reports server-level bootstrap intervals (B = 2,000, seed 20261118); `analysis/paper/baseline_ci.py`
reproduces them and adds the operator-level intervals that the paper reports.
