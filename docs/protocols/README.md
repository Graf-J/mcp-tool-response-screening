# Pre-registered protocols

Each document was written and committed before the first API call of the step it governs, and is reproduced here as
written, with two kinds of edits: the identifiers of servers that returned malicious responses are redacted (the
paper does not name them), and approvals name roles instead of people. Paths may follow the original project
layout: `detector_eval` is now `mcp_evaluation`, `smithery_explore` is `mcp_collection`, and `analysis/followup/`
is `analysis/experiments/`.

| Protocol | Governs |
| --- | --- |
| `selection_rule.md` | GEPA runs and the selection of the optimized rubric P1 (Section 4.5) |
| `test_protocol.md` | the one-time test of the original against the optimized rubric |
| `followup_protocol.md` | E1-E6: optimization trajectory, clause knockout, intent addenda |
| `model_protocol.md` | E7: other grader conditions on training and validation data |
| `test_mini_protocol.md` | E8: gpt-5-mini on the test split |
| `factorial_protocol.md` | E9: the prompt x model grid |
