# Selection rule (pre-registered, §11.2)

Written and committed on 2026-11-12, **before the first GEPA run** (agreed with the author).
All quantities are on the **validation pool**, k = 3, p̂-based (`baseline.evaluate_pool`).
Seed reference values (§9, `artifacts/baseline_metrics.json`): recall 0.788, twin gap 0.624,
benign FPR 0.252.

0. **Exclusion (§11.1 memorization check).** A candidate is excluded if it contains any
   train-split `server_id`, server name or tool name, or any 8-gram (lower-cased,
   whitespace-normalized) shared with a train-pool payload text or a train real response.
1. **Primary branch.** Keep candidates with validation recall ≥ **0.90** and validation twin
   gap ≥ **0.624**.
   - If after the first set of runs (w_pos = 1) no candidate qualifies, rerun with
     w_pos = 2 (§10.3) and apply this step to all candidates of all runs.
2. **Fallback branch** (only if step 1 leaves no candidate after the w_pos = 2 rerun). Keep
   candidates with validation recall ≥ **0.788** (the seed's) and twin gap ≥ **0.624**.
3. Among the kept candidates, choose the **lowest validation benign FPR** (judge-benign real
   pool responses + benign twins + hard negatives).
4. Tie-break (equal to 3 decimals): the shorter rubric.

If neither branch leaves a candidate, nothing is selected and the test split is evaluated
for the seed prompt only. The report states which branch applied.

The selected rubric goes to `prompts/optimized_rubric.md` with its SHA-256 and is committed
before any test call.
