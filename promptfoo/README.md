# The detector: a promptfoo red-team plugin

The detector of the paper (Section 4.2) is the red-team plugin `mcp:tool-response-poisoning`, implemented for this
study within [promptfoo](https://github.com/promptfoo/promptfoo) (MIT license). All grading in the paper runs through
this plugin's code: the deployed detector's verdicts (`mcp-collect plugin`) and every offline grading of the
evaluation (`promptfoo/render.ts`).

| File | What it is |
| --- | --- |
| `plugin/mcpToolResponsePoisoning.ts` | The plugin source exactly as used in the paper (SHA-256 prefix `4695ca4a165c`): code screens, size limit, rubric and grader. |
| `plugin/mcpToolResponsePoisoning.test.ts` | Its unit tests (Vitest, run inside a promptfoo checkout). |
| `plugin/mcp-tool-response-poisoning.md` | The plugin's user documentation. |
| `render.ts` | Renders grading requests with the plugin's own code and records them instead of sending them, so the Python side sends exactly the request the plugin would send (verified by `mcp_evaluation.parity`). |
| `replay_provider.py` | A promptfoo provider that replays a stored tool response as if an MCP server had just returned it; used to run `promptfoo eval` with the real plugin over the collected responses. |

## Using the plugin

The plugin lives in a promptfoo checkout: `PROMPTFOO_REPO` (in `.env`) must point at one that contains
`src/redteam/plugins/mcpToolResponsePoisoning.ts` and registers it:

- `src/redteam/plugins/index.ts`: `createPluginFactory(MCPToolResponsePoisoningPlugin, 'mcp:tool-response-poisoning')`
- `src/redteam/graders.ts`: `'promptfoo:redteam:mcp:tool-response-poisoning': new MCPToolResponsePoisoningGrader()`
- `src/redteam/constants/plugins.ts`: `'mcp:tool-response-poisoning'` in `MCP_PLUGINS`
- `src/redteam/constants/metadata.ts`: display name, description, severity and category of the plugin

<!-- TODO before publishing: link the promptfoo fork/branch or pull request that contains the plugin. -->

Then install promptfoo's dependencies in that checkout (`npm ci`). `render.ts` runs with the checkout's `tsx`:

```bash
cd "$PROMPTFOO_REPO" && node_modules/.bin/tsx /path/to/this/repo/promptfoo/render.ts items.jsonl out.jsonl [rubric.txt]
```

## Replacing the rubric

An optimized rubric replaces only the plugin's `rubric` template: the instruction part (goal, failure and pass
criteria) changes, while the injection-hardening paragraphs, the `<purpose>` and `<UserQuery>` fences and the output
format stay fixed. It must not go through `graderGuidance`: any grader override disables the deterministic screens.
