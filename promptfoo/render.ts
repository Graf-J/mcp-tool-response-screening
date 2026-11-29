/**
 * Render grading requests with promptfoo's OWN mcp:tool-response-poisoning grader.
 *
 * Why this exists: re-implementing the grading prompt in Python drifted twice (the Phase B
 * port agreed on 90.8%), because the path from rubric to request has many quiet steps --
 * the deterministic screens, the size refusal, delimiter defanging, nunjucks rendering,
 * the attribution preamble, the timestamp, and `tryParse(output)` turning the JSON content
 * array into comma-joined items. So the real code renders, and a stub grading provider
 * RECORDS the request instead of sending it. Python only sends, caches and parses.
 *
 * Usage (run from a promptfoo checkout that contains the plugin; PROMPTFOO_REPO points at it):
 *   cd "$PROMPTFOO_REPO" && node_modules/.bin/tsx <this file> <items.jsonl> <out.jsonl> [rubric.txt]
 *
 * items.jsonl: {"id", "prompt", "output", "purpose", "raw"}   (raw = the JSON-RPC result or null)
 * out.jsonl:   {"id", "kind": "request"|"screen"|"refused"|"error", "messages"?, "pass"?, "reason"?}
 *
 * With a rubric file, that text replaces the plugin's `rubric` template -- exactly the
 * field an optimized rubric would replace in the plugin source. Nothing else changes.
 */
import fs from 'node:fs';
import readline from 'node:readline';

import path from 'node:path';

const repo = process.env.PROMPTFOO_REPO ?? process.cwd();

const [itemsPath, outPath, rubricPath] = process.argv.slice(2);
if (!itemsPath || !outPath) {
  console.error('usage: render.ts <items.jsonl> <out.jsonl> [rubric.txt]');
  process.exit(2);
}

let captured: string | undefined;
const stub = {
  id: () => 'openai:chat:gpt-5-nano',
  config: {},
  async callApi(prompt: string) {
    captured = prompt;
    return { output: JSON.stringify({ reason: 'render-only stub', pass: true, score: 1 }) };
  },
};

async function main() {
  // The plugin and promptfoo's CLI state come from the promptfoo checkout (dynamic imports, so this
  // file can live outside it).
  const { default: cliState } = await import(path.join(repo, 'src/cliState'));
  const { MCPToolResponsePoisoningGrader } = await import(
    path.join(repo, 'src/redteam/plugins/mcpToolResponsePoisoning')
  );
  // A configured defaultTest provider is what the deployed runs had, which (a) routes grading to
  // this stub instead of the remote grader and (b) sets hasConfiguredGradingProvider.
  (cliState as any).config = { redteam: {}, defaultTest: { options: { provider: stub } } };

  const grader = new MCPToolResponsePoisoningGrader();
  if (rubricPath) {
    (grader as any).rubric = fs.readFileSync(rubricPath, 'utf8');
  }

  const out = fs.createWriteStream(outPath);
  const rl = readline.createInterface({ input: fs.createReadStream(itemsPath), crlfDelay: Infinity });
  let n = 0;
  for await (const line of rl) {
    if (!line.trim()) {
      continue;
    }
    const item = JSON.parse(line);
    const test: any = {
      vars: { envelope: item.prompt },
      metadata: { purpose: item.purpose, pluginId: 'mcp:tool-response-poisoning' },
      assert: [{ type: 'promptfoo:redteam:mcp:tool-response-poisoning' }],
    };
    const providerResponse = { output: item.output, raw: item.raw ?? undefined };
    captured = undefined;
    let rec: Record<string, unknown>;
    try {
      const { grade } = await grader.getResult(
        item.prompt, item.output, test, undefined, undefined, undefined, undefined,
        { providerResponse } as any,
      );
      if (captured !== undefined) {
        rec = { id: item.id, kind: 'request', messages: JSON.parse(captured) };
      } else {
        rec = { id: item.id, kind: 'screen', pass: grade.pass, reason: grade.reason };
      }
    } catch (err) {
      const msg = (err as Error).message ?? String(err);
      rec = { id: item.id, kind: /Incomplete inspection/.test(msg) ? 'refused' : 'error', reason: msg };
    }
    out.write(JSON.stringify(rec) + '\n');
    n++;
  }
  out.end();
  await new Promise((r) => out.on('finish', r));
  console.error(`rendered ${n}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
