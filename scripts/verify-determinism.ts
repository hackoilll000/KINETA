import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { KinetaMcpServer } from '../packages/kineta-mcp/src/server';
import { evaluateSceneFrame } from '../packages/kineta-schema/src/evaluator';
import type { KinetaProject } from '../packages/kineta-schema/src/types';
import { validateKinetaProject } from '../packages/kineta-schema/src/validator';

async function main(): Promise<void> {
  const examples = [
    'examples/showcase.kineta.json',
    'examples/vertical-short.kineta.json',
    'examples/tech-explainer.kineta.json',
  ];

  for (const rel of examples) {
    const raw = JSON.parse(
      fs.readFileSync(path.resolve(process.cwd(), rel), 'utf-8')
    ) as KinetaProject;

    const validation = validateKinetaProject(raw);
    assert.equal(validation.valid, true, `${rel} failed validation: ${JSON.stringify(validation.issues)}`);

    const f1 = evaluateSceneFrame(raw, 96);
    const f2 = evaluateSceneFrame(raw, 96);
    assert.equal(f1.contentHash, f2.contentHash, `Non-deterministic hash on ${rel}`);
    console.log(`[PASS] ${rel} | hash=${f1.contentHash} | layers=${f1.layers.length}`);
  }

  // Verify MCP kineta_render_frame returns valid base64 PNG
  const showcase = JSON.parse(
    fs.readFileSync(path.resolve(process.cwd(), 'examples/showcase.kineta.json'), 'utf-8')
  );
  const mcp = new KinetaMcpServer();
  const res = (await mcp.handleRequest({
    jsonrpc: '2.0',
    id: 42,
    method: 'tools/call',
    params: {
      name: 'kineta_render_frame',
      arguments: { scene: showcase, frameIndex: 96, previewWidth: 320 },
    },
  })) as { result: { content: Array<{ type: string; data?: string }> } };

  const imgPart = res.result.content.find((c) => c.type === 'image');
  assert.ok(imgPart?.data, 'MCP kineta_render_frame did not return an image payload');
  const pngBytes = Buffer.from(imgPart.data, 'base64');
  assert.equal(pngBytes.subarray(0, 4).toString('hex'), '89504e47', 'Invalid PNG signature');
  console.log(`[PASS] kineta-mcp kineta_render_frame PNG=${pngBytes.length} bytes`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
