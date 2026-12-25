import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { KinetaMcpServer } from '../packages/kineta-mcp/src/server';
import { clearPhysicsSnapshotCache, simulatePhysicsUpToFrame } from '../packages/kineta-physics/src/solver';
import { evaluateSceneFrame } from '../packages/kineta-schema/src/evaluator';
import type { KinetaProject } from '../packages/kineta-schema/src/types';
import { validateKinetaProject } from '../packages/kineta-schema/src/validator';

async function main(): Promise<void> {
  const examples = [
    'examples/showcase.kineta.json',
    'examples/vertical-short.kineta.json',
    'examples/tech-explainer.kineta.json',
    'examples/physics-27d-showcase.kineta.json',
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

  // Verify Physics Determinism: forward simulation vs backward scrubbing vs cold cache
  const physicsScene = JSON.parse(
    fs.readFileSync(path.resolve(process.cwd(), 'examples/physics-27d-showcase.kineta.json'), 'utf-8')
  ) as KinetaProject;

  clearPhysicsSnapshotCache();
  const snap120Forward = simulatePhysicsUpToFrame(physicsScene, 120);
  const eval120Forward = evaluateSceneFrame(physicsScene, 120);

  // Advance simulation to frame 300, then scrub backward to frame 120 and frame 45
  void simulatePhysicsUpToFrame(physicsScene, 300);
  const snap120Backward = simulatePhysicsUpToFrame(physicsScene, 120);
  const eval120Backward = evaluateSceneFrame(physicsScene, 120);
  assert.equal(
    snap120Forward.stateHash,
    snap120Backward.stateHash,
    'Physics snapshot hash mismatch after scrubbing backward from frame 300 to 120'
  );
  assert.equal(
    eval120Forward.contentHash,
    eval120Backward.contentHash,
    'Scene contentHash mismatch after physics scrub backward from frame 300 to 120'
  );

  // Also test cold-cache scrub determinism at frame 45
  const snap45Warm = simulatePhysicsUpToFrame(physicsScene, 45);
  clearPhysicsSnapshotCache();
  const snap45Cold = simulatePhysicsUpToFrame(physicsScene, 45);
  assert.equal(snap45Warm.stateHash, snap45Cold.stateHash, 'Cold vs warm cache physics hash mismatch at frame 45');
  assert.ok(snap120Forward.bodies['physics-cube'], 'Expected physics-cube body state');
  console.log(
    `[PASS] physics determinism | f45=${snap45Cold.stateHash} | f120=${snap120Forward.stateHash}`
  );

  // Verify MCP kineta_render_frame returns valid shaded PNG for both showcase & physics-27d scenes
  const mcp = new KinetaMcpServer();
  for (const rel of ['examples/showcase.kineta.json', 'examples/physics-27d-showcase.kineta.json']) {
    const scenePayload = JSON.parse(
      fs.readFileSync(path.resolve(process.cwd(), rel), 'utf-8')
    );
    const res = (await mcp.handleRequest({
      jsonrpc: '2.0',
      id: 42,
      method: 'tools/call',
      params: {
        name: 'kineta_render_frame',
        arguments: { scene: scenePayload, frameIndex: 96, previewWidth: 480 },
      },
    })) as { result: { content: Array<{ type: string; data?: string }> } };

    const imgPart = res.result.content.find((c) => c.type === 'image');
    assert.ok(imgPart?.data, `MCP kineta_render_frame did not return an image payload for ${rel}`);
    const pngBytes = Buffer.from(imgPart.data, 'base64');
    assert.equal(pngBytes.subarray(0, 4).toString('hex'), '89504e47', `Invalid PNG signature for ${rel}`);
    assert.ok(pngBytes.length > 2000, `Unexpectedly small PNG (${pngBytes.length} bytes) for ${rel}`);
    console.log(`[PASS] kineta-mcp kineta_render_frame (${rel}) PNG=${pngBytes.length} bytes`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
