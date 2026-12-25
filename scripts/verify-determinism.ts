import assert from 'node:assert/strict';
import crypto from 'node:crypto';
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
  const snap0 = simulatePhysicsUpToFrame(physicsScene, 0);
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

  // Also test cold-cache scrub determinism at frame 45 and verify active motion
  const snap45Warm = simulatePhysicsUpToFrame(physicsScene, 45);
  clearPhysicsSnapshotCache();
  const snap45Cold = simulatePhysicsUpToFrame(physicsScene, 45);
  assert.equal(snap45Warm.stateHash, snap45Cold.stateHash, 'Cold vs warm cache physics hash mismatch at frame 45');
  assert.ok(snap120Forward.bodies['physics-cube'], 'Expected physics-cube body state');
  assert.notDeepEqual(
    snap0.bodies['physics-cube'].position,
    snap120Forward.bodies['physics-cube'].position,
    'Expected physics-cube position to advance under gravity/velocity'
  );
  console.log(
    `[PASS] physics determinism | f45=${snap45Cold.stateHash} | f120=${snap120Forward.stateHash}`
  );

  // Verify MCP kineta_render_frame returns deterministic, non-trivial shaded PNGs
  const mcp = new KinetaMcpServer();
  for (const rel of ['examples/showcase.kineta.json', 'examples/physics-27d-showcase.kineta.json']) {
    const scenePayload = JSON.parse(
      fs.readFileSync(path.resolve(process.cwd(), rel), 'utf-8')
    );

    const renderOnce = async () => {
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
      return Buffer.from(imgPart.data, 'base64');
    };

    const pngA = await renderOnce();
    const pngB = await renderOnce();
    assert.equal(pngA.subarray(0, 8).toString('hex'), '89504e470d0a1a0a', `Invalid PNG signature for ${rel}`);
    assert.equal(pngA.readUInt32BE(16), 480, `Expected PNG width 480 for ${rel}`);
    assert.equal(pngA.readUInt32BE(20), 270, `Expected PNG height 270 for ${rel}`);
    assert.ok(pngA.length > 4000, `Unexpectedly small shaded PNG (${pngA.length} bytes) for ${rel}`);

    const shaA = crypto.createHash('sha256').update(pngA).digest('hex').slice(0, 16);
    const shaB = crypto.createHash('sha256').update(pngB).digest('hex').slice(0, 16);
    assert.equal(shaA, shaB, `Non-deterministic headless PNG output on ${rel}`);
    console.log(`[PASS] kineta-mcp kineta_render_frame (${rel}) PNG=${pngA.length} bytes sha256=${shaA}`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
