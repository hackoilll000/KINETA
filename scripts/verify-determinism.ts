import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import { KinetaMcpServer } from '../packages/kineta-mcp/src/server';
import { clearPhysicsSnapshotCache, simulatePhysicsUpToFrame } from '../packages/kineta-physics/src/solver';
import { evaluateSceneFrame } from '../packages/kineta-schema/src/evaluator';
import type { KinetaProject } from '../packages/kineta-schema/src/types';
import { validateKinetaProject } from '../packages/kineta-schema/src/validator';

const execFileAsync = promisify(execFile);

async function main(): Promise<void> {
  const examples = [
    'examples/showcase.kineta.json',
    'examples/vertical-short.kineta.json',
    'examples/tech-explainer.kineta.json',
    'examples/physics-27d-showcase.kineta.json',
    'examples/forest-3d-rig-showcase.kineta.json',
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

  // Verify Parent-Child Transform Hierarchy & Cycle Detection
  const rigProject: KinetaProject = {
    version: '1.0',
    meta: { title: 'Rig Hierarchy Test', author: 'AYUSH MONDAL', seed: 11 },
    canvas: { width: 1280, height: 720, fps: 30, durationSeconds: 2, backgroundColor: '#121214' },
    camera: { position: [0, 0, 800], target: [0, 0, 0], fov: 45, near: 10, far: 5000 },
    lights: [{ id: 'amb', type: 'ambient', color: '#FFFFFF', intensity: 0.6 }],
    scenes: [
      {
        id: 'rig-scene',
        name: 'Rig',
        startSec: 0,
        endSec: 2,
        layers: [
          {
            id: 'parent-arm',
            name: 'Parent',
            kind: '3d',
            meshType: 'cylinder',
            startSec: 0,
            endSec: 2,
            transform: { position: [100, 0, 0], rotation: [0, 0, 90], scale: [1, 1, 1] },
            material: { color: '#E2E4E9', metalness: 0.5, roughness: 0.3 },
          },
          {
            id: 'child-hand',
            name: 'Child',
            kind: '3d',
            parentId: 'parent-arm',
            meshType: 'sphere',
            startSec: 0,
            endSec: 2,
            transform: { position: [0, 50, 0], rotation: [0, 0, 0], scale: [1, 1, 1] },
            material: { color: '#F59E0B', metalness: 0.5, roughness: 0.3 },
          },
        ],
      },
    ],
  };
  assert.equal(validateKinetaProject(rigProject).valid, true, 'Valid parent-child rig should pass validation');
  const rigEval = evaluateSceneFrame(rigProject, 0);
  const childEv = rigEval.layers.find((l) => l.id === 'child-hand');
  assert.ok(childEv, 'Expected child-hand evaluated layer');
  // Rotating [0, 50, 0] around Z by +90 deg gives [-50, 0, 0], translated by [100, 0, 0] => [50, 0, 0]
  assert.ok(Math.abs(childEv.position[0] - 50) < 0.01, `Expected child world X ~ 50, got ${childEv.position[0]}`);
  assert.ok(Math.abs(childEv.position[1]) < 0.01, `Expected child world Y ~ 0, got ${childEv.position[1]}`);

  const cyclicRig = structuredClone(rigProject);
  cyclicRig.scenes[0].layers[0].parentId = 'child-hand';
  const cyclicValidation = validateKinetaProject(cyclicRig);
  assert.equal(cyclicValidation.valid, false, 'Cyclic parentId chain must fail validation');
  assert.ok(
    cyclicValidation.issues.some((i) => i.path.includes('parentId')),
    'Expected error path mentioning parentId on cyclic hierarchy'
  );
  console.log('[PASS] parent-child hierarchy M_parent * M_local & cycle detection');

  // Verify Physics Determinism & Box-vs-Sphere Collision Response
  const physicsScene = JSON.parse(
    fs.readFileSync(path.resolve(process.cwd(), 'examples/physics-27d-showcase.kineta.json'), 'utf-8')
  ) as KinetaProject;

  clearPhysicsSnapshotCache();
  const snap0 = simulatePhysicsUpToFrame(physicsScene, 0);
  const snap120Forward = simulatePhysicsUpToFrame(physicsScene, 120);
  const eval120Forward = evaluateSceneFrame(physicsScene, 120);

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

  const forestScene = JSON.parse(
    fs.readFileSync(path.resolve(process.cwd(), 'examples/forest-3d-rig-showcase.kineta.json'), 'utf-8')
  ) as KinetaProject;
  clearPhysicsSnapshotCache();
  const orbSnap0 = simulatePhysicsUpToFrame(forestScene, 0);
  const orbSnap90 = simulatePhysicsUpToFrame(forestScene, 90);
  assert.notDeepEqual(
    orbSnap0.bodies['orb-collider']?.position,
    orbSnap90.bodies['orb-collider']?.position,
    'Expected orb-collider dynamic sphere to move and collide'
  );
  console.log(
    `[PASS] physics determinism & colliders | f45=${snap45Cold.stateHash} | f120=${snap120Forward.stateHash}`
  );

  // Verify MCP kineta_render_frame returns deterministic, non-trivial shaded PNGs
  const mcp = new KinetaMcpServer();
  for (const rel of [
    'examples/showcase.kineta.json',
    'examples/physics-27d-showcase.kineta.json',
    'examples/forest-3d-rig-showcase.kineta.json',
  ]) {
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

  // Verify MCP kineta_render_contact_sheet returns a valid multi-panel storyboard PNG
  const sheetRes = (await mcp.handleRequest({
    jsonrpc: '2.0',
    id: 43,
    method: 'tools/call',
    params: {
      name: 'kineta_render_contact_sheet',
      arguments: {
        scene: forestScene,
        cols: 4,
        rows: 2,
        tileWidth: 240,
      },
    },
  })) as { result: { content: Array<{ type: string; data?: string; text?: string }> } };
  const sheetImg = sheetRes.result.content.find((c) => c.type === 'image');
  const sheetMetaPart = sheetRes.result.content.find((c) => c.type === 'text');
  assert.ok(sheetImg?.data, 'Expected contact sheet image');
  const sheetPng = Buffer.from(sheetImg.data, 'base64');
  assert.equal(sheetPng.subarray(0, 8).toString('hex'), '89504e470d0a1a0a', 'Invalid contact sheet PNG');
  assert.ok(sheetPng.length > 10000, `Unexpectedly small contact sheet PNG (${sheetPng.length} bytes)`);
  const sheetMeta = JSON.parse(sheetMetaPart?.text ?? '{}') as { frameIndices?: number[] };
  assert.equal(sheetMeta.frameIndices?.length, 8, 'Expected 8 contact sheet tiles');
  console.log(`[PASS] kineta-mcp kineta_render_contact_sheet PNG=${sheetPng.length} bytes`);

  // Smoke-test kineta_probe_audio + kineta_render_video Node/FFmpeg fallback in temp dir
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kineta-verify-'));
  try {
    const tmpWav = path.join(tmpDir, 'tone.wav');
    const tmpScene = path.join(tmpDir, 'mini.kineta.json');
    const tmpMp4 = path.join(tmpDir, 'mini.mp4');

    await execFileAsync('ffmpeg', [
      '-y',
      '-f',
      'lavfi',
      '-i',
      'sine=frequency=440:duration=0.5',
      '-ar',
      '48000',
      '-ac',
      '2',
      tmpWav,
    ]);

    const probeRes = (await mcp.handleRequest({
      jsonrpc: '2.0',
      id: 44,
      method: 'tools/call',
      params: {
        name: 'kineta_probe_audio',
        arguments: { audioPath: tmpWav },
      },
    })) as { result: { isError?: boolean; content: Array<{ type: string; text?: string }> } };
    assert.notEqual(probeRes.result.isError, true, `kineta_probe_audio failed: ${probeRes.result.content[0]?.text}`);
    const probeJson = JSON.parse(probeRes.result.content[0]?.text ?? '{}') as {
      ok?: boolean;
      durationSec?: number;
      sampleRate?: number;
    };
    assert.equal(probeJson.ok, true);
    assert.ok((probeJson.durationSec ?? 0) >= 0.4, 'Expected probed duration >= 0.4s');
    console.log(`[PASS] kineta-mcp kineta_probe_audio duration=${probeJson.durationSec}s sr=${probeJson.sampleRate}`);

    const miniProject: KinetaProject = {
      version: '1.0',
      meta: { title: 'Mini Fallback Render', author: 'AYUSH MONDAL', seed: 7 },
      canvas: { width: 128, height: 72, fps: 12, durationSeconds: 0.5, backgroundColor: '#121214' },
      camera: { position: [0, 0, 400], target: [0, 0, 0], fov: 45, near: 10, far: 4000 },
      lights: [{ id: 'amb', type: 'ambient', color: '#FFFFFF', intensity: 0.6 }],
      audioTracks: [{ id: 'tone', src: tmpWav, startSec: 0, volume: 0.7 }],
      scenes: [
        {
          id: 'mini',
          name: 'Mini',
          startSec: 0,
          endSec: 0.5,
          layers: [
            {
              id: 'cube',
              name: 'Cube',
              kind: '3d',
              meshType: 'cube',
              radius: 40,
              startSec: 0,
              endSec: 0.5,
              transform: { position: [0, 0, 0], rotation: [15, 30, 0], scale: [1, 1, 1] },
              material: { color: '#F59E0B', metalness: 0.4, roughness: 0.3 },
            },
          ],
        },
      ],
    };
    fs.writeFileSync(tmpScene, JSON.stringify(miniProject));

    const vidRes = (await mcp.handleRequest({
      jsonrpc: '2.0',
      id: 45,
      method: 'tools/call',
      params: {
        name: 'kineta_render_video',
        arguments: { scenePath: tmpScene, outputPath: tmpMp4, preset: 'low-mem' },
      },
    })) as { result: { isError?: boolean; content: Array<{ type: string; text?: string }> } };
    assert.notEqual(vidRes.result.isError, true, `kineta_render_video failed: ${vidRes.result.content[0]?.text}`);
    assert.equal(fs.existsSync(tmpMp4), true, 'Expected rendered MP4 file to exist');
    const mp4Size = fs.statSync(tmpMp4).size;
    assert.ok(mp4Size > 1000, `Unexpectedly small MP4 (${mp4Size} bytes)`);
    console.log(`[PASS] kineta-mcp kineta_render_video MP4=${mp4Size} bytes`);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
