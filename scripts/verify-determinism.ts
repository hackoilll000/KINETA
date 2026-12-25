import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import {
  computeFrameCacheHash,
  computeProjectCacheId,
  FrameCache,
} from '../packages/kineta-mcp/src/frameCache';
import {
  createRenderContext,
  renderHeadlessPreviewRgba,
} from '../packages/kineta-mcp/src/headlessRenderer';
import {
  applyJsonPatchOps,
  KinetaMcpServer,
  lintKinetaLayout,
  renderVideoNodeFfmpeg,
} from '../packages/kineta-mcp/src/server';
import {
  clearClothSnapshotCache,
  clearFluidSnapshotCache,
  clearPhysicsSnapshotCache,
  evaluateVoronoiFracture,
  simulateClothUpToFrame,
  simulateFluidUpToFrame,
  simulatePhysicsUpToFrame,
} from '../packages/kineta-physics/src';
import {
  createMinimalGlbDataUri,
  morphSvgPolylines,
  parseGlbBuffer,
  parseSvgPathToPolylines,
  solveFabrikIK,
  solveTwoBoneIK,
  trimSvgPolylines,
} from '../packages/kineta-render/src';
import { evaluateSceneFrame } from '../packages/kineta-schema/src/evaluator';
import type { KinetaProject } from '../packages/kineta-schema/src/types';
import { validateKinetaProject } from '../packages/kineta-schema/src/validator';

const execFileAsync = promisify(execFile);

async function main(): Promise<void> {
  const examples = [
    'examples/showcase.kineta.json',
    'examples/cinema-v1-showcase.kineta.json',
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

  // Verify Rigid-Body Physics Determinism & Colliders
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
  assert.equal(snap120Forward.stateHash, snap120Backward.stateHash);
  assert.equal(eval120Forward.contentHash, eval120Backward.contentHash);

  const snap45Warm = simulatePhysicsUpToFrame(physicsScene, 45);
  clearPhysicsSnapshotCache();
  const snap45Cold = simulatePhysicsUpToFrame(physicsScene, 45);
  assert.equal(snap45Warm.stateHash, snap45Cold.stateHash);
  assert.ok(snap120Forward.bodies['physics-cube']);
  assert.notDeepEqual(snap0.bodies['physics-cube'].position, snap120Forward.bodies['physics-cube'].position);

  const forestScene = JSON.parse(
    fs.readFileSync(path.resolve(process.cwd(), 'examples/forest-3d-rig-showcase.kineta.json'), 'utf-8')
  ) as KinetaProject;
  clearPhysicsSnapshotCache();
  const orbSnap0 = simulatePhysicsUpToFrame(forestScene, 0);
  const orbSnap90 = simulatePhysicsUpToFrame(forestScene, 90);
  assert.notDeepEqual(orbSnap0.bodies['orb-collider']?.position, orbSnap90.bodies['orb-collider']?.position);
  console.log(
    `[PASS] physics determinism & colliders | f45=${snap45Cold.stateHash} | f120=${snap120Forward.stateHash}`
  );

  // Verify v1.0 Eulerian Fluid, Verlet Cloth, and Voronoi Fracture Determinism
  clearFluidSnapshotCache();
  const fluidCfg = {
    id: 'test-fire',
    preset: 'fire' as const,
    gridSize: 20,
    boundsSize: [140, 200, 140] as [number, number, number],
    nozzlePosition: [0, -70, 0] as [number, number, number],
    nozzleRadius: 22,
    velocity: [0, 120, 0] as [number, number, number],
    buoyancy: 1.8,
    vorticity: 1.2,
    dissipation: 0.97,
    temperature: 1.4,
    seed: 101,
  };
  const fluidWarm = simulateFluidUpToFrame(fluidCfg, 50, 30);
  clearFluidSnapshotCache();
  const fluidCold = simulateFluidUpToFrame(fluidCfg, 50, 30);
  assert.equal(fluidWarm.stateHash, fluidCold.stateHash, 'Fluid solver scrub hash mismatch');
  assert.ok(fluidCold.density.some((v) => v > 0.05), 'Expected active fluid plume density');

  clearClothSnapshotCache();
  const clothCfg = {
    id: 'test-banner',
    rows: 8,
    cols: 10,
    spacing: 14,
    pinIndices: [0, 10, 20, 30, 40, 50, 60, 70],
    stiffness: 0.88,
    wind: [90, 10, 24] as [number, number, number],
    turbulence: 35,
    damping: 0.985,
    seed: 17,
  };
  const cloth0 = simulateClothUpToFrame(clothCfg, 0, 30);
  const clothWarm = simulateClothUpToFrame(clothCfg, 45, 30);
  clearClothSnapshotCache();
  const clothCold = simulateClothUpToFrame(clothCfg, 45, 30);
  assert.equal(clothWarm.stateHash, clothCold.stateHash, 'Cloth solver scrub hash mismatch');
  assert.notEqual(cloth0.stateHash, clothCold.stateHash, 'Expected cloth vertices to deform in wind');

  const preShatter = evaluateVoronoiFracture(
    { triggerTimeSec: 2.0, shards: 10, impulseStrength: 240, seed: 77 },
    50,
    1.2
  );
  const postShatterA = evaluateVoronoiFracture(
    { triggerTimeSec: 2.0, shards: 10, impulseStrength: 240, seed: 77 },
    50,
    2.6
  );
  const postShatterB = evaluateVoronoiFracture(
    { triggerTimeSec: 2.0, shards: 10, impulseStrength: 240, seed: 77 },
    50,
    2.6
  );
  assert.equal(preShatter.shattered, false);
  assert.equal(postShatterA.shattered, true);
  assert.equal(postShatterA.shards.length, 10);
  assert.equal(postShatterA.stateHash, postShatterB.stateHash, 'Voronoi fracture non-deterministic');
  console.log(
    `[PASS] fluid + cloth + fracture determinism | fluid=${fluidCold.stateHash} | cloth=${clothCold.stateHash}`
  );

  // Verify Two-Bone & FABRIK IK + Binary GLB Parsing + SVG Morph/Trim
  const twoBone = solveTwoBoneIK([0, 0, 0], 60, 50, [65, 45, 10], [0, 0, 1]);
  const dist2B = Math.hypot(twoBone.endPos[0] - 65, twoBone.endPos[1] - 45, twoBone.endPos[2] - 10);
  assert.ok(dist2B < 0.25, `Two-bone IK missed target by ${dist2B}`);

  const fabrik = solveFabrikIK(
    [
      [0, 0, 0],
      [0, 40, 0],
      [0, 80, 0],
      [0, 120, 0],
    ],
    [40, 40, 40],
    [55, 70, 20],
    14
  );
  const endFabrik = fabrik[fabrik.length - 1];
  const distFabrik = Math.hypot(endFabrik[0] - 55, endFabrik[1] - 70, endFabrik[2] - 20);
  assert.ok(distFabrik < 0.5, `FABRIK missed target by ${distFabrik}`);

  const glbUri = createMinimalGlbDataUri(60);
  const glbBytes = Buffer.from(glbUri.split(',')[1], 'base64');
  assert.equal(glbBytes.readUInt32LE(0), 0x46546c67, 'Expected binary glTF magic header');
  const parsedGlb = parseGlbBuffer(new Uint8Array(glbBytes));
  assert.ok(parsedGlb && parsedGlb.mesh.positions.length >= 12 && parsedGlb.mesh.indices.length >= 12);

  const svgA = parseSvgPathToPolylines('M -100 0 L 0 -50 L 100 0 L 0 50 Z');
  const svgB = parseSvgPathToPolylines('M -100 -20 L 100 -20 L 100 20 L -100 20 Z');
  const morphed = morphSvgPolylines(svgA, svgB, 0.5);
  const trimmed = trimSvgPolylines(morphed, 0.1, 0.75, 0);
  assert.ok(morphed.length === 1 && morphed[0].points.length === 64, 'Expected 64-sample SVG morph');
  assert.ok(trimmed.length === 1 && trimmed[0].points.length >= 2, 'Expected valid trimmed SVG polyline');
  console.log('[PASS] Two-Bone/FABRIK IK, binary .glb parser, and SVG morph/trim');

  // Verify MCP kineta_render_frame across all showcase scenes & render passes
  const mcp = new KinetaMcpServer();
  for (const rel of [
    'examples/showcase.kineta.json',
    'examples/cinema-v1-showcase.kineta.json',
    'examples/physics-27d-showcase.kineta.json',
    'examples/forest-3d-rig-showcase.kineta.json',
  ]) {
    const scenePayload = JSON.parse(
      fs.readFileSync(path.resolve(process.cwd(), rel), 'utf-8')
    );

    const renderOnce = async (renderPass: 'beauty' | 'depth' = 'beauty') => {
      const res = (await mcp.handleRequest({
        jsonrpc: '2.0',
        id: 42,
        method: 'tools/call',
        params: {
          name: 'kineta_render_frame',
          arguments: { scene: scenePayload, frameIndex: 96, previewWidth: 480, renderPass },
        },
      })) as { result: { content: Array<{ type: string; data?: string }> } };

      const imgPart = res.result.content.find((c) => c.type === 'image');
      assert.ok(imgPart?.data, `MCP kineta_render_frame did not return an image payload for ${rel}`);
      return Buffer.from(imgPart.data, 'base64');
    };

    const pngA = await renderOnce('beauty');
    const pngB = await renderOnce('beauty');
    assert.equal(pngA.subarray(0, 8).toString('hex'), '89504e470d0a1a0a', `Invalid PNG signature for ${rel}`);
    assert.equal(pngA.readUInt32BE(16), 480, `Expected PNG width 480 for ${rel}`);
    assert.equal(pngA.readUInt32BE(20), 270, `Expected PNG height 270 for ${rel}`);
    assert.ok(pngA.length > 4000, `Unexpectedly small shaded PNG (${pngA.length} bytes) for ${rel}`);

    const shaA = crypto.createHash('sha256').update(pngA).digest('hex').slice(0, 16);
    const shaB = crypto.createHash('sha256').update(pngB).digest('hex').slice(0, 16);
    assert.equal(shaA, shaB, `Non-deterministic headless PNG output on ${rel}`);
    console.log(`[PASS] kineta-mcp kineta_render_frame (${rel}) PNG=${pngA.length} bytes sha256=${shaA}`);
  }

  // Verify beauty vs depth pass separation & RFC 6902 patch + presets
  const cinemaScene = JSON.parse(
    fs.readFileSync(path.resolve(process.cwd(), 'examples/cinema-v1-showcase.kineta.json'), 'utf-8')
  ) as KinetaProject;
  const depthRes = (await mcp.handleRequest({
    jsonrpc: '2.0',
    id: 421,
    method: 'tools/call',
    params: {
      name: 'kineta_render_frame',
      arguments: { scene: cinemaScene, frameIndex: 60, previewWidth: 320, renderPass: 'depth' },
    },
  })) as { result: { content: Array<{ type: string; data?: string }> } };
  const depthPng = Buffer.from(depthRes.result.content.find((c) => c.type === 'image')?.data ?? '', 'base64');
  assert.equal(depthPng.subarray(0, 8).toString('hex'), '89504e470d0a1a0a');

  const patchedInline = applyJsonPatchOps(cinemaScene, [
    { op: 'replace', path: '/meta/title', value: 'Patched Cinema Test' },
  ]) as KinetaProject;
  assert.equal(patchedInline.meta.title, 'Patched Cinema Test');
  assert.notEqual(cinemaScene.meta.title, 'Patched Cinema Test', 'applyJsonPatchOps should not mutate input');

  const patchToolRes = (await mcp.handleRequest({
    jsonrpc: '2.0',
    id: 422,
    method: 'tools/call',
    params: {
      name: 'kineta_patch_scene',
      arguments: {
        scene: cinemaScene,
        operations: [{ op: 'replace', path: '/camera/fov', value: 50 }],
      },
    },
  })) as { result: { isError?: boolean; content: Array<{ type: string; text?: string }> } };
  assert.notEqual(patchToolRes.result.isError, true);
  const patchJson = JSON.parse(patchToolRes.result.content[0]?.text ?? '{}') as { ok?: boolean; valid?: boolean };
  assert.equal(patchJson.ok, true);
  assert.equal(patchJson.valid, true);

  const presetsRes = (await mcp.handleRequest({
    jsonrpc: '2.0',
    id: 423,
    method: 'tools/call',
    params: { name: 'kineta_list_presets', arguments: {} },
  })) as { result: { content: Array<{ type: string; text?: string }> } };
  const presetsJson = JSON.parse(presetsRes.result.content[0]?.text ?? '{}') as {
    materials?: Record<string, unknown>;
    lighting?: Record<string, unknown>;
    cameraRigs?: Record<string, unknown>;
  };
  assert.ok(presetsJson.materials?.['pbr-chrome'] && presetsJson.lighting?.['cinema-three-point']);
  console.log('[PASS] renderPass=depth, kineta_patch_scene (RFC 6902), and kineta_list_presets');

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

  // Smoke-test kineta_probe_audio (with PCM bands + beatTimestamps) + kineta_render_video with pro audio muxing
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'kineta-verify-'));
  try {
    const tmpWav = path.join(tmpDir, 'tone.wav');
    const tmpVoiceWav = path.join(tmpDir, 'voice.wav');
    const tmpScene = path.join(tmpDir, 'mini.kineta.json');
    const tmpMp4 = path.join(tmpDir, 'mini.mp4');

    await execFileAsync('ffmpeg', [
      '-y',
      '-f',
      'lavfi',
      '-i',
      'sine=frequency=440:duration=0.6',
      '-ar',
      '48000',
      '-ac',
      '2',
      tmpWav,
    ]);
    await execFileAsync('ffmpeg', [
      '-y',
      '-f',
      'lavfi',
      '-i',
      'sine=frequency=220:duration=0.4',
      '-ar',
      '48000',
      '-ac',
      '2',
      tmpVoiceWav,
    ]);

    const probeRes = (await mcp.handleRequest({
      jsonrpc: '2.0',
      id: 44,
      method: 'tools/call',
      params: {
        name: 'kineta_probe_audio',
        arguments: { audioPath: tmpWav, fps: 24 },
      },
    })) as { result: { isError?: boolean; content: Array<{ type: string; text?: string }> } };
    assert.notEqual(probeRes.result.isError, true, `kineta_probe_audio failed: ${probeRes.result.content[0]?.text}`);
    const probeJson = JSON.parse(probeRes.result.content[0]?.text ?? '{}') as {
      ok?: boolean;
      durationSec?: number;
      sampleRate?: number;
      frames?: Array<{ rms: number; mouthOpen: number }>;
      beatTimestampsSec?: number[];
    };
    assert.equal(probeJson.ok, true);
    assert.ok((probeJson.durationSec ?? 0) >= 0.4, 'Expected probed duration >= 0.4s');
    assert.ok((probeJson.frames?.length ?? 0) >= 10, 'Expected per-frame PCM audio envelope samples');
    assert.ok(Array.isArray(probeJson.beatTimestampsSec), 'Expected beatTimestampsSec array');
    console.log(
      `[PASS] kineta-mcp kineta_probe_audio duration=${probeJson.durationSec}s sr=${probeJson.sampleRate} frames=${probeJson.frames?.length}`
    );

    const miniProject: KinetaProject = {
      version: '1.0',
      meta: { title: 'Mini Fallback Render', author: 'AYUSH MONDAL', seed: 7 },
      canvas: { width: 128, height: 72, fps: 12, durationSeconds: 0.5, backgroundColor: '#121214' },
      camera: { position: [0, 0, 400], target: [0, 0, 0], fov: 45, near: 10, far: 4000 },
      lights: [{ id: 'amb', type: 'ambient', color: '#FFFFFF', intensity: 0.6 }],
      audioTracks: [
        { id: 'voice', src: tmpVoiceWav, startSec: 0, volume: 0.9 },
        {
          id: 'tone',
          src: tmpWav,
          startSec: 0,
          volume: 0.7,
          fadeInSec: 0.05,
          fadeOutSec: 0.08,
          trimStartSec: 0.05,
          trimEndSec: 0.55,
          duckUnderTrackId: 'voice',
          duckDb: -12,
          reverb: 0.25,
        },
      ],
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
    console.log(`[PASS] kineta-mcp kineta_render_video (multi-track sidechain ducking + loudnorm) MP4=${mp4Size} bytes`);

    // 19. FrameCache hit/miss byte-exact parity + automatic invalidation on property change
    const fcDir = path.join(tmpDir, 'fc-cache');
    const fc = new FrameCache(fcDir);
    const fcProj = structuredClone(miniProject);
    const fcProjId = computeProjectCacheId(fcProj);
    const fcCtx = createRenderContext(320, 180);
    const fcEval0 = evaluateSceneFrame(fcProj, 0);
    const fcRender0 = renderHeadlessPreviewRgba(fcProj, 0, 320, 'beauty', { ctx: fcCtx });
    const fcHash0 = computeFrameCacheHash(fcEval0, {
      renderPass: 'beauty',
      width: fcRender0.width,
      height: fcRender0.height,
    });
    assert.equal(fc.get(fcProjId, fcHash0, fcRender0.rgba.byteLength), null, 'Expected cold cache miss');
    fc.put(
      fcProjId,
      fcHash0,
      new Uint8ClampedArray(fcRender0.rgba.buffer, fcRender0.rgba.byteOffset, fcRender0.rgba.byteLength)
    );
    const fcHit0 = fc.get(fcProjId, fcHash0, fcRender0.rgba.byteLength);
    assert.ok(fcHit0, 'Expected warm cache hit');
    assert.deepEqual(Buffer.from(fcHit0), Buffer.from(fcRender0.rgba), 'FrameCache hit bytes mismatch');

    fcProj.scenes[0].layers[0].transform.position[0] += 40;
    const fcEvalMut = evaluateSceneFrame(fcProj, 0);
    const fcHashMut = computeFrameCacheHash(fcEvalMut, {
      renderPass: 'beauty',
      width: fcRender0.width,
      height: fcRender0.height,
    });
    assert.notEqual(fcHashMut, fcHash0, 'FrameCache hash did not invalidate after layer edit');
    assert.equal(fc.get(fcProjId, fcHashMut, fcRender0.rgba.byteLength), null, 'Mutated scene hit stale cache entry');
    console.log(`[PASS] FrameCache SHA-256 hit/miss parity & auto-invalidation | h0=${fcHash0.slice(0, 12)}`);

    // 20. Half-res Poisson SSAO determinism & crevice darkening check
    const ssaoScene: KinetaProject = {
      version: '1.0',
      meta: { title: 'SSAO Verify', author: 'AYUSH MONDAL', seed: 99 },
      canvas: { width: 240, height: 136, fps: 24, durationSeconds: 1, backgroundColor: '#1E222A' },
      camera: { position: [0, 30, 320], target: [0, 0, 0], fov: 45, near: 10, far: 4000 },
      lights: [{ id: 'key', type: 'directional', color: '#FFFFFF', intensity: 1.15, position: [180, 260, 340] }],
      environment: {
        skyTopColor: '#252A34',
        skyBottomColor: '#181B22',
        ssao: { enabled: true, radius: 22, intensity: 0.9, bias: 3, samples: 8, seed: 1337 },
      },
      scenes: [
        {
          id: 'ssao-s1',
          name: 'SSAO',
          startSec: 0,
          endSec: 1,
          layers: [
            {
              id: 'back-wall',
              name: 'Wall',
              kind: '3d',
              meshType: 'cube',
              radius: 120,
              startSec: 0,
              endSec: 1,
              transform: { position: [0, 0, -40], rotation: [0, 0, 0], scale: [1.6, 1.2, 0.2] },
              material: { color: '#D1D5DB', metalness: 0.1, roughness: 0.7 },
            },
            {
              id: 'front-cube',
              name: 'Front',
              kind: '3d',
              meshType: 'cube',
              radius: 65,
              startSec: 0,
              endSec: 1,
              transform: { position: [0, 0, 24], rotation: [12, 20, 0], scale: [1, 1, 1] },
              material: { color: '#E2E4E9', metalness: 0.2, roughness: 0.5 },
            },
          ],
        },
      ],
    };
    const ssaoA = renderHeadlessPreviewRgba(ssaoScene, 0, 240, 'beauty').rgba;
    const ssaoB = renderHeadlessPreviewRgba(ssaoScene, 0, 240, 'beauty').rgba;
    const ssaoShaA = crypto.createHash('sha256').update(ssaoA).digest('hex');
    const ssaoShaB = crypto.createHash('sha256').update(ssaoB).digest('hex');
    assert.equal(ssaoShaA, ssaoShaB, 'Half-res SSAO render is non-deterministic');
    const noSsaoScene = structuredClone(ssaoScene);
    noSsaoScene.environment!.ssao!.enabled = false;
    const noSsaoBuf = renderHeadlessPreviewRgba(noSsaoScene, 0, 240, 'beauty').rgba;
    let sumSsao = 0;
    let sumNoSsao = 0;
    for (let i = 0; i < ssaoA.length; i += 4) {
      sumSsao += ssaoA[i] + ssaoA[i + 1] + ssaoA[i + 2];
      sumNoSsao += noSsaoBuf[i] + noSsaoBuf[i + 1] + noSsaoBuf[i + 2];
    }
    assert.ok(sumSsao < sumNoSsao, `Expected SSAO to darken crevices (${sumSsao} vs ${sumNoSsao})`);
    console.log(`[PASS] half-res Poisson SSAO determinism & crevice darkening | sha=${ssaoShaA.slice(0, 16)}`);

    // 21. characterRig + autoBlink + lipSyncTrackId deterministic viseme progression
    const rigTalkProject: KinetaProject = {
      version: '1.0',
      meta: { title: 'CharacterRig Verify', author: 'AYUSH MONDAL', seed: 12 },
      canvas: { width: 240, height: 240, fps: 30, durationSeconds: 2, backgroundColor: '#121216' },
      camera: { position: [0, 20, 420], target: [0, 10, 0], fov: 45, near: 10, far: 4000 },
      lights: [{ id: 'amb', type: 'ambient', color: '#FFFFFF', intensity: 0.9 }],
      scenes: [
        {
          id: 'char-s1',
          name: 'Char',
          startSec: 0,
          endSec: 2,
          layers: [
            {
              id: 'hero-rig',
              name: 'Hero',
              kind: 'characterRig',
              style: '2.7d-toon',
              expression: 'happy',
              pose: 'celebrate',
              accessories: ['hat', 'glasses', 'badge'],
              autoBlink: true,
              lipSyncTrackId: 'vox',
              squashStretch: true,
              startSec: 0,
              endSec: 2,
              transform: { position: [0, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] },
            },
          ],
        },
      ],
    };
    const audioFeatures = {
      vox: {
        rmsByFrame: [0.005, 0.36, 0.16],
        zcrByFrame: [0.02, 0.38, 0.06],
      },
    };
    const charEv0 = evaluateSceneFrame(rigTalkProject, 0, { audioFeaturesByTrack: audioFeatures });
    const charEv1 = evaluateSceneFrame(rigTalkProject, 1, { audioFeaturesByTrack: audioFeatures });
    const charEv2 = evaluateSceneFrame(rigTalkProject, 2, { audioFeaturesByTrack: audioFeatures });
    assert.equal(charEv0.layers[0].characterState?.mouthViseme, 'closed');
    assert.equal(charEv1.layers[0].characterState?.mouthViseme, 'ee');
    assert.equal(charEv2.layers[0].characterState?.mouthViseme, 'oh');
    const charRenderA = renderHeadlessPreviewRgba(rigTalkProject, 1, 240, 'beauty', {
      audioFeaturesByTrack: audioFeatures,
    }).rgba;
    const charRenderB = renderHeadlessPreviewRgba(rigTalkProject, 1, 240, 'beauty', {
      audioFeaturesByTrack: audioFeatures,
    }).rgba;
    assert.deepEqual(Buffer.from(charRenderA), Buffer.from(charRenderB), 'characterRig render non-deterministic');
    console.log('[PASS] characterRig lip-sync visemes (closed/ee/oh) + autoBlink determinism');

    // 22. Scene transitionOut (whipPan) zero-flash check
    const transProject: KinetaProject = {
      version: '1.0',
      meta: { title: 'WhipPan Verify', author: 'AYUSH MONDAL', seed: 55 },
      canvas: { width: 240, height: 136, fps: 30, durationSeconds: 2, backgroundColor: '#121214' },
      camera: { position: [0, 0, 500], target: [0, 0, 0], fov: 45, near: 10, far: 4000 },
      lights: [{ id: 'amb', type: 'ambient', color: '#FFFFFF', intensity: 1 }],
      scenes: [
        {
          id: 't-s1',
          name: 'Scene 1',
          startSec: 0,
          endSec: 1.0,
          backgroundColor: '#1D4ED8',
          transitionOut: { type: 'whipPan', durationSeconds: 0.4, direction: 'left' },
          layers: [
            {
              id: 'b1',
              name: 'Box1',
              kind: '3d',
              meshType: 'cube',
              radius: 80,
              startSec: 0,
              endSec: 1.0,
              transform: { position: [-40, 0, 0], rotation: [10, 20, 0], scale: [1, 1, 1] },
              material: { color: '#FACC15', metalness: 0.2, roughness: 0.4 },
            },
          ],
        },
        {
          id: 't-s2',
          name: 'Scene 2',
          startSec: 1.0,
          endSec: 2.0,
          backgroundColor: '#B91C1C',
          layers: [
            {
              id: 'b2',
              name: 'Box2',
              kind: '3d',
              meshType: 'sphere',
              radius: 85,
              startSec: 1.0,
              endSec: 2.0,
              transform: { position: [40, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] },
              material: { color: '#E2E8F0', metalness: 0.3, roughness: 0.3 },
            },
          ],
        },
      ],
    };
    const trMidA = renderHeadlessPreviewRgba(transProject, 24, 240, 'beauty').rgba; // t=0.80s
    const trMidB = renderHeadlessPreviewRgba(transProject, 24, 240, 'beauty').rgba;
    const trBefore = renderHeadlessPreviewRgba(transProject, 5, 240, 'beauty').rgba;
    const trAfter = renderHeadlessPreviewRgba(transProject, 45, 240, 'beauty').rgba;
    assert.deepEqual(Buffer.from(trMidA), Buffer.from(trMidB), 'whipPan transition non-deterministic');
    let lumaSum = 0;
    for (let i = 0; i < trMidA.length; i += 4) {
      lumaSum += 0.2126 * trMidA[i] + 0.7152 * trMidA[i + 1] + 0.0722 * trMidA[i + 2];
    }
    const meanLuma = lumaSum / (trMidA.length / 4);
    assert.ok(meanLuma > 25, `Expected non-black whipPan midpoint frame (meanLuma=${meanLuma.toFixed(1)})`);
    assert.notEqual(
      crypto.createHash('sha256').update(trMidA).digest('hex'),
      crypto.createHash('sha256').update(trBefore).digest('hex')
    );
    assert.notEqual(
      crypto.createHash('sha256').update(trMidA).digest('hex'),
      crypto.createHash('sha256').update(trAfter).digest('hex')
    );
    console.log(`[PASS] transitionOut=whipPan zero-flash compositing | meanLuma=${meanLuma.toFixed(1)}`);

    // 23. video layer deterministic trimmed & looped playback
    const tmpClip = path.join(tmpDir, 'clip.mp4');
    await execFileAsync('ffmpeg', [
      '-y',
      '-f',
      'lavfi',
      '-i',
      'testsrc=duration=0.6:size=96x64:rate=15',
      '-pix_fmt',
      'yuv420p',
      tmpClip,
    ]);
    const videoProject: KinetaProject = {
      version: '1.0',
      meta: { title: 'Video Layer Verify', author: 'AYUSH MONDAL', seed: 33 },
      canvas: { width: 160, height: 120, fps: 15, durationSeconds: 1, backgroundColor: '#121214' },
      camera: { position: [0, 0, 400], target: [0, 0, 0], fov: 45, near: 10, far: 4000 },
      lights: [{ id: 'amb', type: 'ambient', color: '#FFFFFF', intensity: 1 }],
      scenes: [
        {
          id: 'vid-s1',
          name: 'Video',
          startSec: 0,
          endSec: 1,
          layers: [
            {
              id: 'clip-layer',
              name: 'Clip',
              kind: 'video',
              src: tmpClip,
              trimStart: 0.1,
              trimEnd: 0.4,
              playbackRate: 1.0,
              loop: true,
              width: 120,
              height: 80,
              startSec: 0,
              endSec: 1,
              transform: { position: [0, 0, 0], rotation: [0, 0, 0], scale: [1, 1, 1] },
            },
          ],
        },
      ],
    };
    const vidEv0 = evaluateSceneFrame(videoProject, 0);
    const vidEv6 = evaluateSceneFrame(videoProject, 6); // 0.4s -> wrapped past 0.3s span back near 0.2s
    assert.ok(Math.abs((vidEv0.layers[0].videoSourceTimeSec ?? -1) - 0.1) < 0.001);
    assert.ok((vidEv6.layers[0].videoSourceTimeSec ?? 0) >= 0.1 && (vidEv6.layers[0].videoSourceTimeSec ?? 1) < 0.4);
    const vidFrameA = renderHeadlessPreviewRgba(videoProject, 2, 160, 'beauty').rgba;
    const vidFrameB = renderHeadlessPreviewRgba(videoProject, 2, 160, 'beauty').rgba;
    const vidFrame0 = renderHeadlessPreviewRgba(videoProject, 0, 160, 'beauty').rgba;
    assert.deepEqual(Buffer.from(vidFrameA), Buffer.from(vidFrameB), 'video layer render non-deterministic');
    assert.notEqual(
      crypto.createHash('sha256').update(vidFrameA).digest('hex'),
      crypto.createHash('sha256').update(vidFrame0).digest('hex'),
      'Expected distinct decoded video frames across timestamps'
    );
    console.log('[PASS] video layer trimmed/looped FFmpeg frame decoding & determinism');

    // 24. kineta_lint_layout layout & WCAG contrast & caption-head collision check
    const badLayoutProject: KinetaProject = {
      version: '1.0',
      meta: { title: 'Bad Layout', author: 'AYUSH MONDAL', seed: 1 },
      canvas: { width: 720, height: 1280, fps: 30, durationSeconds: 2, backgroundColor: '#121216' },
      camera: { position: [0, 0, 720], target: [0, 0, 0], fov: 45, near: 10, far: 4000 },
      lights: [{ id: 'amb', type: 'ambient', color: '#FFFFFF', intensity: 1 }],
      captions: {
        enabled: true,
        style: 'word-pop-stroke',
        positionY: 0.44,
        fontSize: 52,
        wordTimeline: [{ word: 'COLLIDE', startSec: 0, endSec: 2, emphasis: 'alert' }],
      },
      scenes: [
        {
          id: 'lint-s1',
          name: 'Lint',
          startSec: 0,
          endSec: 2,
          layers: [
            {
              id: 'presenter',
              name: 'Presenter',
              kind: 'characterRig',
              style: '2.7d-toon',
              startSec: 0,
              endSec: 2,
              transform: { position: [0, -20, 0], rotation: [0, 0, 0], scale: [1, 1, 1] },
            },
            {
              id: 'bad-headline',
              name: 'BadText',
              kind: '2d',
              startSec: 0,
              endSec: 2,
              transform: { position: [0, 240, 0], rotation: [0, 0, 0], scale: [1, 1, 1] },
              text: {
                content: 'THIS EXTREMELY LONG HEADLINE DEFINITELY OVERFLOWS THE NARROW CANVAS SAFE MARGIN WIDTH',
                fontSize: 48,
                color: '#191B20',
                align: 'center',
              },
            },
          ],
        },
      ],
    };
    const lintReport = lintKinetaLayout(badLayoutProject, tmpDir, [0.5]);
    assert.equal(lintReport.ok, false, 'Expected lintKinetaLayout to report errors');
    const issueCodes = new Set(lintReport.issues.map((i) => i.code));
    assert.ok(issueCodes.has('TEXT_OVERFLOW'), 'Expected TEXT_OVERFLOW defect');
    assert.ok(issueCodes.has('LOW_CONTRAST'), 'Expected LOW_CONTRAST defect');
    assert.ok(issueCodes.has('CAPTION_HEAD_COLLISION'), 'Expected CAPTION_HEAD_COLLISION defect');
    console.log(`[PASS] kineta_lint_layout caught defects: ${[...issueCodes].join(', ')}`);

    // 25. Multi-worker worker_threads parity vs single-worker renderVideoNodeFfmpeg
    const outW1 = path.join(tmpDir, 'parity_w1.mp4');
    const outW2 = path.join(tmpDir, 'parity_w2.mp4');
    const parityScene: KinetaProject = {
      ...miniProject,
      audioTracks: undefined,
      canvas: { width: 128, height: 72, fps: 12, durationSeconds: 0.5, backgroundColor: '#121214' },
    };
    await renderVideoNodeFfmpeg(parityScene, tmpDir, outW1, {
      preset: 'low-mem',
      workers: 1,
      useCache: false,
    });
    await renderVideoNodeFfmpeg(parityScene, tmpDir, outW2, {
      preset: 'low-mem',
      workers: 2,
      useCache: false,
    });
    const decodeRaw = async (mp4: string): Promise<Buffer> => {
      const { stdout } = await execFileAsync(
        'ffmpeg',
        ['-v', 'error', '-i', mp4, '-f', 'rawvideo', '-pix_fmt', 'rgba', 'pipe:1'],
        { encoding: 'buffer', maxBuffer: 16 * 1024 * 1024 }
      );
      return stdout;
    };
    const rawW1 = await decodeRaw(outW1);
    const rawW2 = await decodeRaw(outW2);
    const shaW1 = crypto.createHash('sha256').update(rawW1).digest('hex');
    const shaW2 = crypto.createHash('sha256').update(rawW2).digest('hex');
    assert.equal(shaW1, shaW2, 'Multi-worker video frames diverged from single-worker output');
    console.log(`[PASS] worker_threads multi-worker (w=2) byte-exact parity | sha=${shaW1.slice(0, 16)}`);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
