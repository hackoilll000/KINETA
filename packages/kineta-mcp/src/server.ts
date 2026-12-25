import { execFile, spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import readline from 'node:readline';
import { promisify } from 'node:util';
import {
  evaluateSceneFrame,
  getTotalFrameCount,
  validateKinetaProject,
  type KinetaProject,
} from '@kineta/schema';
import { drawBitmapText, type Rgba } from './bitmapFont';
import { renderHeadlessPreviewRgba } from './headlessRenderer';
import { encodeRgbaToPng } from './png';

const execFileAsync = promisify(execFile);

interface JsonRpcRequest {
  jsonrpc: '2.0';
  id?: string | number | null;
  method: string;
  params?: Record<string, unknown>;
}

const REPO_ROOT = path.resolve(process.cwd());

function readRepoFileSafe(relPath: string): string {
  const full = path.resolve(REPO_ROOT, relPath);
  if (!fs.existsSync(full)) {
    throw new Error(`File not found: ${relPath}`);
  }
  return fs.readFileSync(full, 'utf-8');
}

function resolveProjectPath(rawPath: string, baseDir = REPO_ROOT): string {
  return path.isAbsolute(rawPath) ? path.resolve(rawPath) : path.resolve(baseDir, rawPath);
}

interface ResolvedAudioTrack {
  path: string;
  startSec: number;
  volume: number;
}

function resolveProjectAudioTracks(project: KinetaProject, sceneDir: string): ResolvedAudioTrack[] {
  const rawTracks = [...(project.audioTracks ?? []), ...(project.audio ?? [])];
  const out: ResolvedAudioTrack[] = [];
  for (const trk of rawTracks) {
    if (!trk.src) continue;
    const candidates = path.isAbsolute(trk.src)
      ? [trk.src]
      : [
          path.resolve(sceneDir, trk.src),
          path.resolve(REPO_ROOT, trk.src),
          path.resolve(process.cwd(), trk.src),
        ];
    const found = candidates.find((c) => fs.existsSync(c) && fs.statSync(c).isFile());
    if (found) {
      out.push({
        path: found,
        startSec: Math.max(0, trk.startSec ?? 0),
        volume: Math.max(0, Math.min(2, trk.volume ?? 1)),
      });
    }
  }
  return out;
}

async function isBinaryOnPath(binary: string, args: string[] = ['--version']): Promise<boolean> {
  try {
    await execFileAsync(binary, args, { cwd: REPO_ROOT });
    return true;
  } catch {
    return false;
  }
}

async function renderVideoNodeFfmpeg(
  project: KinetaProject,
  sceneDir: string,
  outputPath: string,
  preset: 'standard' | 'low-mem'
): Promise<{
  ok: true;
  engineUsed: 'node-fallback';
  outputPath: string;
  totalFrames: number;
  durationSec: number;
  width: number;
  height: number;
  fps: number;
  audioTracksMuxed: number;
}> {
  const absOut = resolveProjectPath(outputPath, REPO_ROOT);
  fs.mkdirSync(path.dirname(absOut), { recursive: true });

  const totalFrames = getTotalFrameCount(project);
  const fps = Math.max(1, project.canvas.fps);
  const firstFrame = renderHeadlessPreviewRgba(project, 0, project.canvas.width);
  const width = firstFrame.width;
  const height = firstFrame.height;
  const muxTracks = resolveProjectAudioTracks(project, sceneDir);

  const ffmpegArgs: string[] = [
    '-y',
    '-f',
    'rawvideo',
    '-pix_fmt',
    'rgba',
    '-s',
    `${width}x${height}`,
    '-r',
    fps.toFixed(3),
    '-i',
    '-',
  ];

  for (const track of muxTracks) {
    ffmpegArgs.push('-i', track.path);
  }

  ffmpegArgs.push(
    '-c:v',
    'libx264',
    '-preset',
    preset === 'low-mem' ? 'ultrafast' : 'medium',
    '-pix_fmt',
    'yuv420p',
    '-movflags',
    '+faststart'
  );

  if (muxTracks.length === 1) {
    const trk = muxTracks[0];
    const delayMs = Math.round(Math.max(0, trk.startSec) * 1000);
    const vol = Math.max(0, Math.min(2, trk.volume));
    ffmpegArgs.push(
      '-map',
      '0:v:0',
      '-map',
      '1:a:0',
      '-af',
      `adelay=${delayMs}|${delayMs},volume=${vol.toFixed(3)}`,
      '-c:a',
      'aac',
      '-ar',
      '48000',
      '-ac',
      '2',
      '-b:a',
      '192k',
      '-shortest'
    );
  } else if (muxTracks.length > 1) {
    const filterParts: string[] = [];
    let mixInputs = '';
    for (let i = 0; i < muxTracks.length; i++) {
      const trk = muxTracks[i];
      const delayMs = Math.round(Math.max(0, trk.startSec) * 1000);
      const vol = Math.max(0, Math.min(2, trk.volume));
      filterParts.push(`[${i + 1}:a]adelay=${delayMs}|${delayMs},volume=${vol.toFixed(3)}[a${i}]`);
      mixInputs += `[a${i}]`;
    }
    filterParts.push(
      `${mixInputs}amix=inputs=${muxTracks.length}:duration=longest:dropout_transition=0[aout]`
    );
    ffmpegArgs.push(
      '-filter_complex',
      filterParts.join(';'),
      '-map',
      '0:v:0',
      '-map',
      '[aout]',
      '-c:a',
      'aac',
      '-ar',
      '48000',
      '-ac',
      '2',
      '-b:a',
      '192k',
      '-shortest'
    );
  }

  ffmpegArgs.push(absOut);

  const child = spawn('ffmpeg', ffmpegArgs, {
    cwd: REPO_ROOT,
    shell: false,
    stdio: ['pipe', 'ignore', 'pipe'],
  });

  const stderrChunks: Buffer[] = [];
  child.stderr.on('data', (chunk: Buffer) => stderrChunks.push(chunk));

  const exitPromise = new Promise<void>((resolve, reject) => {
    child.on('error', (err) => reject(err));
    child.on('close', (code) => {
      if (code === 0) {
        resolve();
      } else {
        const errText = Buffer.concat(stderrChunks).toString('utf-8').slice(-800);
        reject(new Error(`ffmpeg exited with code ${code ?? -1}: ${errText}`));
      }
    });
  });

  const writeChunk = (buf: Uint8Array): Promise<void> =>
    new Promise((resolve, reject) => {
      if (!child.stdin) {
        reject(new Error('ffmpeg stdin stream is unavailable.'));
        return;
      }
      const ok = child.stdin.write(buf, (err) => {
        if (err) reject(err);
      });
      if (ok) {
        resolve();
      } else {
        child.stdin.once('drain', resolve);
      }
    });

  await writeChunk(firstFrame.rgba);
  for (let f = 1; f < totalFrames; f++) {
    const { rgba } = renderHeadlessPreviewRgba(project, f, width);
    await writeChunk(rgba);
  }

  child.stdin.end();
  await exitPromise;

  return {
    ok: true,
    engineUsed: 'node-fallback',
    outputPath: absOut,
    totalFrames,
    durationSec: project.canvas.durationSeconds,
    width,
    height,
    fps,
    audioTracksMuxed: muxTracks.length,
  };
}

function drawRectBorder(
  buf: Uint8Array,
  w: number,
  h: number,
  x0: number,
  y0: number,
  rw: number,
  rh: number,
  col: Rgba
): void {
  const xEnd = Math.min(w - 1, x0 + rw - 1);
  const yEnd = Math.min(h - 1, y0 + rh - 1);
  for (let x = Math.max(0, x0); x <= xEnd; x++) {
    for (const y of [y0, yEnd]) {
      if (y < 0 || y >= h) continue;
      const idx = (y * w + x) * 4;
      buf[idx] = col[0];
      buf[idx + 1] = col[1];
      buf[idx + 2] = col[2];
      buf[idx + 3] = 255;
    }
  }
  for (let y = Math.max(0, y0); y <= yEnd; y++) {
    for (const x of [x0, xEnd]) {
      if (x < 0 || x >= w) continue;
      const idx = (y * w + x) * 4;
      buf[idx] = col[0];
      buf[idx + 1] = col[1];
      buf[idx + 2] = col[2];
      buf[idx + 3] = 255;
    }
  }
}

function fillRectRgba(
  buf: Uint8Array,
  w: number,
  h: number,
  x0: number,
  y0: number,
  rw: number,
  rh: number,
  col: Rgba
): void {
  const xs = Math.max(0, Math.round(x0));
  const xe = Math.min(w, Math.round(x0 + rw));
  const ys = Math.max(0, Math.round(y0));
  const ye = Math.min(h, Math.round(y0 + rh));
  const a = col[3] / 255;
  const inv = 1 - a;
  for (let y = ys; y < ye; y++) {
    for (let x = xs; x < xe; x++) {
      const idx = (y * w + x) * 4;
      buf[idx] = Math.round(col[0] * a + buf[idx] * inv);
      buf[idx + 1] = Math.round(col[1] * a + buf[idx + 1] * inv);
      buf[idx + 2] = Math.round(col[2] * a + buf[idx + 2] * inv);
      buf[idx + 3] = 255;
    }
  }
}

export class KinetaMcpServer {
  private readonly tools = [
    {
      name: 'kineta_get_schema',
      description:
        'Returns the KINETA Draft 2020-12 JSON Schema and concise authoring guidelines.',
      inputSchema: { type: 'object', properties: {} },
    },
    {
      name: 'kineta_validate_scene',
      description:
        'Validates a *.kineta.json scene payload and returns exact JSON paths with fix hints.',
      inputSchema: {
        type: 'object',
        required: ['scene'],
        properties: {
          scene: { type: 'object', description: 'Parsed *.kineta.json project object' },
        },
      },
    },
    {
      name: 'kineta_render_frame',
      description:
        'Deterministically renders a single frame (by frameIndex or timeSec) and returns a base64 PNG preview image for visual inspection.',
      inputSchema: {
        type: 'object',
        required: ['scene'],
        properties: {
          scene: { type: 'object' },
          frameIndex: { type: 'integer', minimum: 0 },
          timeSec: { type: 'number', minimum: 0 },
          previewWidth: { type: 'integer', minimum: 128, maximum: 1280 },
        },
      },
    },
    {
      name: 'kineta_render_contact_sheet',
      description:
        'Renders multiple key timestamps of a *.kineta.json scene into a labeled multi-panel PNG storyboard contact sheet for fast agent visual inspection.',
      inputSchema: {
        type: 'object',
        required: ['scene'],
        properties: {
          scene: { type: 'object' },
          timestampsSec: {
            type: 'array',
            items: { type: 'number', minimum: 0 },
          },
          cols: { type: 'integer', minimum: 1, maximum: 8 },
          rows: { type: 'integer', minimum: 1, maximum: 6 },
          tileWidth: { type: 'integer', minimum: 128, maximum: 960 },
        },
      },
    },
    {
      name: 'kineta_probe_audio',
      description:
        'Probes a local audio file via ffprobe and ffmpeg volumedetect/silencedetect to return duration, loudness, and silence intervals.',
      inputSchema: {
        type: 'object',
        required: ['audioPath'],
        properties: {
          audioPath: { type: 'string' },
          silenceNoiseDb: { type: 'number' },
          minSilenceSec: { type: 'number', minimum: 0.05 },
        },
      },
    },
    {
      name: 'kineta_render_video',
      description:
        'Executes a local deterministic MP4 render (using the Rust kineta binary if available, or pure Node/FFmpeg fallback with audio muxing) and returns structured render metadata.',
      inputSchema: {
        type: 'object',
        required: ['scenePath', 'outputPath'],
        properties: {
          scenePath: { type: 'string' },
          outputPath: { type: 'string' },
          backend: { type: 'string', enum: ['auto', 'webgpu', 'webgl2', 'cpu'] },
          preset: { type: 'string', enum: ['standard', 'low-mem'] },
          maxMemoryMb: { type: 'integer', minimum: 128 },
        },
      },
    },
    {
      name: 'kineta_list_templates',
      description: 'Lists built-in KINETA scene templates under examples/.',
      inputSchema: { type: 'object', properties: {} },
    },
    {
      name: 'kineta_cache_inspect',
      description: 'Inspects or prunes the .kineta-cache/ Blake3 delta render cache.',
      inputSchema: {
        type: 'object',
        properties: {
          cacheDir: { type: 'string' },
          clean: { type: 'boolean' },
        },
      },
    },
  ];

  private readonly resources = [
    {
      uri: 'kineta://schema/v1',
      name: 'KINETA Scene Schema v1.0',
      mimeType: 'application/schema+json',
    },
    {
      uri: 'kineta://examples/showcase',
      name: 'Flagship Showcase Scene',
      mimeType: 'application/json',
    },
    {
      uri: 'kineta://docs/motion-rules',
      name: 'KINETA AI Agent Motion Authoring Manual',
      mimeType: 'text/markdown',
    },
  ];

  public async handleRequest(req: JsonRpcRequest): Promise<Record<string, unknown> | null> {
    const id = req.id ?? null;

    if (req.method === 'notifications/initialized') {
      return null;
    }

    if (req.method === 'initialize') {
      return {
        jsonrpc: '2.0',
        id,
        result: {
          protocolVersion: '2024-11-05',
          capabilities: {
            tools: {},
            resources: {},
          },
          serverInfo: {
            name: 'kineta-mcp',
            version: '0.3.0',
          },
        },
      };
    }

    if (req.method === 'tools/list') {
      return { jsonrpc: '2.0', id, result: { tools: this.tools } };
    }

    if (req.method === 'resources/list') {
      return { jsonrpc: '2.0', id, result: { resources: this.resources } };
    }

    if (req.method === 'resources/read') {
      const uri = String(req.params?.uri ?? '');
      try {
        const text =
          uri === 'kineta://schema/v1'
            ? readRepoFileSafe('packages/kineta-schema/schema/kineta.schema.json')
            : uri === 'kineta://examples/showcase'
              ? readRepoFileSafe('examples/showcase.kineta.json')
              : readRepoFileSafe('AGENTS.md');
        return {
          jsonrpc: '2.0',
          id,
          result: {
            contents: [{ uri, mimeType: 'text/plain', text }],
          },
        };
      } catch (err) {
        return this.errorResponse(id, -32002, err instanceof Error ? err.message : 'Resource error');
      }
    }

    if (req.method === 'tools/call') {
      const name = String(req.params?.name ?? '');
      const args = (req.params?.arguments ?? {}) as Record<string, unknown>;
      return {
        jsonrpc: '2.0',
        id,
        result: await this.callTool(name, args),
      };
    }

    return this.errorResponse(id, -32601, `Unknown MCP method: ${req.method}`);
  }

  private async callTool(
    name: string,
    args: Record<string, unknown>
  ): Promise<Record<string, unknown>> {
    switch (name) {
      case 'kineta_get_schema': {
        const schema = readRepoFileSafe('packages/kineta-schema/schema/kineta.schema.json');
        return {
          content: [{ type: 'text', text: schema }],
        };
      }

      case 'kineta_validate_scene': {
        const result = validateKinetaProject(args.scene);
        return {
          content: [{ type: 'text', text: JSON.stringify(result, null, 2) }],
          isError: !result.valid,
        };
      }

      case 'kineta_render_frame': {
        const validation = validateKinetaProject(args.scene);
        if (!validation.valid) {
          return {
            content: [{ type: 'text', text: JSON.stringify(validation, null, 2) }],
            isError: true,
          };
        }
        const project = args.scene as KinetaProject;
        const fps = Math.max(1, project.canvas.fps);
        const frameIdx =
          typeof args.frameIndex === 'number'
            ? args.frameIndex
            : typeof args.timeSec === 'number'
              ? Math.round(args.timeSec * fps)
              : 0;
        const previewWidth = typeof args.previewWidth === 'number' ? args.previewWidth : 640;

        const { width, height, rgba, evaluated } = renderHeadlessPreviewRgba(
          project,
          frameIdx,
          previewWidth
        );
        const png = encodeRgbaToPng(width, height, rgba);
        const evalMeta = evaluateSceneFrame(project, frameIdx);

        return {
          content: [
            {
              type: 'image',
              data: png.toString('base64'),
              mimeType: 'image/png',
            },
            {
              type: 'text',
              text: JSON.stringify(
                {
                  frameIndex: evaluated.frameIndex,
                  timeSec: evaluated.timeSec,
                  contentHash: evalMeta.contentHash,
                  activeLayers: evaluated.layers.map((l) => l.id),
                },
                null,
                2
              ),
            },
          ],
        };
      }

      case 'kineta_render_contact_sheet': {
        const validation = validateKinetaProject(args.scene);
        if (!validation.valid) {
          return {
            content: [{ type: 'text', text: JSON.stringify(validation, null, 2) }],
            isError: true,
          };
        }

        const project = args.scene as KinetaProject;
        const cols = Math.max(1, Math.min(8, Number(args.cols ?? 4)));
        const rows = Math.max(1, Math.min(6, Number(args.rows ?? 2)));
        const tileWidth = Math.max(128, Math.min(960, Number(args.tileWidth ?? 480)));
        const maxSlots = cols * rows;
        const fps = Math.max(1, project.canvas.fps);
        const totalFrames = getTotalFrameCount(project);
        const durationSec = Math.max(0.01, project.canvas.durationSeconds);

        const requestedTimestamps = Array.isArray(args.timestampsSec)
          ? (args.timestampsSec as unknown[])
              .map((v) => Number(v))
              .filter((v) => Number.isFinite(v))
              .map((v) => Math.max(0, Math.min(durationSec, v)))
              .slice(0, maxSlots)
          : [];

        const timestampsSec =
          requestedTimestamps.length > 0
            ? requestedTimestamps
            : Array.from({ length: maxSlots }, (_, i) =>
                maxSlots === 1 ? 0 : Number(((i / (maxSlots - 1)) * durationSec * 0.96).toFixed(3))
              );

        const pad = 8;
        const aspect = project.canvas.height / Math.max(1, project.canvas.width);
        const tileW = Math.max(64, Math.min(1920, tileWidth));
        const tileH = Math.max(64, Math.round(tileW * aspect));
        const sheetW = cols * tileW + (cols + 1) * pad;
        const sheetH = rows * tileH + (rows + 1) * pad;
        const sheetRgba = new Uint8Array(sheetW * sheetH * 4);

        for (let i = 0; i < sheetW * sheetH; i++) {
          const idx = i * 4;
          sheetRgba[idx] = 18;
          sheetRgba[idx + 1] = 18;
          sheetRgba[idx + 2] = 20;
          sheetRgba[idx + 3] = 255;
        }

        const frameIndices: number[] = [];
        const contentHashes: string[] = [];

        for (let idx = 0; idx < timestampsSec.length; idx++) {
          const t = timestampsSec[idx];
          const frameIdx = Math.max(0, Math.min(totalFrames - 1, Math.round(t * fps)));
          frameIndices.push(frameIdx);

          const tile = renderHeadlessPreviewRgba(project, frameIdx, tileW);
          contentHashes.push(evaluateSceneFrame(project, frameIdx).contentHash);

          const col = idx % cols;
          const row = Math.floor(idx / cols);
          const ox = pad + col * (tileW + pad);
          const oy = pad + row * (tileH + pad);

          const copyW = Math.min(tileW, tile.width);
          const copyH = Math.min(tileH, tile.height);
          for (let y = 0; y < copyH; y++) {
            const srcStart = y * tile.width * 4;
            const dstStart = ((oy + y) * sheetW + ox) * 4;
            sheetRgba.set(tile.rgba.subarray(srcStart, srcStart + copyW * 4), dstStart);
          }

          drawRectBorder(sheetRgba, sheetW, sheetH, ox, oy, tileW, tileH, [56, 62, 74, 255]);
          const badgeText = `t=${t.toFixed(2)}s f${frameIdx}`;
          const badgeW = Math.min(tileW - 12, badgeText.length * 10 + 14);
          fillRectRgba(sheetRgba, sheetW, sheetH, ox + 6, oy + 6, badgeW, 20, [18, 18, 20, 215]);
          drawBitmapText(
            sheetRgba,
            sheetW,
            sheetH,
            badgeText,
            ox + 12,
            oy + 16,
            10,
            [245, 245, 240, 255],
            'left'
          );
        }

        const png = encodeRgbaToPng(sheetW, sheetH, sheetRgba);
        return {
          content: [
            {
              type: 'image',
              data: png.toString('base64'),
              mimeType: 'image/png',
            },
            {
              type: 'text',
              text: JSON.stringify(
                {
                  width: sheetW,
                  height: sheetH,
                  cols,
                  rows,
                  timestampsSec,
                  frameIndices,
                  contentHashes,
                },
                null,
                2
              ),
            },
          ],
        };
      }

      case 'kineta_probe_audio': {
        const rawAudioPath = String(args.audioPath ?? '');
        if (!rawAudioPath) {
          return {
            content: [{ type: 'text', text: JSON.stringify({ ok: false, error: 'audioPath is required.' }) }],
            isError: true,
          };
        }
        const resolved = resolveProjectPath(rawAudioPath, REPO_ROOT);
        if (!fs.existsSync(resolved) || !fs.statSync(resolved).isFile()) {
          return {
            content: [
              {
                type: 'text',
                text: JSON.stringify({ ok: false, error: `Audio file not found: ${resolved}` }),
              },
            ],
            isError: true,
          };
        }

        const silenceNoiseDb = Number.isFinite(Number(args.silenceNoiseDb))
          ? Number(args.silenceNoiseDb)
          : -32;
        const minSilenceSec = Math.max(
          0.05,
          Number.isFinite(Number(args.minSilenceSec)) ? Number(args.minSilenceSec) : 0.4
        );

        try {
          const { stdout: probeOut } = await execFileAsync(
            'ffprobe',
            ['-v', 'error', '-print_format', 'json', '-show_format', '-show_streams', resolved],
            { cwd: REPO_ROOT }
          );
          const probeJson = JSON.parse(probeOut) as {
            format?: { duration?: string; bit_rate?: string };
            streams?: Array<{
              codec_type?: string;
              codec_name?: string;
              sample_rate?: string;
              channels?: number;
            }>;
          };
          const audioStream = (probeJson.streams ?? []).find((s) => s.codec_type === 'audio');
          const durationSec = Number(probeJson.format?.duration ?? 0);

          const { stderr: filterErr } = await execFileAsync(
            'ffmpeg',
            [
              '-hide_banner',
              '-nostats',
              '-i',
              resolved,
              '-af',
              `volumedetect,silencedetect=noise=${silenceNoiseDb}dB:d=${minSilenceSec}`,
              '-f',
              'null',
              '-',
            ],
            { cwd: REPO_ROOT }
          );

          const meanMatch = filterErr.match(/mean_volume:\s*([-+]?\d+(?:\.\d+)?)\s*dB/);
          const maxMatch = filterErr.match(/max_volume:\s*([-+]?\d+(?:\.\d+)?)\s*dB/);

          const silences: Array<{ startSec: number; endSec: number; durationSec: number }> = [];
          let pendingStart: number | null = null;
          for (const line of filterErr.split(/\r?\n/)) {
            const startMatch = line.match(/silence_start:\s*([-+]?\d+(?:\.\d+)?)/);
            if (startMatch) {
              pendingStart = Number(startMatch[1]);
              continue;
            }
            const endMatch = line.match(
              /silence_end:\s*([-+]?\d+(?:\.\d+)?)\s*\|\s*silence_duration:\s*([-+]?\d+(?:\.\d+)?)/
            );
            if (endMatch) {
              const endSec = Number(endMatch[1]);
              const dur = Number(endMatch[2]);
              const startSec = pendingStart ?? Math.max(0, endSec - dur);
              silences.push({ startSec, endSec, durationSec: dur });
              pendingStart = null;
            }
          }
          if (pendingStart !== null && durationSec > pendingStart) {
            silences.push({
              startSec: pendingStart,
              endSec: durationSec,
              durationSec: Number((durationSec - pendingStart).toFixed(3)),
            });
          }

          return {
            content: [
              {
                type: 'text',
                text: JSON.stringify(
                  {
                    ok: true,
                    audioPath: resolved,
                    codec: audioStream?.codec_name ?? null,
                    durationSec,
                    sampleRate: audioStream?.sample_rate ? Number(audioStream.sample_rate) : null,
                    channels: audioStream?.channels ?? null,
                    meanVolumeDb: meanMatch ? Number(meanMatch[1]) : null,
                    maxVolumeDb: maxMatch ? Number(maxMatch[1]) : null,
                    silences,
                  },
                  null,
                  2
                ),
              },
            ],
          };
        } catch (err) {
          return {
            content: [
              {
                type: 'text',
                text: JSON.stringify({
                  ok: false,
                  error: err instanceof Error ? err.message : 'Audio probe failed',
                }),
              },
            ],
            isError: true,
          };
        }
      }

      case 'kineta_render_video': {
        const scenePath = String(args.scenePath ?? 'examples/showcase.kineta.json');
        const outputPath = String(args.outputPath ?? 'output.mp4');
        const backend = String(args.backend ?? 'auto');
        const preset = args.preset === 'low-mem' ? 'low-mem' : 'standard';
        const maxMemoryMb = Number(args.maxMemoryMb ?? 512);
        const binPath = path.resolve(REPO_ROOT, 'target/release/kineta');

        const hasBin = fs.existsSync(binPath);
        const hasCargo = hasBin ? false : await isBinaryOnPath('cargo', ['--version']);

        if (hasBin || hasCargo) {
          const cmd = hasBin ? binPath : 'cargo';
          const cmdArgs = hasBin
            ? [
                'render',
                scenePath,
                '-o',
                outputPath,
                '--backend',
                backend,
                '--preset',
                preset,
                '--max-memory-mb',
                String(maxMemoryMb),
                '--json',
              ]
            : [
                'run',
                '--release',
                '--manifest-path',
                'crates/kineta-core/Cargo.toml',
                '--',
                'render',
                scenePath,
                '-o',
                outputPath,
                '--backend',
                backend,
                '--preset',
                preset,
                '--max-memory-mb',
                String(maxMemoryMb),
                '--json',
              ];

          try {
            const { stdout } = await execFileAsync(cmd, cmdArgs, { cwd: REPO_ROOT });
            return { content: [{ type: 'text', text: stdout.trim() }] };
          } catch (err) {
            return {
              content: [
                {
                  type: 'text',
                  text: JSON.stringify({
                    ok: false,
                    error: err instanceof Error ? err.message : 'CLI render failed',
                  }),
                },
              ],
              isError: true,
            };
          }
        }

        // Pure Node/TS deterministic fallback via headless rasterizer + FFmpeg stdin pipe
        const absScene = resolveProjectPath(scenePath, REPO_ROOT);
        if (!fs.existsSync(absScene)) {
          return {
            content: [
              {
                type: 'text',
                text: JSON.stringify({ ok: false, error: `Scene file not found: ${absScene}` }),
              },
            ],
            isError: true,
          };
        }

        try {
          const parsed = JSON.parse(fs.readFileSync(absScene, 'utf-8')) as unknown;
          const validation = validateKinetaProject(parsed);
          if (!validation.valid) {
            return {
              content: [
                {
                  type: 'text',
                  text: JSON.stringify({ ok: false, validation }, null, 2),
                },
              ],
              isError: true,
            };
          }
          const summary = await renderVideoNodeFfmpeg(
            parsed as KinetaProject,
            path.dirname(absScene),
            outputPath,
            preset
          );
          return {
            content: [{ type: 'text', text: JSON.stringify(summary, null, 2) }],
          };
        } catch (err) {
          return {
            content: [
              {
                type: 'text',
                text: JSON.stringify({
                  ok: false,
                  error: err instanceof Error ? err.message : 'Node fallback render failed',
                }),
              },
            ],
            isError: true,
          };
        }
      }

      case 'kineta_list_templates': {
        const examplesDir = path.resolve(REPO_ROOT, 'examples');
        const files = fs.existsSync(examplesDir)
          ? fs.readdirSync(examplesDir).filter((f) => f.endsWith('.kineta.json'))
          : [];
        return {
          content: [{ type: 'text', text: JSON.stringify({ templates: files }, null, 2) }],
        };
      }

      case 'kineta_cache_inspect': {
        const cacheDir = path.resolve(REPO_ROOT, String(args.cacheDir ?? '.kineta-cache'));
        if (!fs.existsSync(cacheDir)) {
          return {
            content: [
              { type: 'text', text: JSON.stringify({ entries: 0, totalBytes: 0, exists: false }) },
            ],
          };
        }
        const entries = fs.readdirSync(cacheDir);
        let totalBytes = 0;
        for (const f of entries) {
          const full = path.join(cacheDir, f);
          const stat = fs.statSync(full);
          if (stat.isFile()) {
            totalBytes += stat.size;
            if (args.clean) fs.unlinkSync(full);
          }
        }
        return {
          content: [
            {
              type: 'text',
              text: JSON.stringify({
                cacheDir,
                entries: args.clean ? 0 : entries.length,
                cleaned: Boolean(args.clean),
                totalBytes: args.clean ? 0 : totalBytes,
              }),
            },
          ],
        };
      }

      default:
        return {
          content: [{ type: 'text', text: `Unknown tool: ${name}` }],
          isError: true,
        };
    }
  }

  private errorResponse(
    id: string | number | null,
    code: number,
    message: string
  ): Record<string, unknown> {
    return {
      jsonrpc: '2.0',
      id,
      error: { code, message },
    };
  }
}

export function startStdioMcp(): void {
  const server = new KinetaMcpServer();
  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  rl.on('line', async (line) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    try {
      const req = JSON.parse(trimmed) as JsonRpcRequest;
      const resp = await server.handleRequest(req);
      if (resp) {
        process.stdout.write(`${JSON.stringify(resp)}\n`);
      }
    } catch (err) {
      process.stdout.write(
        `${JSON.stringify({
          jsonrpc: '2.0',
          id: null,
          error: { code: -32700, message: err instanceof Error ? err.message : 'Parse error' },
        })}\n`
      );
    }
  });
}

export function startHttpMcp(port = 4177): http.Server {
  const server = new KinetaMcpServer();
  const srv = http.createServer((req, res) => {
    if (req.method !== 'POST' || req.url !== '/mcp') {
      res.writeHead(404);
      res.end('Not Found');
      return;
    }
    const chunks: Buffer[] = [];
    req.on('data', (c: Buffer) => chunks.push(c));
    req.on('end', async () => {
      try {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf-8')) as JsonRpcRequest;
        const resp = await server.handleRequest(body);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify(resp ?? { ok: true }));
      } catch (err) {
        res.writeHead(400, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            jsonrpc: '2.0',
            id: null,
            error: { code: -32700, message: err instanceof Error ? err.message : 'Invalid JSON' },
          })
        );
      }
    });
  });
  srv.listen(port, '127.0.0.1');
  return srv;
}
