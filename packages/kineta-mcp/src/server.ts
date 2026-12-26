import { execFile, spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import { Worker } from 'node:worker_threads';
import { type BakedPhysicsTimeline, bakePhysicsTimeline } from '@kineta/physics';
import { mat4LookAt, mat4Multiply, mat4Perspective, projectWorldPoint } from '@kineta/render';
import {
  type AudioFrameFeatures,
  type AudioMasterPreset,
  type CharacterRigLayer,
  type EvaluatedLayer,
  evaluateSceneFrame,
  getTotalFrameCount,
  type KinetaProject,
  type Layer25D,
  type Layer2D,
  type RenderPassMode,
  validateKinetaProject,
} from '@kineta/schema';
import { drawBitmapText, type Rgba } from './bitmapFont';
import {
  collectAssetFingerprints,
  computeFrameCacheHash,
  computeProjectCacheId,
  FrameCache,
} from './frameCache';
import { createRenderContext, renderHeadlessPreviewRgba } from './headlessRenderer';
import { encodeRgbaToPng } from './png';
import type { RenderWorkerInitData, RenderWorkerRequest, RenderWorkerResponse } from './renderWorker';
import { measureTtfTextWidth, wrapTextLines } from './ttfFont';

const execFileAsync = promisify(execFile);
const __filenameServer = fileURLToPath(import.meta.url);
const __dirnameServer = path.dirname(__filenameServer);

export interface JsonPatchOp {
  op: 'add' | 'replace' | 'remove';
  path: string;
  value?: unknown;
}

function unescapeJsonPointerSegment(seg: string): string {
  return seg.replace(/~1/g, '/').replace(/~0/g, '~');
}

export function applyJsonPatchOps(doc: unknown, ops: JsonPatchOp[]): unknown {
  let root: unknown = structuredClone(doc);
  for (let i = 0; i < ops.length; i++) {
    const op = ops[i];
    if (!op || typeof op.path !== 'string') {
      throw new Error(`Invalid JSON patch operation at index ${i}: missing path.`);
    }
    if (op.path === '') {
      if (op.op === 'remove') {
        throw new Error(`Cannot remove root document at index ${i}.`);
      }
      root = structuredClone(op.value);
      continue;
    }
    if (!op.path.startsWith('/')) {
      throw new Error(`Invalid JSON pointer '${op.path}' at index ${i}: must start with '/'.`);
    }
    const rawSegs = op.path.slice(1).split('/').map(unescapeJsonPointerSegment);
    let curr: unknown = root;
    for (let s = 0; s < rawSegs.length - 1; s++) {
      const seg = rawSegs[s];
      if (Array.isArray(curr)) {
        const idx = Number(seg);
        if (!Number.isInteger(idx) || idx < 0 || idx >= curr.length) {
          throw new Error(`Array index out of range '${seg}' in path '${op.path}'.`);
        }
        curr = curr[idx];
      } else if (curr && typeof curr === 'object') {
        const rec = curr as Record<string, unknown>;
        if (!(seg in rec)) {
          throw new Error(`Missing key '${seg}' in path '${op.path}'.`);
        }
        curr = rec[seg];
      } else {
        throw new Error(`Cannot traverse non-container at '${seg}' in path '${op.path}'.`);
      }
    }

    const leaf = rawSegs[rawSegs.length - 1];
    if (Array.isArray(curr)) {
      if (op.op === 'add') {
        const cloned = structuredClone(op.value);
        if (leaf === '-') {
          curr.push(cloned);
        } else {
          const idx = Number(leaf);
          if (!Number.isInteger(idx) || idx < 0 || idx > curr.length) {
            throw new Error(`Invalid array add index '${leaf}' in path '${op.path}'.`);
          }
          curr.splice(idx, 0, cloned);
        }
      } else if (op.op === 'replace') {
        const idx = Number(leaf);
        if (!Number.isInteger(idx) || idx < 0 || idx >= curr.length) {
          throw new Error(`Invalid array replace index '${leaf}' in path '${op.path}'.`);
        }
        curr[idx] = structuredClone(op.value);
      } else if (op.op === 'remove') {
        const idx = Number(leaf);
        if (!Number.isInteger(idx) || idx < 0 || idx >= curr.length) {
          throw new Error(`Invalid array remove index '${leaf}' in path '${op.path}'.`);
        }
        curr.splice(idx, 1);
      } else {
        throw new Error(`Unsupported JSON patch op '${String((op as { op: unknown }).op)}'.`);
      }
    } else if (curr && typeof curr === 'object') {
      const rec = curr as Record<string, unknown>;
      if (op.op === 'add' || op.op === 'replace') {
        if (op.op === 'replace' && !(leaf in rec)) {
          throw new Error(`Cannot replace missing key '${leaf}' in path '${op.path}'.`);
        }
        rec[leaf] = structuredClone(op.value);
      } else if (op.op === 'remove') {
        if (!(leaf in rec)) {
          throw new Error(`Cannot remove missing key '${leaf}' in path '${op.path}'.`);
        }
        delete rec[leaf];
      } else {
        throw new Error(`Unsupported JSON patch op '${String((op as { op: unknown }).op)}'.`);
      }
    } else {
      throw new Error(`Target parent in path '${op.path}' is not an object or array.`);
    }
  }
  return root;
}

const VALID_RENDER_PASSES: ReadonlySet<RenderPassMode> = new Set([
  'beauty',
  'depth',
  'normal',
  'wireframe',
  'silhouette',
]);

function normalizeRenderPass(raw: unknown): RenderPassMode {
  return typeof raw === 'string' && VALID_RENDER_PASSES.has(raw as RenderPassMode)
    ? (raw as RenderPassMode)
    : 'beauty';
}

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
  id: string;
  path: string;
  startSec: number;
  volume: number;
  fadeInSec?: number;
  fadeOutSec?: number;
  trimStartSec?: number;
  trimEndSec?: number;
  duckUnderTrackId?: string;
  duckDb?: number;
  reverb?: number;
  masterPreset?: AudioMasterPreset;
}

export interface AnalyzedAudioResult {
  ok: true;
  audioPath: string;
  durationSec: number;
  fps: number;
  bpm: number;
  overallRms: number;
  overallPeak: number;
  rmsByFrame: number[];
  zcrByFrame: number[];
  peakByFrame: number[];
  beatTimesSeconds: number[];
  onsetTimesSeconds: number[];
  frames: Array<{
    frameIndex: number;
    timeSec: number;
    rms: number;
    zcr: number;
    lowBand: number;
    midBand: number;
    highBand: number;
    mouthOpen: number;
  }>;
}

export interface LayoutLintIssue {
  severity: 'error' | 'warning';
  code:
    | 'TEXT_OVERFLOW'
    | 'SAFE_MARGIN_CLIP'
    | 'CAPTION_HEAD_COLLISION'
    | 'FACE_OCCLUSION'
    | 'LOW_CONTRAST'
    | 'SILENT_AUDIO'
    | 'CLIPPED_AUDIO';
  layerId: string;
  timeSec: number;
  message: string;
}

export interface LayoutLintReport {
  ok: boolean;
  checkedTimestampsSec: number[];
  elapsedMs: number;
  issues: LayoutLintIssue[];
}

export interface HardwareEncoderProbeResult {
  codec: string;
  isHardware: boolean;
  probeTested: string[];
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
        id: trk.id,
        path: found,
        startSec: Math.max(0, trk.startSec ?? 0),
        volume: Math.max(0, Math.min(2, trk.volume ?? 1)),
        fadeInSec: trk.fadeInSec,
        fadeOutSec: trk.fadeOutSec,
        trimStartSec: trk.trimStartSec,
        trimEndSec: trk.trimEndSec,
        duckUnderTrackId: trk.duckUnderTrackId,
        duckDb: trk.duckDb,
        reverb: trk.reverb,
        masterPreset: trk.masterPreset,
      });
    }
  }
  return out;
}

function buildTrackFilterOps(trk: ResolvedAudioTrack, projectDurationSec: number): string {
  const ops: string[] = [];

  const trimStart = typeof trk.trimStartSec === 'number' ? Math.max(0, trk.trimStartSec) : undefined;
  const trimEnd = typeof trk.trimEndSec === 'number' ? Math.max(0, trk.trimEndSec) : undefined;
  if (trimStart !== undefined || trimEnd !== undefined) {
    const parts: string[] = [];
    if (trimStart !== undefined) parts.push(`start=${trimStart.toFixed(3)}`);
    if (trimEnd !== undefined) {
      const safeEnd = Math.max((trimStart ?? 0) + 0.01, trimEnd);
      parts.push(`end=${safeEnd.toFixed(3)}`);
    }
    ops.push(`atrim=${parts.join(':')}`);
    ops.push('asetpts=PTS-STARTPTS');
  }

  if (typeof trk.fadeInSec === 'number' && trk.fadeInSec > 0.005) {
    ops.push(`afade=t=in:st=0:d=${Math.max(0.01, trk.fadeInSec).toFixed(3)}`);
  }

  if (typeof trk.fadeOutSec === 'number' && trk.fadeOutSec > 0.005) {
    const d = Math.max(0.01, trk.fadeOutSec);
    const clipLen =
      trimStart !== undefined && trimEnd !== undefined
        ? Math.max(d, trimEnd - trimStart)
        : trimEnd !== undefined
          ? Math.max(d, trimEnd)
          : Math.max(d, projectDurationSec - Math.max(0, trk.startSec));
    const st = Math.max(0, clipLen - d);
    ops.push(`afade=t=out:st=${st.toFixed(3)}:d=${d.toFixed(3)}`);
  }

  if (typeof trk.reverb === 'number' && trk.reverb > 0.01) {
    const decay = Math.max(0.05, Math.min(0.7, trk.reverb * 0.65));
    ops.push(`aecho=0.80:0.88:60:${decay.toFixed(3)}`);
  }

  const delayMs = Math.round(Math.max(0, trk.startSec) * 1000);
  if (delayMs > 0) {
    ops.push(`adelay=${delayMs}|${delayMs}`);
  }

  const vol = Math.max(0, Math.min(2, trk.volume));
  ops.push(`volume=${vol.toFixed(3)}`);
  ops.push(`apad=whole_dur=${Math.max(0.1, projectDurationSec).toFixed(3)},atrim=0:${Math.max(0.1, projectDurationSec).toFixed(3)}`);
  ops.push('aformat=sample_rates=48000:sample_fmts=fltp:channel_layouts=stereo');
  return ops.join(',');
}

async function isBinaryOnPath(binary: string, args: string[] = ['--version']): Promise<boolean> {
  try {
    await execFileAsync(binary, args, { cwd: REPO_ROOT });
    return true;
  } catch {
    return false;
  }
}

let cachedHwEncoderPromise: Promise<HardwareEncoderProbeResult> | null = null;

export async function probeAvailableHardwareEncoder(): Promise<HardwareEncoderProbeResult> {
  if (cachedHwEncoderPromise) return cachedHwEncoderPromise;
  cachedHwEncoderPromise = (async () => {
    const candidates = ['h264_nvenc', 'h264_videotoolbox', 'h264_vaapi'];
    for (const codec of candidates) {
      try {
        await execFileAsync(
          'ffmpeg',
          [
            '-hide_banner',
            '-loglevel',
            'error',
            '-f',
            'lavfi',
            '-i',
            'color=c=black:s=64x64:d=0.04',
            '-frames:v',
            '1',
            '-c:v',
            codec,
            '-f',
            'null',
            '-',
          ],
          { cwd: REPO_ROOT, timeout: 4000 }
        );
        return { codec, isHardware: true, probeTested: candidates };
      } catch {
        // Hardware encoder unavailable on host; continue probe chain
      }
    }
    return { codec: 'libx264', isHardware: false, probeTested: candidates };
  })();
  return cachedHwEncoderPromise;
}

function buildAudioMasterFilter(preset: AudioMasterPreset | undefined): string {
  switch (preset) {
    case 'shorts-punchy':
      return 'highpass=f=85,equalizer=f=120:t=q:w=1.1:g=2.5,equalizer=f=3200:t=q:w=1.4:g=2.0,acompressor=threshold=-16dB:ratio=3.5:attack=10:release=140,loudnorm=I=-14:TP=-1.0:LRA=8';
    case 'podcast-clean':
      return 'highpass=f=90,equalizer=f=220:t=q:w=1.2:g=-2.0,equalizer=f=4500:t=q:w=1.3:g=2.5,acompressor=threshold=-18dB:ratio=3.0:attack=8:release=160,loudnorm=I=-14:TP=-1.0:LRA=8';
    case 'cinema-warm':
      return 'highpass=f=45,equalizer=f=140:t=q:w=0.9:g=1.8,equalizer=f=9000:t=q:w=1.0:g=-1.2,acompressor=threshold=-20dB:ratio=2.2:attack=20:release=250,loudnorm=I=-14:TP=-1.0:LRA=8';
    default:
      return 'loudnorm=I=-14:TP=-1.0:LRA=8';
  }
}

export async function analyzeAudioFileDeterministic(
  audioPath: string,
  targetFps = 30
): Promise<AnalyzedAudioResult> {
  const analysisSampleRate = 22050;
  const fps = Math.max(1, Math.min(120, Math.round(targetFps)));

  const pcmBytes = await new Promise<Buffer>((resolve, reject) => {
    const child = spawn(
      'ffmpeg',
      [
        '-hide_banner',
        '-nostats',
        '-i',
        audioPath,
        '-vn',
        '-ac',
        '1',
        '-ar',
        String(analysisSampleRate),
        '-f',
        'f32le',
        'pipe:1',
      ],
      { cwd: REPO_ROOT, shell: false, stdio: ['ignore', 'pipe', 'ignore'] }
    );
    const chunks: Buffer[] = [];
    let totalBytes = 0;
    const maxBytes = analysisSampleRate * 4 * 180;
    child.stdout.on('data', (chunk: Buffer) => {
      if (totalBytes < maxBytes) {
        const take = Math.min(chunk.length, maxBytes - totalBytes);
        chunks.push(take === chunk.length ? chunk : chunk.subarray(0, take));
        totalBytes += take;
      }
    });
    child.on('error', reject);
    child.on('close', (code) => {
      if (code === 0) resolve(Buffer.concat(chunks));
      else reject(new Error(`ffmpeg PCM decode exited with code ${code ?? -1}`));
    });
  });

  const totalSamples = Math.floor(pcmBytes.length / 4);
  const durationSec = Number((totalSamples / analysisSampleRate).toFixed(4));
  const samplesPerFrame = Math.max(1, Math.round(analysisSampleRate / fps));
  const alphaLow = 1 - Math.exp((-2 * Math.PI * 300) / analysisSampleRate);
  const alphaMid = 1 - Math.exp((-2 * Math.PI * 2500) / analysisSampleRate);

  const frames: AnalyzedAudioResult['frames'] = [];
  const rmsByFrame: number[] = [];
  const zcrByFrame: number[] = [];
  const peakByFrame: number[] = [];
  const beatTimesSeconds: number[] = [];
  const onsetTimesSeconds: number[] = [];

  let lpLow = 0;
  let lpMid = 0;
  let prevEnergy = 0;
  let fluxAvg = 0;
  let lastBeatSec = -1;
  let lastOnsetSec = -1;
  let totalSumSq = 0;
  let overallPeak = 0;

  for (let f = 0; f * samplesPerFrame < totalSamples; f++) {
    const startSample = f * samplesPerFrame;
    const endSample = Math.min(totalSamples, startSample + samplesPerFrame);
    const count = Math.max(1, endSample - startSample);
    let sumSq = 0;
    let sumLowSq = 0;
    let sumMidSq = 0;
    let sumHighSq = 0;
    let framePeak = 0;
    let zeroCrossings = 0;
    let prevX = startSample > 0 ? pcmBytes.readFloatLE((startSample - 1) * 4) : 0;

    for (let s = startSample; s < endSample; s++) {
      const x = pcmBytes.readFloatLE(s * 4);
      const ax = Math.abs(x);
      if (ax > framePeak) framePeak = ax;
      if (ax > overallPeak) overallPeak = ax;
      if ((x >= 0 && prevX < 0) || (x < 0 && prevX >= 0)) {
        zeroCrossings++;
      }
      prevX = x;

      lpLow += alphaLow * (x - lpLow);
      lpMid += alphaMid * (x - lpMid);
      const mid = lpMid - lpLow;
      const high = x - lpMid;
      sumSq += x * x;
      sumLowSq += lpLow * lpLow;
      sumMidSq += mid * mid;
      sumHighSq += high * high;
    }

    totalSumSq += sumSq;
    const rms = Math.sqrt(sumSq / count);
    const zcr = Math.min(1, zeroCrossings / count);
    const lowBand = Math.sqrt(sumLowSq / count);
    const midBand = Math.sqrt(sumMidSq / count);
    const highBand = Math.sqrt(sumHighSq / count);
    const mouthOpen = Math.min(1, rms * 3.5);
    const timeSec = Number((f / fps).toFixed(4));

    rmsByFrame.push(Number(rms.toFixed(5)));
    zcrByFrame.push(Number(zcr.toFixed(5)));
    peakByFrame.push(Number(framePeak.toFixed(5)));
    frames.push({
      frameIndex: f,
      timeSec,
      rms: Number(rms.toFixed(5)),
      zcr: Number(zcr.toFixed(5)),
      lowBand: Number(lowBand.toFixed(5)),
      midBand: Number(midBand.toFixed(5)),
      highBand: Number(highBand.toFixed(5)),
      mouthOpen: Number(mouthOpen.toFixed(4)),
    });

    const energy = lowBand * 0.65 + rms * 0.35;
    const flux = Math.max(0, energy - prevEnergy);
    fluxAvg = fluxAvg * 0.88 + flux * 0.12;
    if (flux > Math.max(0.025, fluxAvg * 1.75) && timeSec - lastOnsetSec >= 0.1) {
      onsetTimesSeconds.push(timeSec);
      lastOnsetSec = timeSec;
    }
    if (flux > Math.max(0.035, fluxAvg * 2.15) && timeSec - lastBeatSec >= 0.22) {
      beatTimesSeconds.push(timeSec);
      lastBeatSec = timeSec;
    }
    prevEnergy = energy;
  }

  // Deterministic BPM estimation from median beat interval
  let bpm = 120;
  if (beatTimesSeconds.length >= 2) {
    const intervals: number[] = [];
    for (let i = 1; i < beatTimesSeconds.length; i++) {
      const dt = beatTimesSeconds[i] - beatTimesSeconds[i - 1];
      if (dt >= 0.25 && dt <= 1.5) intervals.push(dt);
    }
    if (intervals.length > 0) {
      intervals.sort((a, b) => a - b);
      const medianDt = intervals[Math.floor(intervals.length / 2)];
      bpm = Math.max(60, Math.min(190, Math.round(60 / medianDt)));
    }
  }

  const overallRms = totalSamples > 0 ? Math.sqrt(totalSumSq / totalSamples) : 0;

  return {
    ok: true,
    audioPath,
    durationSec,
    fps,
    bpm,
    overallRms: Number(overallRms.toFixed(5)),
    overallPeak: Number(overallPeak.toFixed(5)),
    rmsByFrame,
    zcrByFrame,
    peakByFrame,
    beatTimesSeconds,
    onsetTimesSeconds,
    frames,
  };
}

function quickReadWavRmsAndPeak(filePath: string): { rms: number; peak: number } | null {
  try {
    const buf = fs.readFileSync(filePath);
    if (buf.length < 44) return null;
    if (buf.toString('ascii', 0, 4) !== 'RIFF' || buf.toString('ascii', 8, 12) !== 'WAVE') {
      return null;
    }
    let offset = 12;
    let bitsPerSample = 16;
    let audioFormat = 1;
    let dataOffset = -1;
    let dataSize = 0;

    while (offset + 8 <= buf.length) {
      const chunkId = buf.toString('ascii', offset, offset + 4);
      const chunkSize = buf.readUInt32LE(offset + 4);
      if (chunkId === 'fmt ' && chunkSize >= 16 && offset + 24 <= buf.length) {
        audioFormat = buf.readUInt16LE(offset + 8);
        bitsPerSample = buf.readUInt16LE(offset + 22);
      } else if (chunkId === 'data') {
        dataOffset = offset + 8;
        dataSize = Math.min(chunkSize, buf.length - dataOffset);
        break;
      }
      offset += 8 + chunkSize + (chunkSize % 2);
    }

    if (dataOffset < 0 || dataSize <= 0) return null;
    const stepBytes = bitsPerSample === 32 ? 4 : bitsPerSample === 16 ? 2 : 1;
    const maxSamples = Math.min(Math.floor(dataSize / stepBytes), 22050 * 20);
    const stride = Math.max(1, Math.floor(dataSize / stepBytes / Math.max(1, maxSamples)));
    let sumSq = 0;
    let peak = 0;
    let count = 0;

    for (let s = 0; s * stepBytes + stepBytes <= dataSize; s += stride) {
      const pos = dataOffset + s * stepBytes;
      let v = 0;
      if (bitsPerSample === 16) {
        v = buf.readInt16LE(pos) / 32768;
      } else if (bitsPerSample === 32 && audioFormat === 3) {
        v = buf.readFloatLE(pos);
      } else if (bitsPerSample === 32) {
        v = buf.readInt32LE(pos) / 2147483648;
      } else {
        v = (buf.readUInt8(pos) - 128) / 128;
      }
      const av = Math.abs(v);
      if (av > peak) peak = av;
      sumSq += v * v;
      count++;
    }

    return {
      rms: count > 0 ? Math.sqrt(sumSq / count) : 0,
      peak,
    };
  } catch {
    return null;
  }
}

function parseHexToSrgb01(hex: string | undefined): [number, number, number] {
  const clean = (hex ?? '#121214').replace('#', '');
  if (clean.length >= 6) {
    return [
      (parseInt(clean.slice(0, 2), 16) || 0) / 255,
      (parseInt(clean.slice(2, 4), 16) || 0) / 255,
      (parseInt(clean.slice(4, 6), 16) || 0) / 255,
    ];
  }
  return [0.07, 0.07, 0.08];
}

function relativeLuminance(rgb: [number, number, number]): number {
  const lin = (c: number): number => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
  return 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2]);
}

function wcagContrastRatio(fgHex: string, bgHex: string): number {
  const l1 = relativeLuminance(parseHexToSrgb01(fgHex));
  const l2 = relativeLuminance(parseHexToSrgb01(bgHex));
  const lighter = Math.max(l1, l2);
  const darker = Math.min(l1, l2);
  return (lighter + 0.05) / (darker + 0.05);
}

interface ProjectedBox2D {
  x: number;
  y: number;
  w: number;
  h: number;
}

function rectIntersectionArea(a: ProjectedBox2D, b: ProjectedBox2D): number {
  const ix0 = Math.max(a.x, b.x);
  const iy0 = Math.max(a.y, b.y);
  const ix1 = Math.min(a.x + a.w, b.x + b.w);
  const iy1 = Math.min(a.y + a.h, b.y + b.h);
  if (ix1 <= ix0 || iy1 <= iy0) return 0;
  return (ix1 - ix0) * (iy1 - iy0);
}

export function lintKinetaLayout(
  project: KinetaProject,
  baseDir = REPO_ROOT,
  sampleTimestampsSec?: number[]
): LayoutLintReport {
  const startNs = performance.now();
  const issues: LayoutLintIssue[] = [];
  const dedupe = new Set<string>();
  const pushIssue = (issue: LayoutLintIssue): void => {
    const key = `${issue.code}:${issue.layerId}`;
    if (dedupe.has(key)) return;
    dedupe.add(key);
    issues.push(issue);
  };

  const duration = Math.max(0.05, project.canvas.durationSeconds);
  const fps = Math.max(1, project.canvas.fps);
  const timestamps =
    sampleTimestampsSec && sampleTimestampsSec.length > 0
      ? sampleTimestampsSec.map((t) => Math.max(0, Math.min(duration, t)))
      : [0, duration * 0.25, duration * 0.5, duration * 0.75, Math.max(0, duration - 0.1)];

  const W = project.canvas.width;
  const H = project.canvas.height;
  const safeMarginX = W * 0.05;
  const safeMarginY = H * 0.05;
  const safeMaxW = W - safeMarginX * 2;
  const aspect = W / Math.max(1, H);
  const rawById = new Map(project.scenes.flatMap((s) => s.layers).map((l) => [l.id, l]));

  for (const tSec of timestamps) {
    const frameIndex = Math.max(0, Math.min(getTotalFrameCount(project) - 1, Math.round(tSec * fps)));
    const evFrame = evaluateSceneFrame(project, frameIndex);
    const view = mat4LookAt(evFrame.camera.position, evFrame.camera.target, [0, 1, 0]);
    const proj = mat4Perspective(evFrame.camera.fov, aspect, evFrame.camera.near, evFrame.camera.far);
    const viewProj = mat4Multiply(proj, view);

    const projectToScreen = (p: [number, number, number]): [number, number, number] => {
      const pt = projectWorldPoint(p, viewProj, W, H);
      return [pt.x, pt.y, pt.ndcZ];
    };

    const layerBounds = new Map<string, ProjectedBox2D>();
    const charHeadCircles: Array<{ layerId: string; cx: number; cy: number; r: number }> = [];

    for (let li = 0; li < evFrame.layers.length; li++) {
      const ev: EvaluatedLayer = evFrame.layers[li];
      const [sx, sy] = projectToScreen(ev.position);

      if (ev.kind === '2d') {
        const l2d = ev.layer as Layer2D;
        if (l2d.text && l2d.text.content.trim().length > 0) {
          const fsPx = Math.max(12, Math.round(l2d.text.fontSize * Math.abs(ev.scale[1])));
          const rawLayer = rawById.get(ev.id);
          const parentRaw = rawLayer?.parentId ? rawById.get(rawLayer.parentId) : undefined;
          const maxWidthAllowed =
            parentRaw && parentRaw.kind === '2.5d'
              ? Math.max(80, (parentRaw as Layer25D).width * 0.9)
              : safeMaxW;

          const explicitLines = l2d.text.content.split(/\r?\n/);
          let longestLineW = 0;
          for (const line of explicitLines) {
            longestLineW = Math.max(longestLineW, measureTtfTextWidth(line, fsPx));
          }
          const wrappedLines = wrapTextLines(l2d.text.content, fsPx, maxWidthAllowed);
          const lineHeight = Math.round(fsPx * (l2d.text.lineHeight ?? 1.25));
          const totalTextH = wrappedLines.length * lineHeight;
          const align = l2d.text.align ?? 'center';
          const boxW = Math.min(longestLineW, maxWidthAllowed);
          const boxX =
            align === 'center' ? sx - boxW * 0.5 : align === 'right' ? sx - boxW : sx;
          const boxY = sy - totalTextH * 0.5;
          layerBounds.set(ev.id, { x: boxX, y: boxY, w: boxW, h: totalTextH });

          if (longestLineW > maxWidthAllowed * 1.04) {
            pushIssue({
              severity: 'warning',
              code: 'TEXT_OVERFLOW',
              layerId: ev.id,
              timeSec: Number(tSec.toFixed(2)),
              message: `Text "${l2d.text.content.slice(0, 28)}" measures ${Math.round(longestLineW)}px wide, exceeding ${Math.round(maxWidthAllowed)}px container/safe width.`,
            });
          }

          if (
            boxX < safeMarginX * 0.5 ||
            boxX + longestLineW > W - safeMarginX * 0.5 ||
            boxY < safeMarginY * 0.5 ||
            boxY + totalTextH > H - safeMarginY * 0.5
          ) {
            pushIssue({
              severity: 'warning',
              code: 'SAFE_MARGIN_CLIP',
              layerId: ev.id,
              timeSec: Number(tSec.toFixed(2)),
              message: `2D text layer '${ev.id}' extends outside the 5% canvas safe margins.`,
            });
          }

          const bgHex =
            parentRaw && parentRaw.kind === '2.5d' && (parentRaw as Layer25D).glass?.tint
              ? (parentRaw as Layer25D).glass!.tint
              : evFrame.backgroundColor;
          const ratio = wcagContrastRatio(l2d.text.color, bgHex);
          if (ratio < 4.5) {
            pushIssue({
              severity: ratio < 3.0 ? 'error' : 'warning',
              code: 'LOW_CONTRAST',
              layerId: ev.id,
              timeSec: Number(tSec.toFixed(2)),
              message: `Low WCAG contrast ratio ${ratio.toFixed(2)}:1 between text '${l2d.text.color}' and background '${bgHex}' (recommended >= 4.5:1).`,
            });
          }
        } else if (l2d.vector) {
          const vw = (l2d.vector.width ?? (l2d.vector.radius ?? 60) * 2) * Math.abs(ev.scale[0]);
          const vh = (l2d.vector.height ?? (l2d.vector.radius ?? 60) * 2) * Math.abs(ev.scale[1]);
          layerBounds.set(ev.id, { x: sx - vw * 0.5, y: sy - vh * 0.5, w: vw, h: vh });
        }
      } else if (ev.kind === '2.5d') {
        const l25 = ev.layer as Layer25D;
        const cw = l25.width * Math.abs(ev.scale[0]);
        const ch = l25.height * Math.abs(ev.scale[1]);
        const cardBox = { x: sx - cw * 0.5, y: sy - ch * 0.5, w: cw, h: ch };
        layerBounds.set(ev.id, cardBox);

        if (
          cardBox.x < safeMarginX * 0.5 ||
          cardBox.x + cw > W - safeMarginX * 0.5 ||
          cardBox.y < safeMarginY * 0.5 ||
          cardBox.y + ch > H - safeMarginY * 0.5
        ) {
          pushIssue({
            severity: 'warning',
            code: 'SAFE_MARGIN_CLIP',
            layerId: ev.id,
            timeSec: Number(tSec.toFixed(2)),
            message: `2.5D panel '${ev.id}' extends past the 5% safe margins.`,
          });
        }

        const cardBg = l25.glass?.tint ?? evFrame.backgroundColor;
        if (l25.title) {
          const titleW = measureTtfTextWidth(l25.title, 20);
          if (titleW > cw * 0.92) {
            pushIssue({
              severity: 'warning',
              code: 'TEXT_OVERFLOW',
              layerId: ev.id,
              timeSec: Number(tSec.toFixed(2)),
              message: `2.5D card title "${l25.title.slice(0, 26)}" (${Math.round(titleW)}px) overflows card width (${Math.round(cw * 0.92)}px).`,
            });
          }
          const ratio = wcagContrastRatio('#F5F5F0', cardBg);
          if (ratio < 4.5 && (l25.glass?.opacity ?? 0.3) > 0.55) {
            pushIssue({
              severity: 'warning',
              code: 'LOW_CONTRAST',
              layerId: ev.id,
              timeSec: Number(tSec.toFixed(2)),
              message: `Card title contrast ${ratio.toFixed(2)}:1 against tint '${cardBg}' is below 4.5:1.`,
            });
          }
        }
      } else if (ev.kind === 'characterRig' || (ev.kind === '2.7d' && 'rig' in ev.layer && ev.layer.rig)) {
        const rigW = ((ev.layer as CharacterRigLayer).width ?? 220) * Math.abs(ev.scale[0]);
        const rigH = ((ev.layer as CharacterRigLayer).height ?? 320) * Math.abs(ev.scale[1]);
        const headOffset = ev.characterState?.headLocalOffset ?? [0, rigH * 0.28, 0];
        const headRadWorld = ev.characterState?.headRadius ?? rigW * 0.22;
        const headWorld: [number, number, number] = [
          ev.position[0] + headOffset[0],
          ev.position[1] + headOffset[1],
          ev.position[2] + headOffset[2],
        ];
        const [hx, hy] = projectToScreen(headWorld);
        const [hxEdge] = projectToScreen([headWorld[0] + headRadWorld, headWorld[1], headWorld[2]]);
        const headScreenR = Math.max(18, Math.abs(hxEdge - hx));
        charHeadCircles.push({ layerId: ev.id, cx: hx, cy: hy, r: headScreenR });
        layerBounds.set(ev.id, { x: sx - rigW * 0.5, y: sy - rigH * 0.5, w: rigW, h: rigH });
      }
    }

    // Face occlusion check: foreground layers drawn after the character covering >= 35% of head box
    for (const head of charHeadCircles) {
      const charIdx = evFrame.layers.findIndex((l) => l.id === head.layerId);
      const headBox: ProjectedBox2D = {
        x: head.cx - head.r,
        y: head.cy - head.r,
        w: head.r * 2,
        h: head.r * 2,
      };
      const headArea = Math.max(1, headBox.w * headBox.h);
      for (let fi = charIdx + 1; fi < evFrame.layers.length; fi++) {
        const fg = evFrame.layers[fi];
        if (fg.opacity < 0.2) continue;
        const fgBox = layerBounds.get(fg.id);
        if (!fgBox) continue;
        const overlapRatio = rectIntersectionArea(headBox, fgBox) / headArea;
        if (overlapRatio >= 0.35) {
          pushIssue({
            severity: 'error',
            code: 'FACE_OCCLUSION',
            layerId: head.layerId,
            timeSec: Number(tSec.toFixed(2)),
            message: `Foreground layer '${fg.id}' occludes ${Math.round(overlapRatio * 100)}% of character '${head.layerId}' head area.`,
          });
        }
      }
    }

    // Caption vs character head collision + caption contrast
    if (evFrame.activeCaption && evFrame.activeCaption.words.length > 0) {
      const cap = evFrame.activeCaption;
      const capText = cap.words.map((w) => w.word).join(' ');
      const capFs = Math.max(16, cap.fontSize);
      const capW = Math.min(W * 0.9, measureTtfTextWidth(capText, capFs) + 32);
      const capH = capFs * 1.65;
      const capCy = H * cap.positionY;
      const capBox: ProjectedBox2D = {
        x: W * 0.5 - capW * 0.5,
        y: capCy - capH * 0.5,
        w: capW,
        h: capH,
      };

      for (const head of charHeadCircles) {
        const headBox: ProjectedBox2D = {
          x: head.cx - head.r,
          y: head.cy - head.r,
          w: head.r * 2,
          h: head.r * 2,
        };
        if (rectIntersectionArea(capBox, headBox) > 0) {
          pushIssue({
            severity: 'error',
            code: 'CAPTION_HEAD_COLLISION',
            layerId: head.layerId,
            timeSec: Number(tSec.toFixed(2)),
            message: `Active caption band (y=${(cap.positionY * 100).toFixed(0)}%) overlaps character '${head.layerId}' head bounding circle.`,
          });
        }
      }

      const capBg = cap.style === 'editorial-box' || cap.style === 'subtitle-rail' ? '#121216' : evFrame.backgroundColor;
      const capRatio = wcagContrastRatio(cap.highlightColor, capBg);
      if (capRatio < 4.5) {
        pushIssue({
          severity: 'warning',
          code: 'LOW_CONTRAST',
          layerId: 'captions',
          timeSec: Number(tSec.toFixed(2)),
          message: `Caption highlight '${cap.highlightColor}' has contrast ${capRatio.toFixed(2)}:1 against '${capBg}' (< 4.5:1).`,
        });
      }
    }
  }

  // Audio RMS / clipping check (<2ms WAV scan)
  const audioTracks = [...(project.audioTracks ?? []), ...(project.audio ?? [])];
  for (const trk of audioTracks) {
    if (!trk.src) continue;
    const resolved = resolveProjectPath(trk.src, baseDir);
    if (!fs.existsSync(resolved) || !fs.statSync(resolved).isFile()) continue;
    if (resolved.toLowerCase().endsWith('.wav')) {
      const stats = quickReadWavRmsAndPeak(resolved);
      if (stats) {
        if (stats.rms < 0.002) {
          pushIssue({
            severity: 'warning',
            code: 'SILENT_AUDIO',
            layerId: trk.id,
            timeSec: trk.startSec ?? 0,
            message: `Audio track '${trk.id}' appears nearly silent (RMS=${stats.rms.toFixed(5)} < 0.002).`,
          });
        }
        if (stats.peak >= 0.99) {
          pushIssue({
            severity: 'warning',
            code: 'CLIPPED_AUDIO',
            layerId: trk.id,
            timeSec: trk.startSec ?? 0,
            message: `Audio track '${trk.id}' reaches peak=${stats.peak.toFixed(3)} (>= 0.99 clipping risk).`,
          });
        }
      }
    }
  }

  return {
    ok: !issues.some((i) => i.severity === 'error'),
    checkedTimestampsSec: timestamps.map((t) => Number(t.toFixed(3))),
    elapsedMs: Number((performance.now() - startNs).toFixed(2)),
    issues,
  };
}

export interface RenderVideoOptions {
  preset?: 'standard' | 'low-mem';
  proxyScale?: number;
  fpsOverride?: number;
  workers?: number;
  renderPass?: RenderPassMode;
  useCache?: boolean;
  cacheDir?: string;
}

export interface RenderVideoSummary {
  ok: true;
  engineUsed: 'node-parallel' | 'node-single';
  videoEncoder: string;
  isHardwareEncoder: boolean;
  workersUsed: number;
  cacheHits: number;
  cacheMisses: number;
  outputPath: string;
  totalFrames: number;
  durationSec: number;
  width: number;
  height: number;
  fps: number;
  audioTracksMuxed: number;
}

export async function renderVideoNodeFfmpeg(
  project: KinetaProject,
  sceneDir: string,
  outputPath: string,
  presetOrOpts: 'standard' | 'low-mem' | RenderVideoOptions = 'standard'
): Promise<RenderVideoSummary> {
  const opts: RenderVideoOptions =
    typeof presetOrOpts === 'string' ? { preset: presetOrOpts } : presetOrOpts;
  const preset = opts.preset === 'low-mem' ? 'low-mem' : 'standard';
  const proxyScale = Math.max(0.1, Math.min(1, opts.proxyScale ?? 1));
  const fps = Math.max(1, Math.min(120, Math.round(opts.fpsOverride ?? project.canvas.fps)));
  const renderPass = opts.renderPass ?? 'beauty';
  const effectiveProject: KinetaProject =
    fps === project.canvas.fps
      ? project
      : { ...project, canvas: { ...project.canvas, fps } };

  const absOut = resolveProjectPath(outputPath, REPO_ROOT);
  fs.mkdirSync(path.dirname(absOut), { recursive: true });

  const totalFrames = getTotalFrameCount(effectiveProject);
  const width = Math.max(64, Math.min(3840, Math.round((effectiveProject.canvas.width * proxyScale) / 2) * 2));
  const height = Math.max(64, Math.min(3840, Math.round((effectiveProject.canvas.height * proxyScale) / 2) * 2));

  const muxTracks = resolveProjectAudioTracks(effectiveProject, sceneDir);
  const hwProbe = await probeAvailableHardwareEncoder();

  // Pre-analyze audio tracks when character lipSync or audioRms bindings exist
  const needsAudioFeatures =
    effectiveProject.reactiveBindings?.some((b) => b.source === 'audioRms') ||
    effectiveProject.scenes.some((s) =>
      s.layers.some((l) => l.kind === 'characterRig' && Boolean((l as CharacterRigLayer).lipSyncTrackId))
    );
  const audioFeaturesByTrack: Record<string, AudioFrameFeatures> = {};
  if (needsAudioFeatures && muxTracks.length > 0) {
    for (const trk of muxTracks) {
      try {
        const analyzed = await analyzeAudioFileDeterministic(trk.path, fps);
        audioFeaturesByTrack[trk.id] = {
          rmsByFrame: analyzed.rmsByFrame,
          zcrByFrame: analyzed.zcrByFrame,
        };
      } catch {
        // Ignore decode failure on synthetic/missing test audio
      }
    }
  }

  // Pre-bake deterministic physics timeline once for lock-free O(1) worker lookup
  const bakedPhysics: BakedPhysicsTimeline | undefined = effectiveProject.physics?.enabled
    ? bakePhysicsTimeline(effectiveProject, totalFrames)
    : undefined;

  const useCache = opts.useCache ?? true;
  const cacheDir = useCache ? path.resolve(REPO_ROOT, opts.cacheDir ?? '.kineta-cache') : undefined;
  const projectCacheId = computeProjectCacheId(effectiveProject);
  const assetFingerprints = collectAssetFingerprints(effectiveProject, sceneDir);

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

  if (hwProbe.isHardware) {
    ffmpegArgs.push('-c:v', hwProbe.codec);
  } else {
    ffmpegArgs.push(
      '-c:v',
      'libx264',
      '-profile:v',
      'high',
      '-level',
      '4.1',
      '-preset',
      preset === 'low-mem' ? 'medium' : 'fast',
      '-crf',
      '18',
      '-g',
      String(fps * 2),
      '-keyint_min',
      String(fps),
      '-sc_threshold',
      '40',
      '-threads',
      '0'
    );
  }
  ffmpegArgs.push('-pix_fmt', 'yuv420p', '-movflags', '+faststart');

  if (muxTracks.length > 0) {
    const idToIdx = new Map<string, number>();
    muxTracks.forEach((trk, idx) => idToIdx.set(trk.id, idx));
    const scConsumers: number[][] = muxTracks.map(() => []);
    muxTracks.forEach((trk, idx) => {
      if (trk.duckUnderTrackId) {
        const scIdx = idToIdx.get(trk.duckUnderTrackId);
        if (scIdx !== undefined && scIdx !== idx) {
          scConsumers[scIdx].push(idx);
        }
      }
    });

    const filterParts: string[] = [];
    const mainLabels: string[] = new Array(muxTracks.length).fill('');
    const scLabelsForDucker = new Map<number, string>();

    for (let idx = 0; idx < muxTracks.length; idx++) {
      const trk = muxTracks[idx];
      const inputIdx = idx + 1;
      const ops = buildTrackFilterOps(trk, effectiveProject.canvas.durationSeconds);
      const consumers = scConsumers[idx];
      if (consumers.length === 0) {
        const lbl = `a${idx}_main`;
        filterParts.push(`[${inputIdx}:a]${ops}[${lbl}]`);
        mainLabels[idx] = lbl;
      } else {
        const splitCount = 1 + consumers.length;
        const mainLbl = `a${idx}_main`;
        let outPads = `[${mainLbl}]`;
        consumers.forEach((duckerIdx, ck) => {
          const scLbl = `a${idx}_sc${ck}`;
          outPads += `[${scLbl}]`;
          scLabelsForDucker.set(duckerIdx, scLbl);
        });
        filterParts.push(`[${inputIdx}:a]${ops},asplit=${splitCount}${outPads}`);
        mainLabels[idx] = mainLbl;
      }
    }

    const finalLabels: string[] = [];
    for (let idx = 0; idx < muxTracks.length; idx++) {
      const trk = muxTracks[idx];
      const scLbl = scLabelsForDucker.get(idx);
      if (scLbl) {
        const duckMag = Math.max(1, Math.min(36, Math.abs(trk.duckDb ?? -12)));
        const ratio = Math.max(2, Math.min(16, 1 + duckMag / 3));
        const finalLbl = `a${idx}_duck`;
        filterParts.push(
          `[${mainLabels[idx]}][${scLbl}]sidechaincompress=threshold=0.04:ratio=${ratio.toFixed(2)}:attack=20:release=250[${finalLbl}]`
        );
        finalLabels.push(`[${finalLbl}]`);
      } else {
        finalLabels.push(`[${mainLabels[idx]}]`);
      }
    }

    const activeMasterPreset: AudioMasterPreset =
      effectiveProject.audioMasterPreset ??
      muxTracks.find((t) => t.masterPreset && t.masterPreset !== 'none')?.masterPreset ??
      'none';
    const masterFilter = buildAudioMasterFilter(activeMasterPreset);

    if (finalLabels.length === 1) {
      filterParts.push(`${finalLabels[0]}${masterFilter}[aout]`);
    } else {
      filterParts.push(
        `${finalLabels.join('')}amix=inputs=${finalLabels.length}:duration=longest:dropout_transition=0,${masterFilter}[aout]`
      );
    }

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
      '192k'
    );
  }

  ffmpegArgs.push(absOut);

  const child = spawn('ffmpeg', ffmpegArgs, {
    cwd: REPO_ROOT,
    shell: false,
    stdio: ['pipe', 'ignore', 'pipe'],
  });

  child.stdin.on('error', () => {
    // Ignore EPIPE gracefully if ffmpeg closes input stream early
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

  const requestedWorkers = opts.workers ?? Math.max(1, os.cpus().length - 1);
  const workersCount = Math.max(1, Math.min(totalFrames, requestedWorkers));
  let cacheHits = 0;
  let cacheMisses = 0;

  if (workersCount === 1) {
    const ctx = createRenderContext(width, height);
    const frameCache = cacheDir ? new FrameCache(cacheDir) : null;
    const expectedBytes = width * height * 4;

    for (let f = 0; f < totalFrames; f++) {
      let rgbaOut: Uint8Array | null = null;
      if (frameCache) {
        const ev = evaluateSceneFrame(effectiveProject, f, {
          bakedPhysicsTimeline: bakedPhysics,
          audioFeaturesByTrack,
        });
        const frameHash = computeFrameCacheHash(ev, {
          renderPass,
          proxyScale,
          width,
          height,
          assetFingerprints,
        });
        const cached = frameCache.get(projectCacheId, frameHash, expectedBytes);
        if (cached) {
          rgbaOut = new Uint8Array(cached.buffer, cached.byteOffset, cached.byteLength);
          cacheHits++;
        } else {
          const rendered = renderHeadlessPreviewRgba(effectiveProject, f, width, renderPass, {
            ctx,
            baseDir: sceneDir,
            bakedPhysicsTimeline: bakedPhysics,
            audioFeaturesByTrack,
          });
          frameCache.put(
            projectCacheId,
            frameHash,
            new Uint8ClampedArray(rendered.rgba.buffer, rendered.rgba.byteOffset, rendered.rgba.byteLength)
          );
          rgbaOut = rendered.rgba;
          cacheMisses++;
        }
      } else {
        const rendered = renderHeadlessPreviewRgba(effectiveProject, f, width, renderPass, {
          ctx,
          baseDir: sceneDir,
          bakedPhysicsTimeline: bakedPhysics,
          audioFeaturesByTrack,
        });
        rgbaOut = rendered.rgba;
        cacheMisses++;
      }
      await writeChunk(rgbaOut);
    }
  } else {
    const ext = path.extname(__filenameServer) === '.js' ? '.js' : '.ts';
    const workerScript = path.resolve(__dirnameServer, `renderWorker${ext}`);
    const filteredExecArgv = process.execArgv.filter((arg, i, arr) => {
      if (arg === '-e' || arg === '--eval' || arg === '-p' || arg === '--print') return false;
      if (
        i > 0 &&
        (arr[i - 1] === '-e' ||
          arr[i - 1] === '--eval' ||
          arr[i - 1] === '-p' ||
          arr[i - 1] === '--print')
      ) {
        return false;
      }
      return true;
    });

    const initData: RenderWorkerInitData = {
      project: effectiveProject,
      renderWidth: width,
      renderHeight: height,
      proxyScale,
      renderPass,
      baseDir: sceneDir,
      projectCacheId,
      cacheDir,
      bakedPhysics,
      assetFingerprints,
      audioFeaturesByTrack,
    };

    const workers: Worker[] = [];
    for (let wi = 0; wi < workersCount; wi++) {
      workers.push(
        new Worker(workerScript, {
          workerData: initData,
          execArgv: filteredExecArgv,
        })
      );
    }

    const pendingFrames = new Map<number, Uint8Array>();
    let nextDispatch = 0;
    let nextWrite = 0;
    let inFlight = 0;
    let writeInProgress = false;
    let writeError: Error | null = null;

    await new Promise<void>((resolve, reject) => {
      const terminateAll = () => {
        for (const w of workers) {
          try {
            w.postMessage({ type: 'shutdown' } satisfies RenderWorkerRequest);
          } catch {
            // ignore
          }
          void w.terminate();
        }
      };

      const fail = (err: Error) => {
        if (!writeError) {
          writeError = err;
          terminateAll();
          reject(err);
        }
      };

      const dispatchToWorker = (worker: Worker) => {
        if (writeError || nextDispatch >= totalFrames) return;
        // Keep bounded reorder queue <= workersCount * 2 frames to bound RAM
        if (pendingFrames.size + inFlight >= workersCount * 2 && nextDispatch > nextWrite) {
          return;
        }
        const f = nextDispatch++;
        inFlight++;
        worker.postMessage({ type: 'render', jobId: f, frameIndex: f } satisfies RenderWorkerRequest);
      };

      const flushOrdered = async () => {
        if (writeInProgress || writeError) return;
        writeInProgress = true;
        try {
          while (pendingFrames.has(nextWrite)) {
            const buf = pendingFrames.get(nextWrite)!;
            pendingFrames.delete(nextWrite);
            await writeChunk(buf);
            nextWrite++;
            for (const w of workers) {
              dispatchToWorker(w);
            }
          }
        } catch (err) {
          fail(err instanceof Error ? err : new Error(String(err)));
        } finally {
          writeInProgress = false;
          if (!writeError && nextWrite >= totalFrames) {
            terminateAll();
            resolve();
          }
        }
      };

      for (const w of workers) {
        w.on('message', (msg: RenderWorkerResponse) => {
          inFlight--;
          if (msg.cacheHit) cacheHits++;
          else cacheMisses++;
          pendingFrames.set(msg.frameIndex, msg.rgba);
          void flushOrdered();
          dispatchToWorker(w);
        });
        w.on('error', (err) => fail(err));
        dispatchToWorker(w);
      }
    });
  }

  child.stdin.end();
  await exitPromise;

  return {
    ok: true,
    engineUsed: workersCount > 1 ? 'node-parallel' : 'node-single',
    videoEncoder: hwProbe.codec,
    isHardwareEncoder: hwProbe.isHardware,
    workersUsed: workersCount,
    cacheHits,
    cacheMisses,
    outputPath: absOut,
    totalFrames,
    durationSec: effectiveProject.canvas.durationSeconds,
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
          renderPass: {
            type: 'string',
            enum: ['beauty', 'depth', 'normal', 'wireframe', 'silhouette'],
          },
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
          renderPass: {
            type: 'string',
            enum: ['beauty', 'depth', 'normal', 'wireframe', 'silhouette'],
          },
        },
      },
    },
    {
      name: 'kineta_probe_audio',
      description:
        'Probes a local audio file via ffprobe, volumedetect/silencedetect, and mono PCM analysis to return duration, loudness, silences, per-frame energy bands, mouthOpen, and beat timestamps.',
      inputSchema: {
        type: 'object',
        required: ['audioPath'],
        properties: {
          audioPath: { type: 'string' },
          silenceNoiseDb: { type: 'number' },
          minSilenceSec: { type: 'number', minimum: 0.05 },
          fps: { type: 'number', minimum: 1, maximum: 120 },
        },
      },
    },
    {
      name: 'kineta_patch_scene',
      description:
        'Applies RFC 6902 JSON Patch operations (add, replace, remove) to a scene object or scenePath, validates against KINETA schema before committing, and returns the contentHash.',
      inputSchema: {
        type: 'object',
        required: ['operations'],
        properties: {
          scenePath: { type: 'string' },
          scene: { type: 'object' },
          operations: {
            type: 'array',
            items: {
              type: 'object',
              required: ['op', 'path'],
              properties: {
                op: { type: 'string', enum: ['add', 'replace', 'remove'] },
                path: { type: 'string' },
                value: {},
              },
            },
          },
        },
      },
    },
    {
      name: 'kineta_list_presets',
      description:
        'Returns production-ready material (PBR/Cel/Water/Glass), lighting, and camera rig JSON presets for instant scene authoring.',
      inputSchema: { type: 'object', properties: {} },
    },
    {
      name: 'kineta_render_video',
      description:
        'Executes a local deterministic MP4 render (auto-routing to compiled Rust kineta binary or multi-core worker_threads Node/FFmpeg renderer with hardware encode + frame cache).',
      inputSchema: {
        type: 'object',
        required: ['scenePath', 'outputPath'],
        properties: {
          scenePath: { type: 'string' },
          outputPath: { type: 'string' },
          backend: { type: 'string', enum: ['auto', 'rust', 'js', 'gpu', 'webgpu', 'webgl2', 'cpu'] },
          preset: { type: 'string', enum: ['standard', 'low-mem'] },
          proxyScale: { type: 'number', minimum: 0.1, maximum: 1 },
          fpsOverride: { type: 'integer', minimum: 1, maximum: 120 },
          workers: { type: 'integer', minimum: 1, maximum: 64 },
          useCache: { type: 'boolean' },
          maxMemoryMb: { type: 'integer', minimum: 128 },
        },
      },
    },
    {
      name: 'kineta_analyze_audio',
      description:
        'Extracts deterministic per-frame RMS energy, zero-crossing rate (for viseme lip-sync), BPM, beat timestamps, and onset timestamps from a local audio file.',
      inputSchema: {
        type: 'object',
        required: ['audioPath'],
        properties: {
          audioPath: { type: 'string' },
          fps: { type: 'integer', minimum: 1, maximum: 120 },
        },
      },
    },
    {
      name: 'kineta_lint_layout',
      description:
        'Runs a fast (<100ms) deterministic layout, safe-margin, text overflow, WCAG contrast, caption-vs-head collision, face occlusion, and audio health lint pass across sampled scene timestamps.',
      inputSchema: {
        type: 'object',
        required: ['scene'],
        properties: {
          scene: { type: 'object' },
          sampleTimestamps: { type: 'array', items: { type: 'number', minimum: 0 } },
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
      description: 'Inspects or prunes the .kineta-cache/ SHA-256 delta frame cache.',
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
            version: '1.0.0',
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
        const renderPass = normalizeRenderPass(args.renderPass);

        const { width, height, rgba, evaluated } = renderHeadlessPreviewRgba(
          project,
          frameIdx,
          previewWidth,
          renderPass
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
                  renderPass,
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
        const renderPass = normalizeRenderPass(args.renderPass);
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

          const tile = renderHeadlessPreviewRgba(project, frameIdx, tileW, renderPass);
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
                  renderPass,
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
        const targetFps = Math.max(1, Math.min(120, Number.isFinite(Number(args.fps)) ? Number(args.fps) : 30));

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

          // Deterministic 22050 Hz mono float32 PCM spectral & envelope analysis
          const analysisSampleRate = 22050;
          const pcmBytes = await new Promise<Buffer>((resolve, reject) => {
            const child = spawn(
              'ffmpeg',
              [
                '-hide_banner',
                '-nostats',
                '-i',
                resolved,
                '-vn',
                '-ac',
                '1',
                '-ar',
                String(analysisSampleRate),
                '-f',
                'f32le',
                'pipe:1',
              ],
              { cwd: REPO_ROOT, shell: false, stdio: ['ignore', 'pipe', 'ignore'] }
            );
            const chunks: Buffer[] = [];
            let totalBytes = 0;
            const maxBytes = analysisSampleRate * 4 * 180;
            child.stdout.on('data', (chunk: Buffer) => {
              if (totalBytes < maxBytes) {
                const take = Math.min(chunk.length, maxBytes - totalBytes);
                chunks.push(take === chunk.length ? chunk : chunk.subarray(0, take));
                totalBytes += take;
              }
            });
            child.on('error', reject);
            child.on('close', (code) => {
              if (code === 0) resolve(Buffer.concat(chunks));
              else reject(new Error(`ffmpeg PCM decode exited with code ${code ?? -1}`));
            });
          });

          const totalSamples = Math.floor(pcmBytes.length / 4);
          const samplesPerFrame = Math.max(1, Math.round(analysisSampleRate / targetFps));
          const alphaLow = 1 - Math.exp((-2 * Math.PI * 300) / analysisSampleRate);
          const alphaMid = 1 - Math.exp((-2 * Math.PI * 2500) / analysisSampleRate);

          const frames: Array<{
            frameIndex: number;
            timeSec: number;
            rms: number;
            lowBand: number;
            midBand: number;
            highBand: number;
            mouthOpen: number;
          }> = [];
          const beatTimestampsSec: number[] = [];

          let lpLow = 0;
          let lpMid = 0;
          let prevEnergy = 0;
          let fluxAvg = 0;
          let lastBeatSec = -1;

          for (let f = 0; f * samplesPerFrame < totalSamples; f++) {
            const startSample = f * samplesPerFrame;
            const endSample = Math.min(totalSamples, startSample + samplesPerFrame);
            const count = Math.max(1, endSample - startSample);
            let sumSq = 0;
            let sumLowSq = 0;
            let sumMidSq = 0;
            let sumHighSq = 0;

            for (let s = startSample; s < endSample; s++) {
              const x = pcmBytes.readFloatLE(s * 4);
              lpLow += alphaLow * (x - lpLow);
              lpMid += alphaMid * (x - lpMid);
              const mid = lpMid - lpLow;
              const high = x - lpMid;
              sumSq += x * x;
              sumLowSq += lpLow * lpLow;
              sumMidSq += mid * mid;
              sumHighSq += high * high;
            }

            const rms = Math.sqrt(sumSq / count);
            const lowBand = Math.sqrt(sumLowSq / count);
            const midBand = Math.sqrt(sumMidSq / count);
            const highBand = Math.sqrt(sumHighSq / count);
            const mouthOpen = Math.min(1, rms * 3.5);
            const timeSec = Number((f / targetFps).toFixed(4));

            frames.push({
              frameIndex: f,
              timeSec,
              rms: Number(rms.toFixed(5)),
              lowBand: Number(lowBand.toFixed(5)),
              midBand: Number(midBand.toFixed(5)),
              highBand: Number(highBand.toFixed(5)),
              mouthOpen: Number(mouthOpen.toFixed(4)),
            });

            const energy = lowBand * 0.65 + rms * 0.35;
            const flux = Math.max(0, energy - prevEnergy);
            fluxAvg = fluxAvg * 0.88 + flux * 0.12;
            if (flux > Math.max(0.035, fluxAvg * 2.15) && timeSec - lastBeatSec >= 0.22) {
              beatTimestampsSec.push(timeSec);
              lastBeatSec = timeSec;
            }
            prevEnergy = energy;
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
                    fps: targetFps,
                    beatTimestampsSec,
                    frames,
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

      case 'kineta_patch_scene': {
        const ops = Array.isArray(args.operations) ? (args.operations as JsonPatchOp[]) : [];
        const rawScenePath = typeof args.scenePath === 'string' && args.scenePath ? args.scenePath : undefined;
        let baseDoc: unknown = args.scene;
        let resolvedPath: string | undefined;

        try {
          if (rawScenePath) {
            resolvedPath = resolveProjectPath(rawScenePath, REPO_ROOT);
            if (!fs.existsSync(resolvedPath) || !fs.statSync(resolvedPath).isFile()) {
              return {
                content: [
                  {
                    type: 'text',
                    text: JSON.stringify({ ok: false, error: `Scene file not found: ${resolvedPath}` }),
                  },
                ],
                isError: true,
              };
            }
            if (baseDoc === undefined) {
              baseDoc = JSON.parse(fs.readFileSync(resolvedPath, 'utf-8')) as unknown;
            }
          }

          if (baseDoc === undefined) {
            return {
              content: [
                {
                  type: 'text',
                  text: JSON.stringify({ ok: false, error: 'Provide either scenePath or scene.' }),
                },
              ],
              isError: true,
            };
          }

          const patched = applyJsonPatchOps(baseDoc, ops);
          const validation = validateKinetaProject(patched);
          if (!validation.valid) {
            return {
              content: [
                {
                  type: 'text',
                  text: JSON.stringify({ ok: false, valid: false, validation }, null, 2),
                },
              ],
              isError: true,
            };
          }

          if (resolvedPath) {
            fs.writeFileSync(resolvedPath, `${JSON.stringify(patched, null, 2)}\n`, 'utf-8');
          }
          const evalFrame0 = evaluateSceneFrame(patched as KinetaProject, 0);

          return {
            content: [
              {
                type: 'text',
                text: JSON.stringify(
                  {
                    ok: true,
                    valid: true,
                    opsApplied: ops.length,
                    scenePath: resolvedPath ?? null,
                    contentHash: evalFrame0.contentHash,
                    scene: resolvedPath ? undefined : patched,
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
                  error: err instanceof Error ? err.message : 'JSON patch failed',
                }),
              },
            ],
            isError: true,
          };
        }
      }

      case 'kineta_list_presets': {
        const presets = {
          materials: {
            'pbr-chrome': {
              shadingModel: 'pbr',
              color: '#DCE4EC',
              metalness: 0.96,
              roughness: 0.14,
            },
            'cel-anime': {
              shadingModel: 'cel',
              color: '#5C9CFF',
              metalness: 0.05,
              roughness: 0.6,
              celBands: 3,
              outlineWidth: 2.2,
              outlineColor: '#121216',
              rimColor: '#B8DCFF',
              rimPower: 2.5,
              rimIntensity: 0.55,
            },
            'clear-water': {
              shadingModel: 'water',
              color: '#196B8C',
              metalness: 0.12,
              roughness: 0.08,
              ior: 1.333,
              transmission: 0.62,
              proceduralTexture: {
                type: 'waterRipple',
                scale: 2.4,
                octaves: 3,
                colorA: '#135470',
                colorB: '#5BC2E0',
                bumpStrength: 0.55,
                speed: 1.8,
                seed: 21,
              },
            },
            'frosted-glass': {
              shadingModel: 'glass',
              color: '#D8EEFA',
              metalness: 0.05,
              roughness: 0.22,
              ior: 1.5,
              transmission: 0.78,
            },
            'wood-grain': {
              shadingModel: 'pbr',
              color: '#8D5B34',
              metalness: 0.02,
              roughness: 0.68,
              proceduralTexture: {
                type: 'wood',
                scale: 3.2,
                octaves: 3,
                colorA: '#5E381B',
                colorB: '#B07645',
                bumpStrength: 0.35,
                seed: 9,
              },
            },
            marble: {
              shadingModel: 'pbr',
              color: '#EDEBE6',
              metalness: 0.04,
              roughness: 0.24,
              proceduralTexture: {
                type: 'marble',
                scale: 2.6,
                octaves: 4,
                colorA: '#F2F0EC',
                colorB: '#5B626E',
                bumpStrength: 0.18,
                seed: 14,
              },
            },
          },
          lighting: {
            'cinema-three-point': [
              {
                id: 'key-sun',
                type: 'directional',
                color: '#FFEAD2',
                intensity: 1.45,
                direction: [-0.6, -1.0, -0.5],
                castShadow: true,
                shadowMapSize: 1024,
                shadowBias: 0.002,
              },
              {
                id: 'fill-hemi',
                type: 'hemisphere',
                color: '#93B7FF',
                groundColor: '#2B221E',
                intensity: 0.55,
              },
              {
                id: 'rim-spot',
                type: 'point',
                color: '#7DD3FC',
                intensity: 1.15,
                position: [320, 260, -280],
              },
            ],
            'sunset-godrays': [
              {
                id: 'sunset-key',
                type: 'directional',
                color: '#FFAE6D',
                intensity: 1.7,
                direction: [0.45, -0.35, -0.82],
                castShadow: true,
                shadowMapSize: 1024,
              },
              {
                id: 'sky-ambient',
                type: 'hemisphere',
                color: '#FFA575',
                groundColor: '#1E2433',
                intensity: 0.48,
              },
            ],
            'noir-rim': [
              {
                id: 'noir-spot',
                type: 'spot',
                color: '#F5F5F0',
                intensity: 1.85,
                position: [-260, 340, 120],
                direction: [0.45, -0.8, -0.3],
                spotAngleDeg: 38,
                spotPenumbra: 0.35,
                castShadow: true,
              },
              {
                id: 'noir-ambient',
                type: 'ambient',
                color: '#1F2536',
                intensity: 0.22,
              },
            ],
          },
          cameraRigs: {
            'orbit-hero': {
              position: [0, 120, 520],
              target: [0, 30, 0],
              fovDeg: 42,
              orbit: { enabled: true, angularSpeedDegPerSec: 18, radius: 520, elevationDeg: 14 },
            },
            'follow-runner': {
              position: [0, 140, 480],
              target: [0, 50, 0],
              fovDeg: 45,
              follow: {
                targetLayerId: 'hero',
                offset: [0, 95, 360],
                lookAheadOffset: [0, 40, 0],
                damping: 0.14,
              },
            },
            'dolly-push': {
              position: [0, 80, 620],
              target: [0, 45, 0],
              fovDeg: 38,
              keyframes: [
                { timeSec: 0, position: [0, 80, 620], fovDeg: 42, easing: 'easeInOutCubic' },
                { timeSec: 4, position: [40, 65, 340], fovDeg: 34, easing: 'easeOutCubic' },
              ],
            },
          },
        };
        return {
          content: [{ type: 'text', text: JSON.stringify(presets, null, 2) }],
        };
      }

      case 'kineta_render_video': {
        const scenePath = String(args.scenePath ?? 'examples/showcase.kineta.json');
        const outputPath = String(args.outputPath ?? 'output.mp4');
        const backend = String(args.backend ?? 'auto');
        const preset = args.preset === 'low-mem' ? 'low-mem' : 'standard';
        const maxMemoryMb = Number(args.maxMemoryMb ?? 512);
        const proxyScale =
          typeof args.proxyScale === 'number' ? Math.max(0.1, Math.min(1, args.proxyScale)) : 1;
        const fpsOverride =
          typeof args.fpsOverride === 'number' ? Math.max(1, Math.round(args.fpsOverride)) : undefined;
        const workersArg =
          typeof args.workers === 'number' ? Math.max(1, Math.round(args.workers)) : undefined;
        const useCache = typeof args.useCache === 'boolean' ? args.useCache : true;

        const rustBinCandidates = [
          path.resolve(REPO_ROOT, 'crates/kineta-core/target/release/kineta'),
          path.resolve(REPO_ROOT, 'crates/kineta-core/target/release/kineta-core'),
          path.resolve(REPO_ROOT, 'target/release/kineta'),
        ];
        const binPath = rustBinCandidates.find((p) => fs.existsSync(p) && fs.statSync(p).isFile());
        const useRustBackend = backend !== 'js';
        const hasBin = useRustBackend && Boolean(binPath);
        const hasCargo =
          useRustBackend && !hasBin && backend === 'rust'
            ? await isBinaryOnPath('cargo', ['--version'])
            : false;

        if (hasBin || hasCargo) {
          const cmd = hasBin ? binPath! : 'cargo';
          const baseRustArgs = [
            'render',
            scenePath,
            '-o',
            outputPath,
            '--backend',
            backend === 'rust' ? 'auto' : backend,
            '--preset',
            preset,
            '--max-memory-mb',
            String(maxMemoryMb),
            '--proxy',
            String(proxyScale),
            ...(fpsOverride ? ['--fps-override', String(fpsOverride)] : []),
            '--json',
          ];
          const cmdArgs = hasBin
            ? baseRustArgs
            : ['run', '--release', '--manifest-path', 'crates/kineta-core/Cargo.toml', '--', ...baseRustArgs];

          try {
            const { stdout } = await execFileAsync(cmd, cmdArgs, { cwd: REPO_ROOT });
            return { content: [{ type: 'text', text: stdout.trim() }] };
          } catch (err) {
            if (backend === 'rust') {
              return {
                content: [
                  {
                    type: 'text',
                    text: JSON.stringify({
                      ok: false,
                      error: err instanceof Error ? err.message : 'Rust CLI render failed',
                    }),
                  },
                ],
                isError: true,
              };
            }
            // If backend === 'auto', fall through seamlessly to parallel Node renderer
          }
        }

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
            {
              preset,
              proxyScale,
              fpsOverride,
              workers: workersArg,
              useCache,
            }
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
                  error: err instanceof Error ? err.message : 'Node parallel render failed',
                }),
              },
            ],
            isError: true,
          };
        }
      }

      case 'kineta_analyze_audio': {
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
        try {
          const targetFps = Math.max(1, Math.min(120, Number.isFinite(Number(args.fps)) ? Number(args.fps) : 30));
          const analysis = await analyzeAudioFileDeterministic(resolved, targetFps);
          return {
            content: [{ type: 'text', text: JSON.stringify(analysis, null, 2) }],
          };
        } catch (err) {
          return {
            content: [
              {
                type: 'text',
                text: JSON.stringify({
                  ok: false,
                  error: err instanceof Error ? err.message : 'Audio analysis failed',
                }),
              },
            ],
            isError: true,
          };
        }
      }

      case 'kineta_lint_layout': {
        const validation = validateKinetaProject(args.scene);
        if (!validation.valid) {
          return {
            content: [{ type: 'text', text: JSON.stringify(validation, null, 2) }],
            isError: true,
          };
        }
        const sampleTimestamps = Array.isArray(args.sampleTimestamps)
          ? (args.sampleTimestamps as unknown[]).map((v) => Number(v)).filter((v) => Number.isFinite(v))
          : undefined;
        const report = lintKinetaLayout(args.scene as KinetaProject, REPO_ROOT, sampleTimestamps);
        return {
          content: [{ type: 'text', text: JSON.stringify(report, null, 2) }],
        };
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
        const cache = new FrameCache(cacheDir);
        const before = cache.stats();
        const removed = args.clean ? cache.clean() : 0;
        const after = args.clean ? cache.stats() : before;
        return {
          content: [
            {
              type: 'text',
              text: JSON.stringify({
                cacheDir: after.cacheRoot,
                entries: after.totalEntries,
                totalBytes: after.totalBytes,
                cleaned: Boolean(args.clean),
                removedEntries: removed,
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
