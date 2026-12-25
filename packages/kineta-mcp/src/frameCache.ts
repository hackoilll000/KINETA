import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import type { EvaluatedFrame, KinetaProject } from '@kineta/schema';

export const FRAME_CACHE_ENGINE_VERSION = '2.0.0';
const CACHE_MAGIC = Buffer.from('KNFC', 'ascii'); // KiNeta Frame Cache v2
const DEFAULT_MAX_CACHE_BYTES = 2 * 1024 * 1024 * 1024; // 2 GB

export interface FrameCacheKeyOptions {
  renderPass?: string;
  proxyScale?: number;
  width?: number;
  height?: number;
  assetFingerprints?: Record<string, string>;
}

export interface FrameCacheStats {
  totalEntries: number;
  totalBytes: number;
  cacheRoot: string;
}

export function collectAssetFingerprints(
  project: KinetaProject,
  baseDir?: string
): Record<string, string> {
  const out: Record<string, string> = {};
  const candidates = new Set<string>();

  for (const scene of project.scenes) {
    for (const layer of scene.layers) {
      if ('src' in layer && typeof layer.src === 'string' && layer.src.trim().length > 0) {
        candidates.add(layer.src);
      }
      if ('gltfUrl' in layer && typeof layer.gltfUrl === 'string' && layer.gltfUrl.trim().length > 0) {
        candidates.add(layer.gltfUrl);
      }
      if ('material' in layer && layer.material?.albedoMap) {
        candidates.add(layer.material.albedoMap);
      }
    }
  }

  for (const raw of candidates) {
    if (raw.startsWith('data:')) {
      out[raw] = crypto.createHash('sha256').update(raw).digest('hex').slice(0, 16);
      continue;
    }
    const resolved =
      path.isAbsolute(raw) || !baseDir ? path.resolve(raw) : path.resolve(baseDir, raw);
    try {
      const st = fs.statSync(resolved);
      if (st.isFile()) {
        out[raw] = `${st.size}:${Math.round(st.mtimeMs)}`;
      }
    } catch {
      out[raw] = 'missing';
    }
  }

  return out;
}

export function computeProjectCacheId(project: KinetaProject): string {
  const payload = JSON.stringify({
    v: FRAME_CACHE_ENGINE_VERSION,
    t: project.meta.title,
    seed: project.meta.seed ?? 1337,
    canvas: project.canvas,
    physics: project.physics,
    scenesCount: project.scenes.length,
    layerIds: project.scenes.map((s) => s.layers.map((l) => l.id)),
  });
  return crypto.createHash('sha256').update(payload).digest('hex').slice(0, 20);
}

export function computeFrameCacheHash(
  evaluated: EvaluatedFrame,
  options: FrameCacheKeyOptions = {}
): string {
  const width = options.width ?? evaluated.width;
  const height = options.height ?? evaluated.height;
  const renderPass = options.renderPass ?? 'main';
  const proxyScale = options.proxyScale ?? 1;

  const hasher = crypto.createHash('sha256');
  hasher.update(FRAME_CACHE_ENGINE_VERSION);
  hasher.update('|');
  hasher.update(renderPass);
  hasher.update('|');
  hasher.update(`${width}x${height}x${proxyScale.toFixed(4)}`);
  hasher.update('|');
  hasher.update(evaluated.contentHash);
  hasher.update('|');
  hasher.update(
    JSON.stringify({
      bg: evaluated.backgroundColor,
      env: evaluated.environment,
      cam: evaluated.camera,
      dof: evaluated.camera.dof,
      mb: evaluated.motionBlur,
      trans: evaluated.activeTransition,
      cap: evaluated.activeCaption,
      lights: evaluated.lights,
      layers: evaluated.layers.map((l) => ({
        id: l.id,
        kind: l.kind,
        pos: l.position,
        rot: l.rotation,
        scl: l.scale,
        wm: l.worldMatrix,
        op: l.opacity,
        bl: l.blur,
        tr: l.textReveal,
        ts: l.trimStart,
        te: l.trimEnd,
        to: l.trimOffset,
        mp: l.morphProgress,
        em: l.emissiveIntensityOverride,
        ch: l.characterState,
        vt: l.videoSourceTimeSec,
        vh: l.volumeHash,
        pc: l.particles?.length ?? 0,
        mat: 'material' in l.layer ? l.layer.material : undefined,
        txt: 'text' in l.layer ? l.layer.text : undefined,
      })),
      assets: options.assetFingerprints ?? {},
    })
  );
  return hasher.digest('hex');
}

export class FrameCache {
  readonly cacheRoot: string;
  readonly maxBytes: number;
  private writesSinceEvict = 0;
  private tmpCounter = 0;

  constructor(cacheRoot = '.kineta-cache', maxBytes = DEFAULT_MAX_CACHE_BYTES) {
    this.cacheRoot = path.resolve(cacheRoot);
    this.maxBytes = Math.max(1024 * 1024, maxBytes);
    fs.mkdirSync(this.cacheRoot, { recursive: true });
  }

  private entryPath(projectHash: string, frameHash: string): string {
    return path.join(this.cacheRoot, projectHash, `${frameHash}.bin`);
  }

  get(projectHash: string, frameHash: string, expectedBytes?: number): Uint8ClampedArray | null {
    const filePath = this.entryPath(projectHash, frameHash);
    if (!fs.existsSync(filePath)) return null;
    try {
      const compressed = fs.readFileSync(filePath);
      if (compressed.length < CACHE_MAGIC.length + 4) return null;
      if (!compressed.subarray(0, CACHE_MAGIC.length).equals(CACHE_MAGIC)) return null;
      const raw = zlib.inflateSync(compressed.subarray(CACHE_MAGIC.length));
      if (expectedBytes !== undefined && raw.byteLength !== expectedBytes) {
        return null;
      }
      // Touch mtime for LRU ordering (best-effort)
      try {
        const now = new Date();
        fs.utimesSync(filePath, now, now);
      } catch {
        // Ignore read-only / race
      }
      return new Uint8ClampedArray(raw.buffer, raw.byteOffset, raw.byteLength);
    } catch {
      return null;
    }
  }

  put(projectHash: string, frameHash: string, rgba: Uint8ClampedArray): void {
    const projectDir = path.join(this.cacheRoot, projectHash);
    fs.mkdirSync(projectDir, { recursive: true });
    const filePath = path.join(projectDir, `${frameHash}.bin`);
    this.tmpCounter += 1;
    const tmpPath = `${filePath}.tmp.${process.pid}.${this.tmpCounter}`;

    const deflated = zlib.deflateSync(Buffer.from(rgba.buffer, rgba.byteOffset, rgba.byteLength), {
      level: 1,
    });
    const payload = Buffer.concat([CACHE_MAGIC, deflated]);
    try {
      fs.writeFileSync(tmpPath, payload);
      fs.renameSync(tmpPath, filePath);
    } catch {
      try {
        if (fs.existsSync(tmpPath)) fs.unlinkSync(tmpPath);
      } catch {
        // ignore cleanup error
      }
    }

    this.writesSinceEvict++;
    if (this.writesSinceEvict >= 32) {
      this.writesSinceEvict = 0;
      this.evictIfOverLimit();
    }
  }

  evictIfOverLimit(): number {
    const files: Array<{ path: string; size: number; mtimeMs: number }> = [];
    let total = 0;

    const walk = (dir: string): void => {
      let entries: fs.Dirent[];
      try {
        entries = fs.readdirSync(dir, { withFileTypes: true });
      } catch {
        return;
      }
      for (const ent of entries) {
        const full = path.join(dir, ent.name);
        if (ent.isDirectory()) {
          walk(full);
        } else if (ent.isFile() && ent.name.endsWith('.bin')) {
          try {
            const st = fs.statSync(full);
            files.push({ path: full, size: st.size, mtimeMs: st.mtimeMs });
            total += st.size;
          } catch {
            // ignore concurrent delete
          }
        }
      }
    };

    walk(this.cacheRoot);
    if (total <= this.maxBytes) return 0;

    files.sort((a, b) => a.mtimeMs - b.mtimeMs); // oldest first
    let removed = 0;
    for (const f of files) {
      if (total <= this.maxBytes) break;
      try {
        fs.unlinkSync(f.path);
        total -= f.size;
        removed++;
      } catch {
        // ignore race
      }
    }
    return removed;
  }

  stats(): FrameCacheStats {
    let totalEntries = 0;
    let totalBytes = 0;

    const walk = (dir: string): void => {
      let entries: fs.Dirent[];
      try {
        entries = fs.readdirSync(dir, { withFileTypes: true });
      } catch {
        return;
      }
      for (const ent of entries) {
        const full = path.join(dir, ent.name);
        if (ent.isDirectory()) {
          walk(full);
        } else if (ent.isFile() && ent.name.endsWith('.bin')) {
          try {
            const st = fs.statSync(full);
            totalEntries++;
            totalBytes += st.size;
          } catch {
            // ignore
          }
        }
      }
    };

    walk(this.cacheRoot);
    return { totalEntries, totalBytes, cacheRoot: this.cacheRoot };
  }

  clean(): number {
    let removed = 0;
    const walkRemove = (dir: string): void => {
      let entries: fs.Dirent[];
      try {
        entries = fs.readdirSync(dir, { withFileTypes: true });
      } catch {
        return;
      }
      for (const ent of entries) {
        const full = path.join(dir, ent.name);
        if (ent.isDirectory()) {
          walkRemove(full);
          try {
            fs.rmdirSync(full);
          } catch {
            // ignore non-empty
          }
        } else if (ent.isFile() && ent.name.endsWith('.bin')) {
          try {
            fs.unlinkSync(full);
            removed++;
          } catch {
            // ignore
          }
        }
      }
    };
    walkRemove(this.cacheRoot);
    return removed;
  }
}
