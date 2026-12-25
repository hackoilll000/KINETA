import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { inflateSync } from 'node:zlib';

export interface DecodedRaster {
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
}

const imageCache = new Map<string, DecodedRaster | null>();
const videoClipCache = new Map<string, VideoClipDecoder>();

function resolveMediaPath(src: string, baseDir?: string): string {
  if (path.isAbsolute(src)) return src;
  if (baseDir) {
    const rel = path.resolve(baseDir, src);
    if (fs.existsSync(rel)) return rel;
  }
  return path.resolve(process.cwd(), src);
}

function paethPredictor(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

function tryDecodePngBuffer(buf: Buffer): DecodedRaster | null {
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  if (buf.length < 24 || !buf.subarray(0, 8).equals(sig)) return null;

  let offset = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 8;
  let colorType = 6;
  const idatChunks: Buffer[] = [];

  while (offset + 8 <= buf.length) {
    const len = buf.readUInt32BE(offset);
    const type = buf.subarray(offset + 4, offset + 8).toString('ascii');
    const dataStart = offset + 8;
    const dataEnd = dataStart + len;
    if (dataEnd + 4 > buf.length) break;
    const chunkData = buf.subarray(dataStart, dataEnd);

    if (type === 'IHDR' && chunkData.length >= 13) {
      width = chunkData.readUInt32BE(0);
      height = chunkData.readUInt32BE(4);
      bitDepth = chunkData[8];
      colorType = chunkData[9];
    } else if (type === 'IDAT') {
      idatChunks.push(chunkData);
    } else if (type === 'IEND') {
      break;
    }
    offset = dataEnd + 4;
  }

  if (width <= 0 || height <= 0 || bitDepth !== 8 || (colorType !== 6 && colorType !== 2)) {
    return null;
  }

  try {
    const raw = inflateSync(Buffer.concat(idatChunks));
    const bpp = colorType === 6 ? 4 : 3;
    const stride = width * bpp;
    const out = new Uint8ClampedArray(width * height * 4);
    const recon = new Uint8Array(height * stride);

    for (let y = 0; y < height; y++) {
      const rowOffset = y * (stride + 1);
      if (rowOffset >= raw.length) break;
      const filter = raw[rowOffset];
      const dstRow = y * stride;
      const prevRow = (y - 1) * stride;

      for (let x = 0; x < stride; x++) {
        const rawByte = raw[rowOffset + 1 + x] ?? 0;
        const a = x >= bpp ? recon[dstRow + x - bpp] : 0;
        const b = y > 0 ? recon[prevRow + x] : 0;
        const c = y > 0 && x >= bpp ? recon[prevRow + x - bpp] : 0;
        let val = rawByte;
        if (filter === 1) val = (rawByte + a) & 0xff;
        else if (filter === 2) val = (rawByte + b) & 0xff;
        else if (filter === 3) val = (rawByte + ((a + b) >> 1)) & 0xff;
        else if (filter === 4) val = (rawByte + paethPredictor(a, b, c)) & 0xff;
        recon[dstRow + x] = val;
      }

      for (let x = 0; x < width; x++) {
        const si = dstRow + x * bpp;
        const di = (y * width + x) * 4;
        out[di] = recon[si];
        out[di + 1] = recon[si + 1];
        out[di + 2] = recon[si + 2];
        out[di + 3] = bpp === 4 ? recon[si + 3] : 255;
      }
    }
    return { width, height, rgba: out };
  } catch {
    return null;
  }
}

function probeMediaDimensions(filePath: string): { width: number; height: number } | null {
  try {
    const out = execFileSync(
      'ffprobe',
      [
        '-v',
        'error',
        '-select_streams',
        'v:0',
        '-show_entries',
        'stream=width,height',
        '-of',
        'csv=s=x:p=0',
        filePath,
      ],
      { shell: false, encoding: 'utf8', timeout: 8000 }
    ).trim();
    const parts = out.split('x');
    const w = parseInt(parts[0] ?? '0', 10);
    const h = parseInt(parts[1] ?? '0', 10);
    if (w > 0 && h > 0) return { width: w, height: h };
  } catch {
    // ffprobe missing or invalid media
  }
  return null;
}

export function loadImageRgba(src: string, baseDir?: string): DecodedRaster | null {
  if (!src) return null;
  const cacheKey = src.startsWith('data:')
    ? `data:${crypto.createHash('sha1').update(src).digest('hex')}`
    : resolveMediaPath(src, baseDir);

  if (imageCache.has(cacheKey)) {
    return imageCache.get(cacheKey) ?? null;
  }

  if (src.startsWith('data:')) {
    const commaIdx = src.indexOf(',');
    if (commaIdx > 0) {
      const meta = src.slice(0, commaIdx);
      const body = src.slice(commaIdx + 1);
      const buf = meta.includes(';base64')
        ? Buffer.from(body, 'base64')
        : Buffer.from(decodeURIComponent(body), 'utf8');
      const png = tryDecodePngBuffer(buf);
      if (png) {
        imageCache.set(cacheKey, png);
        return png;
      }
    }
    imageCache.set(cacheKey, null);
    return null;
  }

  const filePath = cacheKey;
  if (!fs.existsSync(filePath)) {
    imageCache.set(cacheKey, null);
    return null;
  }

  try {
    const fileBuf = fs.readFileSync(filePath);
    const png = tryDecodePngBuffer(fileBuf);
    if (png) {
      imageCache.set(cacheKey, png);
      return png;
    }

    const dims = probeMediaDimensions(filePath);
    if (!dims) {
      imageCache.set(cacheKey, null);
      return null;
    }
    const maxDim = 1024;
    const scaleDown =
      dims.width > maxDim || dims.height > maxDim
        ? Math.min(maxDim / dims.width, maxDim / dims.height)
        : 1;
    const outW = Math.max(2, Math.round(dims.width * scaleDown));
    const outH = Math.max(2, Math.round(dims.height * scaleDown));
    const raw = execFileSync(
      'ffmpeg',
      [
        '-v',
        'error',
        '-i',
        filePath,
        '-vf',
        `scale=${outW}:${outH}`,
        '-frames:v',
        '1',
        '-f',
        'rawvideo',
        '-pix_fmt',
        'rgba',
        'pipe:1',
      ],
      { shell: false, maxBuffer: outW * outH * 4 + 4096, timeout: 10000 }
    );
    if (raw.byteLength >= outW * outH * 4) {
      const raster: DecodedRaster = {
        width: outW,
        height: outH,
        rgba: new Uint8ClampedArray(raw.buffer, raw.byteOffset, outW * outH * 4),
      };
      imageCache.set(cacheKey, raster);
      return raster;
    }
  } catch {
    // Ignore decode failure
  }

  imageCache.set(cacheKey, null);
  return null;
}

export class VideoClipDecoder {
  readonly filePath: string;
  readonly width: number;
  readonly height: number;
  private frameCache = new Map<number, DecodedRaster>();
  private readonly maxCachedFrames = 120;

  constructor(filePath: string, targetMaxWidth = 960) {
    this.filePath = filePath;
    const dims = probeMediaDimensions(filePath) ?? { width: 640, height: 360 };
    if (dims.width > targetMaxWidth && targetMaxWidth > 0) {
      const s = targetMaxWidth / dims.width;
      this.width = Math.max(2, Math.round((dims.width * s) / 2) * 2);
      this.height = Math.max(2, Math.round((dims.height * s) / 2) * 2);
    } else {
      this.width = Math.max(2, dims.width);
      this.height = Math.max(2, dims.height);
    }
  }

  getFrameAtTime(sourceTimeSec: number): DecodedRaster | null {
    if (!fs.existsSync(this.filePath)) return null;
    const timeKey = Math.max(0, Math.round(sourceTimeSec * 1000));
    const hit = this.frameCache.get(timeKey);
    if (hit) return hit;

    const expectedBytes = this.width * this.height * 4;
    const tsSec = (timeKey / 1000).toFixed(4);
    try {
      const raw = execFileSync(
        'ffmpeg',
        [
          '-v',
          'error',
          '-ss',
          tsSec,
          '-i',
          this.filePath,
          '-vf',
          `scale=${this.width}:${this.height}`,
          '-frames:v',
          '1',
          '-f',
          'rawvideo',
          '-pix_fmt',
          'rgba',
          'pipe:1',
        ],
        { shell: false, maxBuffer: expectedBytes + 8192, timeout: 10000 }
      );
      if (raw.byteLength < expectedBytes) return null;
      const raster: DecodedRaster = {
        width: this.width,
        height: this.height,
        rgba: new Uint8ClampedArray(raw.buffer, raw.byteOffset, expectedBytes),
      };
      if (this.frameCache.size >= this.maxCachedFrames) {
        const oldest = this.frameCache.keys().next().value;
        if (oldest !== undefined) this.frameCache.delete(oldest);
      }
      this.frameCache.set(timeKey, raster);
      return raster;
    } catch {
      return null;
    }
  }
}

export function getVideoClipDecoder(src: string, baseDir?: string, targetMaxWidth = 960): VideoClipDecoder | null {
  if (!src) return null;
  const abs = resolveMediaPath(src, baseDir);
  if (!fs.existsSync(abs)) return null;
  const key = `${abs}@${targetMaxWidth}`;
  let dec = videoClipCache.get(key);
  if (!dec) {
    dec = new VideoClipDecoder(abs, targetMaxWidth);
    videoClipCache.set(key, dec);
  }
  return dec;
}

export function sampleBilinearRgba(
  raster: DecodedRaster,
  u: number,
  v: number
): [number, number, number, number] {
  const wu = u - Math.floor(u);
  const wv = v - Math.floor(v);
  const fx = wu * (raster.width - 1);
  const fy = wv * (raster.height - 1);
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(raster.width - 1, x0 + 1);
  const y1 = Math.min(raster.height - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;

  const d = raster.rgba;
  const i00 = (y0 * raster.width + x0) * 4;
  const i10 = (y0 * raster.width + x1) * 4;
  const i01 = (y1 * raster.width + x0) * 4;
  const i11 = (y1 * raster.width + x1) * 4;

  const w00 = (1 - tx) * (1 - ty);
  const w10 = tx * (1 - ty);
  const w01 = (1 - tx) * ty;
  const w11 = tx * ty;

  return [
    (d[i00] * w00 + d[i10] * w10 + d[i01] * w01 + d[i11] * w11) / 255,
    (d[i00 + 1] * w00 + d[i10 + 1] * w10 + d[i01 + 1] * w01 + d[i11 + 1] * w11) / 255,
    (d[i00 + 2] * w00 + d[i10 + 2] * w10 + d[i01 + 2] * w01 + d[i11 + 2] * w11) / 255,
    (d[i00 + 3] * w00 + d[i10 + 3] * w10 + d[i01 + 3] * w01 + d[i11 + 3] * w11) / 255,
  ];
}
