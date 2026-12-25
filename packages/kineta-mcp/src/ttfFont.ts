import fs from 'node:fs';
import { drawBitmapText, type Rgba } from './bitmapFont';

interface GlyphPoint {
  x: number;
  y: number;
  onCurve: boolean;
}

interface GlyphOutline {
  contours: Array<Array<[number, number]>>;
  advanceWidth: number;
}

interface ParsedTtfFont {
  bytes: Uint8Array;
  dv: DataView;
  unitsPerEm: number;
  ascender: number;
  descender: number;
  indexToLocFormat: number;
  numGlyphs: number;
  numberOfHMetrics: number;
  tables: Map<string, { offset: number; length: number }>;
  cmapOffset: number;
  cmapFormat: number;
  locaOffset: number;
  glyfOffset: number;
  hmtxOffset: number;
  glyphCache: Map<number, GlyphOutline>;
}

const DEFAULT_FONT_CANDIDATES = [
  '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
  '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
  '/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Bold.ttf',
  '/usr/share/fonts/truetype/jetbrains-mono/JetBrainsMono-Regular.ttf',
  '/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf',
];

const parsedFontCache = new Map<string, ParsedTtfFont | null>();

function readTag(bytes: Uint8Array, offset: number): string {
  return String.fromCharCode(
    bytes[offset],
    bytes[offset + 1],
    bytes[offset + 2],
    bytes[offset + 3]
  );
}

function parseTtfFile(fontPath: string): ParsedTtfFont | null {
  if (parsedFontCache.has(fontPath)) {
    return parsedFontCache.get(fontPath) ?? null;
  }

  try {
    if (!fs.existsSync(fontPath)) {
      parsedFontCache.set(fontPath, null);
      return null;
    }
    const raw = fs.readFileSync(fontPath);
    const bytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
    if (bytes.byteLength < 12) {
      parsedFontCache.set(fontPath, null);
      return null;
    }
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const numTables = dv.getUint16(4, false);
    const tables = new Map<string, { offset: number; length: number }>();

    for (let i = 0; i < numTables; i++) {
      const rec = 12 + i * 16;
      if (rec + 16 > bytes.byteLength) break;
      const tag = readTag(bytes, rec);
      const offset = dv.getUint32(rec + 8, false);
      const length = dv.getUint32(rec + 12, false);
      tables.set(tag, { offset, length });
    }

    const head = tables.get('head');
    const maxp = tables.get('maxp');
    const hhea = tables.get('hhea');
    const hmtx = tables.get('hmtx');
    const cmap = tables.get('cmap');
    const loca = tables.get('loca');
    const glyf = tables.get('glyf');

    if (!head || !maxp || !hhea || !hmtx || !cmap || !loca || !glyf) {
      parsedFontCache.set(fontPath, null);
      return null;
    }

    const unitsPerEm = dv.getUint16(head.offset + 18, false) || 1000;
    const indexToLocFormat = dv.getInt16(head.offset + 50, false);
    const numGlyphs = dv.getUint16(maxp.offset + 4, false);
    const ascender = dv.getInt16(hhea.offset + 4, false);
    const descender = dv.getInt16(hhea.offset + 6, false);
    const numberOfHMetrics = dv.getUint16(hhea.offset + 34, false);

    // Pick best Unicode cmap subtable (format 12 or format 4)
    const numCmaps = dv.getUint16(cmap.offset + 2, false);
    let chosenOffset = 0;
    let chosenFormat = 0;
    for (let i = 0; i < numCmaps; i++) {
      const subRec = cmap.offset + 4 + i * 8;
      if (subRec + 8 > bytes.byteLength) break;
      const platform = dv.getUint16(subRec, false);
      const encoding = dv.getUint16(subRec + 2, false);
      const subOff = cmap.offset + dv.getUint32(subRec + 4, false);
      if (subOff + 2 > bytes.byteLength) continue;
      const fmt = dv.getUint16(subOff, false);
      const isUnicode = platform === 0 || (platform === 3 && (encoding === 1 || encoding === 10));
      if (!isUnicode) continue;
      if (fmt === 12) {
        chosenOffset = subOff;
        chosenFormat = 12;
        break;
      }
      if (fmt === 4 && chosenFormat !== 12) {
        chosenOffset = subOff;
        chosenFormat = 4;
      }
    }

    if (!chosenOffset) {
      parsedFontCache.set(fontPath, null);
      return null;
    }

    const parsed: ParsedTtfFont = {
      bytes,
      dv,
      unitsPerEm,
      ascender,
      descender,
      indexToLocFormat,
      numGlyphs,
      numberOfHMetrics,
      tables,
      cmapOffset: chosenOffset,
      cmapFormat: chosenFormat,
      locaOffset: loca.offset,
      glyfOffset: glyf.offset,
      hmtxOffset: hmtx.offset,
      glyphCache: new Map(),
    };
    parsedFontCache.set(fontPath, parsed);
    return parsed;
  } catch {
    parsedFontCache.set(fontPath, null);
    return null;
  }
}

function resolveFont(preferredPath?: string): ParsedTtfFont | null {
  if (preferredPath) {
    const custom = parseTtfFile(preferredPath);
    if (custom) return custom;
  }
  for (const cand of DEFAULT_FONT_CANDIDATES) {
    const loaded = parseTtfFile(cand);
    if (loaded) return loaded;
  }
  return null;
}

function mapCodePointToGlyphId(font: ParsedTtfFont, cp: number): number {
  const { dv, cmapOffset, cmapFormat, bytes } = font;
  if (cmapFormat === 12) {
    const numGroups = dv.getUint32(cmapOffset + 12, false);
    for (let i = 0; i < numGroups; i++) {
      const g = cmapOffset + 16 + i * 12;
      if (g + 12 > bytes.byteLength) break;
      const startChar = dv.getUint32(g, false);
      const endChar = dv.getUint32(g + 4, false);
      const startGlyph = dv.getUint32(g + 8, false);
      if (cp >= startChar && cp <= endChar) {
        return startGlyph + (cp - startChar);
      }
    }
    return 0;
  }

  if (cmapFormat === 4) {
    const segCountX2 = dv.getUint16(cmapOffset + 6, false);
    const segCount = segCountX2 >> 1;
    const endCodeOff = cmapOffset + 14;
    const startCodeOff = endCodeOff + segCountX2 + 2;
    const idDeltaOff = startCodeOff + segCountX2;
    const idRangeOff = idDeltaOff + segCountX2;

    for (let s = 0; s < segCount; s++) {
      const end = dv.getUint16(endCodeOff + s * 2, false);
      if (cp > end) continue;
      const start = dv.getUint16(startCodeOff + s * 2, false);
      if (cp < start) return 0;
      const delta = dv.getInt16(idDeltaOff + s * 2, false);
      const rangeOffset = dv.getUint16(idRangeOff + s * 2, false);
      if (rangeOffset === 0) {
        return (cp + delta) & 0xffff;
      }
      const glyphPtr = idRangeOff + s * 2 + rangeOffset + (cp - start) * 2;
      if (glyphPtr + 2 > bytes.byteLength) return 0;
      const gid = dv.getUint16(glyphPtr, false);
      return gid === 0 ? 0 : (gid + delta) & 0xffff;
    }
  }
  return 0;
}

function getAdvanceWidth(font: ParsedTtfFont, gid: number): number {
  const idx = Math.min(gid, Math.max(0, font.numberOfHMetrics - 1));
  return font.dv.getUint16(font.hmtxOffset + idx * 4, false);
}

function getGlyphByteRange(font: ParsedTtfFont, gid: number): { start: number; end: number } | null {
  if (gid >= font.numGlyphs) return null;
  if (font.indexToLocFormat === 0) {
    const off0 = font.dv.getUint16(font.locaOffset + gid * 2, false) * 2;
    const off1 = font.dv.getUint16(font.locaOffset + (gid + 1) * 2, false) * 2;
    if (off1 <= off0) return null;
    return { start: font.glyfOffset + off0, end: font.glyfOffset + off1 };
  }
  const off0 = font.dv.getUint32(font.locaOffset + gid * 4, false);
  const off1 = font.dv.getUint32(font.locaOffset + (gid + 1) * 4, false);
  if (off1 <= off0) return null;
  return { start: font.glyfOffset + off0, end: font.glyfOffset + off1 };
}

function flattenContour(pts: GlyphPoint[], stepsPerQuad = 6): Array<[number, number]> {
  if (pts.length === 0) return [];
  const expanded: GlyphPoint[] = [];
  for (let i = 0; i < pts.length; i++) {
    const cur = pts[i];
    const next = pts[(i + 1) % pts.length];
    expanded.push(cur);
    if (!cur.onCurve && !next.onCurve) {
      expanded.push({
        x: (cur.x + next.x) * 0.5,
        y: (cur.y + next.y) * 0.5,
        onCurve: true,
      });
    }
  }

  // Rotate so expanded[0] is onCurve if possible
  const firstOn = expanded.findIndex((p) => p.onCurve);
  if (firstOn > 0) {
    const head = expanded.splice(0, firstOn);
    expanded.push(...head);
  }

  const out: Array<[number, number]> = [];
  const n = expanded.length;
  let i = 0;
  while (i < n) {
    const p0 = expanded[i];
    const p1 = expanded[(i + 1) % n];
    if (p1.onCurve) {
      out.push([p0.x, p0.y]);
      i += 1;
    } else {
      const p2 = expanded[(i + 2) % n];
      for (let s = 0; s < stepsPerQuad; s++) {
        const t = s / stepsPerQuad;
        const mt = 1 - t;
        out.push([
          mt * mt * p0.x + 2 * mt * t * p1.x + t * t * p2.x,
          mt * mt * p0.y + 2 * mt * t * p1.y + t * t * p2.y,
        ]);
      }
      i += 2;
    }
  }
  return out;
}

function extractGlyphContours(
  font: ParsedTtfFont,
  gid: number,
  depth = 0
): Array<Array<[number, number]>> {
  if (depth > 8) return [];
  const range = getGlyphByteRange(font, gid);
  if (!range) return [];
  const { dv, bytes } = font;
  const p = range.start;
  if (p + 10 > bytes.byteLength) return [];

  const numContours = dv.getInt16(p, false);
  if (numContours > 0) {
    const endPts: number[] = [];
    for (let i = 0; i < numContours; i++) {
      endPts.push(dv.getUint16(p + 10 + i * 2, false));
    }
    const numPoints = (endPts[endPts.length - 1] ?? -1) + 1;
    if (numPoints <= 0) return [];

    const instrLenOff = p + 10 + numContours * 2;
    const instrLen = dv.getUint16(instrLenOff, false);
    let cursor = instrLenOff + 2 + instrLen;

    const flags: number[] = [];
    while (flags.length < numPoints && cursor < range.end) {
      const f = bytes[cursor++];
      flags.push(f);
      if ((f & 0x08) !== 0) {
        const repeat = bytes[cursor++];
        for (let r = 0; r < repeat && flags.length < numPoints; r++) {
          flags.push(f);
        }
      }
    }

    const xs = new Array<number>(numPoints).fill(0);
    let curX = 0;
    for (let i = 0; i < numPoints; i++) {
      const f = flags[i] ?? 0;
      if ((f & 0x02) !== 0) {
        const dx = bytes[cursor++];
        curX += (f & 0x10) !== 0 ? dx : -dx;
      } else if ((f & 0x10) === 0) {
        curX += dv.getInt16(cursor, false);
        cursor += 2;
      }
      xs[i] = curX;
    }

    const ys = new Array<number>(numPoints).fill(0);
    let curY = 0;
    for (let i = 0; i < numPoints; i++) {
      const f = flags[i] ?? 0;
      if ((f & 0x04) !== 0) {
        const dy = bytes[cursor++];
        curY += (f & 0x20) !== 0 ? dy : -dy;
      } else if ((f & 0x20) === 0) {
        curY += dv.getInt16(cursor, false);
        cursor += 2;
      }
      ys[i] = curY;
    }

    const contours: Array<Array<[number, number]>> = [];
    let startIdx = 0;
    for (const endIdx of endPts) {
      const pts: GlyphPoint[] = [];
      for (let k = startIdx; k <= endIdx; k++) {
        pts.push({
          x: xs[k],
          y: ys[k],
          onCurve: ((flags[k] ?? 0) & 0x01) !== 0,
        });
      }
      const flat = flattenContour(pts);
      if (flat.length >= 3) contours.push(flat);
      startIdx = endIdx + 1;
    }
    return contours;
  }

  // Compound glyph
  let cursor = p + 10;
  const allContours: Array<Array<[number, number]>> = [];
  let hasMore = true;
  while (hasMore && cursor + 4 <= range.end) {
    const flags = dv.getUint16(cursor, false);
    const compGid = dv.getUint16(cursor + 2, false);
    cursor += 4;

    let dx = 0;
    let dy = 0;
    if ((flags & 0x01) !== 0) {
      dx = dv.getInt16(cursor, false);
      dy = dv.getInt16(cursor + 2, false);
      cursor += 4;
    } else {
      dx = dv.getInt8(cursor);
      dy = dv.getInt8(cursor + 1);
      cursor += 2;
    }

    let m00 = 1, m01 = 0, m10 = 0, m11 = 1;
    if ((flags & 0x08) !== 0) {
      m00 = dv.getInt16(cursor, false) / 16384;
      m11 = m00;
      cursor += 2;
    } else if ((flags & 0x40) !== 0) {
      m00 = dv.getInt16(cursor, false) / 16384;
      m11 = dv.getInt16(cursor + 2, false) / 16384;
      cursor += 4;
    } else if ((flags & 0x80) !== 0) {
      m00 = dv.getInt16(cursor, false) / 16384;
      m01 = dv.getInt16(cursor + 2, false) / 16384;
      m10 = dv.getInt16(cursor + 4, false) / 16384;
      m11 = dv.getInt16(cursor + 6, false) / 16384;
      cursor += 8;
    }

    const sub = extractGlyphContours(font, compGid, depth + 1);
    for (const c of sub) {
      allContours.push(
        c.map(([x, y]) => [x * m00 + y * m10 + dx, x * m01 + y * m11 + dy])
      );
    }
    hasMore = (flags & 0x20) !== 0;
  }
  return allContours;
}

function getGlyphOutline(font: ParsedTtfFont, gid: number): GlyphOutline {
  const hit = font.glyphCache.get(gid);
  if (hit) return hit;
  const outline: GlyphOutline = {
    contours: extractGlyphContours(font, gid),
    advanceWidth: getAdvanceWidth(font, gid),
  };
  font.glyphCache.set(gid, outline);
  return outline;
}

function blendCoverage(
  buf: Uint8Array,
  w: number,
  h: number,
  x: number,
  y: number,
  rgba: Rgba,
  coverage: number
): void {
  if (x < 0 || y < 0 || x >= w || y >= h || coverage <= 0.001 || rgba[3] <= 0) return;
  const idx = (y * w + x) * 4;
  const a = (rgba[3] / 255) * Math.min(1, Math.max(0, coverage));
  const inv = 1 - a;
  buf[idx] = Math.min(255, Math.round(rgba[0] * a + buf[idx] * inv));
  buf[idx + 1] = Math.min(255, Math.round(rgba[1] * a + buf[idx + 1] * inv));
  buf[idx + 2] = Math.min(255, Math.round(rgba[2] * a + buf[idx + 2] * inv));
  buf[idx + 3] = 255;
}

function rasterizeGlyphContours(
  buf: Uint8Array,
  w: number,
  h: number,
  contours: Array<Array<[number, number]>>,
  offsetX: number,
  baselineY: number,
  scale: number,
  rgba: Rgba
): void {
  if (contours.length === 0) return;

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;

  const screenContours = contours.map((c) =>
    c.map(([gx, gy]): [number, number] => {
      const sx = offsetX + gx * scale;
      const sy = baselineY - gy * scale;
      if (sx < minX) minX = sx;
      if (sx > maxX) maxX = sx;
      if (sy < minY) minY = sy;
      if (sy > maxY) maxY = sy;
      return [sx, sy];
    })
  );

  const px0 = Math.max(0, Math.floor(minX));
  const px1 = Math.min(w - 1, Math.ceil(maxX));
  const py0 = Math.max(0, Math.floor(minY));
  const py1 = Math.min(h - 1, Math.ceil(maxY));
  if (px0 > px1 || py0 > py1) return;

  const SUB_ROWS = 4;
  const rowCov = new Float32Array(px1 - px0 + 1);

  for (let py = py0; py <= py1; py++) {
    rowCov.fill(0);
    for (let sr = 0; sr < SUB_ROWS; sr++) {
      const sy = py + (sr + 0.5) / SUB_ROWS;
      const hits: Array<{ x: number; dir: number }> = [];

      for (const poly of screenContours) {
        const n = poly.length;
        for (let i = 0; i < n; i++) {
          const [x0, y0] = poly[i];
          const [x1, y1] = poly[(i + 1) % n];
          if ((y0 <= sy && y1 > sy) || (y1 <= sy && y0 > sy)) {
            const t = (sy - y0) / (y1 - y0);
            hits.push({ x: x0 + t * (x1 - x0), dir: y1 > y0 ? 1 : -1 });
          }
        }
      }

      if (hits.length < 2) continue;
      hits.sort((a, b) => a.x - b.x);

      let winding = 0;
      let fillStart = 0;
      for (const hit of hits) {
        const prevW = winding;
        winding += hit.dir;
        if (prevW === 0 && winding !== 0) {
          fillStart = hit.x;
        } else if (prevW !== 0 && winding === 0) {
          const xStart = Math.max(px0, Math.floor(fillStart));
          const xEnd = Math.min(px1, Math.floor(hit.x));
          for (let px = xStart; px <= xEnd; px++) {
            const overlap = Math.min(px + 1, hit.x) - Math.max(px, fillStart);
            if (overlap > 0) {
              rowCov[px - px0] += overlap / SUB_ROWS;
            }
          }
        }
      }
    }

    for (let px = px0; px <= px1; px++) {
      const cov = rowCov[px - px0];
      if (cov > 0.01) {
        blendCoverage(buf, w, h, px, py, rgba, cov);
      }
    }
  }
}

const FALLBACK_FONT_CHAINS = [
  '/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf',
  '/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf',
  '/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf',
  '/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf',
  '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
  '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
];

function findFallbackFontForCodePoint(cp: number): ParsedTtfFont | null {
  for (const cand of [...DEFAULT_FONT_CANDIDATES, ...FALLBACK_FONT_CHAINS]) {
    const f = parseTtfFile(cand);
    if (!f) continue;
    if (mapCodePointToGlyphId(f, cp) !== 0) return f;
  }
  return null;
}

export function measureTtfTextWidth(
  text: string,
  fontSizePx: number,
  fontPath?: string
): number {
  if (!text) return 0;
  const font = resolveFont(fontPath);
  if (!font) {
    const scale = Math.max(1, fontSizePx / 7);
    return text.length * 6 * scale;
  }
  const scale = Math.max(6, fontSizePx) / font.unitsPerEm;
  let width = 0;
  for (const ch of text) {
    const cp = ch.codePointAt(0) ?? 32;
    const gid = mapCodePointToGlyphId(font, cp);
    if (gid !== 0 || cp === 32 || cp === 160) {
      width += getGlyphOutline(font, gid).advanceWidth * scale;
    } else {
      const fb = findFallbackFontForCodePoint(cp);
      if (fb) {
        const fScale = Math.max(6, fontSizePx) / fb.unitsPerEm;
        width += getGlyphOutline(fb, mapCodePointToGlyphId(fb, cp)).advanceWidth * fScale;
      } else {
        width += fontSizePx * 0.62;
      }
    }
  }
  return width;
}

export function wrapTextLines(
  text: string,
  fontSizePx: number,
  maxWidth: number | undefined,
  fontPath?: string
): string[] {
  const rawLines = text.split('\n');
  if (!maxWidth || maxWidth <= fontSizePx * 1.5) return rawLines;
  const lines: string[] = [];
  for (const raw of rawLines) {
    const words = raw.split(/\s+/).filter((w) => w.length > 0);
    if (words.length === 0) {
      lines.push('');
      continue;
    }
    let current = words[0];
    for (let i = 1; i < words.length; i++) {
      const candidate = `${current} ${words[i]}`;
      if (measureTtfTextWidth(candidate, fontSizePx, fontPath) <= maxWidth) {
        current = candidate;
      } else {
        lines.push(current);
        current = words[i];
      }
    }
    lines.push(current);
  }
  return lines;
}

export function drawTtfText(
  buf: Uint8Array,
  w: number,
  h: number,
  text: string,
  anchorX: number,
  anchorY: number,
  fontSizePx: number,
  color: Rgba,
  align: 'left' | 'center' | 'right' = 'left',
  options?: {
    fontPath?: string;
    strokeColor?: Rgba;
    strokeWidth?: number;
    maxWidth?: number;
    lineHeight?: number;
  }
): void {
  if (!text) return;
  const lines = wrapTextLines(text, fontSizePx, options?.maxWidth, options?.fontPath);
  const lineH = Math.round(fontSizePx * (options?.lineHeight ?? 1.24));
  const totalHeightOffset = ((lines.length - 1) * lineH) * 0.5;
  const font = resolveFont(options?.fontPath);

  if (!font) {
    lines.forEach((line, idx) => {
      drawBitmapText(
        buf,
        w,
        h,
        line,
        anchorX,
        anchorY - totalHeightOffset + idx * lineH,
        fontSizePx,
        color,
        align,
        options?.strokeColor
      );
    });
    return;
  }

  const baseScale = Math.max(6, fontSizePx) / font.unitsPerEm;

  interface ShapedGlyph {
    ch: string;
    font: ParsedTtfFont | null;
    outline: GlyphOutline | null;
    scale: number;
    advance: number;
  }

  const shapeLine = (line: string): { glyphs: ShapedGlyph[]; totalAdvance: number } => {
    const glyphs: ShapedGlyph[] = [];
    let totalAdvance = 0;
    for (const ch of line) {
      const cp = ch.codePointAt(0) ?? 32;
      const gid = mapCodePointToGlyphId(font, cp);
      if (gid !== 0 || cp === 32 || cp === 160) {
        const outline = getGlyphOutline(font, gid);
        const adv = outline.advanceWidth * baseScale;
        glyphs.push({ ch, font, outline, scale: baseScale, advance: adv });
        totalAdvance += adv;
      } else {
        const fb = findFallbackFontForCodePoint(cp);
        if (fb) {
          const fScale = Math.max(6, fontSizePx) / fb.unitsPerEm;
          const outline = getGlyphOutline(fb, mapCodePointToGlyphId(fb, cp));
          const adv = outline.advanceWidth * fScale;
          glyphs.push({ ch, font: fb, outline, scale: fScale, advance: adv });
          totalAdvance += adv;
        } else {
          const adv = fontSizePx * 0.62;
          glyphs.push({ ch, font: null, outline: null, scale: 1, advance: adv });
          totalAdvance += adv;
        }
      }
    }
    return { glyphs, totalAdvance };
  };

  lines.forEach((line, lineIdx) => {
    if (!line) return;
    const { glyphs, totalAdvance } = shapeLine(line);
    const cy = anchorY - totalHeightOffset + lineIdx * lineH;
    const startX =
      align === 'center'
        ? anchorX - totalAdvance * 0.5
        : align === 'right'
          ? anchorX - totalAdvance
          : anchorX;
    const baselineY = cy + (font.ascender + font.descender) * 0.5 * baseScale;

    const drawPass = (rgba: Rgba, ox: number, oy: number) => {
      let penX = startX + ox;
      for (const g of glyphs) {
        if (g.outline && g.outline.contours.length > 0) {
          rasterizeGlyphContours(buf, w, h, g.outline.contours, penX, baselineY + oy, g.scale, rgba);
        } else if (!g.font) {
          // Crisp fallback: try 5x7 bitmap or neat outlined replacement glyph box
          if (/^[\x20-\x7E]$/.test(g.ch)) {
            drawBitmapText(buf, w, h, g.ch, penX + g.advance * 0.5, cy + oy, fontSizePx, rgba, 'center');
          } else {
            const bx = Math.round(penX + g.advance * 0.15);
            const bw = Math.max(4, Math.round(g.advance * 0.7));
            const by = Math.round(cy - fontSizePx * 0.4 + oy);
            const bh = Math.max(5, Math.round(fontSizePx * 0.8));
            for (let y = by; y <= by + bh; y++) {
              for (let x = bx; x <= bx + bw; x++) {
                if (x === bx || x === bx + bw || y === by || y === by + bh) {
                  blendCoverage(buf, w, h, x, y, rgba, 0.9);
                }
              }
            }
          }
        }
        penX += g.advance;
      }
    };

    const strokeCol = options?.strokeColor;
    if (strokeCol && strokeCol[3] > 0) {
      const r = Math.max(1, Math.min(4, Math.round(options?.strokeWidth ?? Math.max(1, fontSizePx * 0.08))));
      for (let dy = -r; dy <= r; dy++) {
        for (let dx = -r; dx <= r; dx++) {
          if (dx === 0 && dy === 0) continue;
          if (dx * dx + dy * dy <= r * r + 1) {
            drawPass(strokeCol, dx, dy);
          }
        }
      }
    }

    drawPass(color, 0, 0);
  });
}
