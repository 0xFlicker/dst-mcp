#!/usr/bin/env node
/**
 * Compile `assets/workshop/modicon_256.png` (256x256 PNG) into a native Klei
 * KTEX v1 uncompressed RGBA8888 (`pixel_format = 4`, full 9-level mipmap chain,
 * bottom-up OpenGL row orientation) `mod/modicon.tex` + `mod/modicon.xml`.
 *
 * Verified byte-for-header against DST Build 768999 `.tex` files:
 *   magic        : "KTEX"
 *   spec (u32 LE): platform(0:3)=0 | pixel_format(4:8)=4 (RGBA8) |
 *                  texture_type(9:12)=1 (2D) | num_mips(13:17)=9 |
 *                  flags(18:19)=3 | remainder(20:31)=0xFFF  => 0xFFFD2240
 *   mip[i] (10B) : width(u16), height(u16), pitch(u16=w*4), data_size(u32=w*h*4)
 */
import { copyFile, readFile, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { inflateSync } from 'node:zlib';

const PNG_SIG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const defaultRoot = fileURLToPath(new URL('../', import.meta.url));

function paethPredictor(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

export function decodePngRgba(pngBuf) {
  if (!Buffer.isBuffer(pngBuf)) pngBuf = Buffer.from(pngBuf);
  if (pngBuf.length < 33 || !pngBuf.subarray(0, 8).equals(PNG_SIG)) {
    throw new Error('Invalid PNG signature');
  }
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = -1;
  const idat = [];
  let pos = 8;

  while (pos + 12 <= pngBuf.length) {
    const len = pngBuf.readUInt32BE(pos);
    const type = pngBuf.subarray(pos + 4, pos + 8).toString('ascii');
    const dataStart = pos + 8;
    const dataEnd = dataStart + len;
    if (dataEnd + 4 > pngBuf.length) throw new Error(`Truncated PNG chunk: ${type}`);
    if (type === 'IHDR') {
      width = pngBuf.readUInt32BE(dataStart);
      height = pngBuf.readUInt32BE(dataStart + 4);
      bitDepth = pngBuf[dataStart + 8];
      colorType = pngBuf[dataStart + 9];
      const compression = pngBuf[dataStart + 10];
      const filter = pngBuf[dataStart + 11];
      const interlace = pngBuf[dataStart + 12];
      if (bitDepth !== 8 || compression !== 0 || filter !== 0 || interlace !== 0) {
        throw new Error(`Unsupported PNG format (depth=${bitDepth}, interlace=${interlace})`);
      }
    } else if (type === 'IDAT') {
      idat.push(pngBuf.subarray(dataStart, dataEnd));
    } else if (type === 'IEND') {
      break;
    }
    pos = dataEnd + 4;
  }

  const bppByType = { 0: 1, 2: 3, 4: 2, 6: 4 };
  const bpp = bppByType[colorType];
  if (!width || !height || !bpp) {
    throw new Error(`Unsupported or incomplete PNG (w=${width}, h=${height}, colorType=${colorType})`);
  }

  const raw = inflateSync(Buffer.concat(idat));
  const stride = width * bpp;
  if (raw.length < height * (stride + 1)) {
    throw new Error(`Unexpected PNG inflated length: ${raw.length}`);
  }

  const rgba = new Uint8Array(width * height * 4);
  let prev = new Uint8Array(stride);
  let cur = new Uint8Array(stride);

  for (let y = 0; y < height; y++) {
    const rowOff = y * (stride + 1);
    const filterType = raw[rowOff];
    for (let i = 0; i < stride; i++) {
      const x = raw[rowOff + 1 + i];
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = y > 0 ? prev[i] : 0;
      const c = i >= bpp && y > 0 ? prev[i - bpp] : 0;
      let val;
      if (filterType === 0) val = x;
      else if (filterType === 1) val = (x + a) & 0xff;
      else if (filterType === 2) val = (x + b) & 0xff;
      else if (filterType === 3) val = (x + ((a + b) >> 1)) & 0xff;
      else if (filterType === 4) val = (x + paethPredictor(a, b, c)) & 0xff;
      else throw new Error(`Unsupported PNG filter type ${filterType} at row ${y}`);
      cur[i] = val;
    }

    const outRow = y * width * 4;
    for (let x = 0; x < width; x++) {
      const si = x * bpp;
      const di = outRow + x * 4;
      if (colorType === 6) {
        rgba[di] = cur[si];
        rgba[di + 1] = cur[si + 1];
        rgba[di + 2] = cur[si + 2];
        rgba[di + 3] = cur[si + 3];
      } else if (colorType === 2) {
        rgba[di] = cur[si];
        rgba[di + 1] = cur[si + 1];
        rgba[di + 2] = cur[si + 2];
        rgba[di + 3] = 255;
      } else if (colorType === 4) {
        rgba[di] = cur[si];
        rgba[di + 1] = cur[si];
        rgba[di + 2] = cur[si];
        rgba[di + 3] = cur[si + 1];
      } else {
        rgba[di] = cur[si];
        rgba[di + 1] = cur[si];
        rgba[di + 2] = cur[si];
        rgba[di + 3] = 255;
      }
    }

    const tmp = prev;
    prev = cur;
    cur = tmp;
  }

  return { width, height, rgba };
}

function downsample2x(w, h, src) {
  const nw = Math.max(1, w >> 1);
  const nh = Math.max(1, h >> 1);
  const dst = new Uint8Array(nw * nh * 4);
  for (let y = 0; y < nh; y++) {
    const sy0 = Math.min(h - 1, y * 2);
    const sy1 = Math.min(h - 1, y * 2 + 1);
    for (let x = 0; x < nw; x++) {
      const sx0 = Math.min(w - 1, x * 2);
      const sx1 = Math.min(w - 1, x * 2 + 1);
      const i00 = (sy0 * w + sx0) * 4;
      const i10 = (sy0 * w + sx1) * 4;
      const i01 = (sy1 * w + sx0) * 4;
      const i11 = (sy1 * w + sx1) * 4;
      const di = (y * nw + x) * 4;
      for (let c = 0; c < 4; c++) {
        dst[di + c] = (src[i00 + c] + src[i10 + c] + src[i01 + c] + src[i11 + c] + 2) >> 2;
      }
    }
  }
  return { w: nw, h: nh, data: dst };
}

export function encodeKtexRgba(width, height, rgbaTopDown) {
  if (!width || !height || (width & (width - 1)) !== 0 || (height & (height - 1)) !== 0) {
    throw new Error(`KTEX requires power-of-two dimensions (got ${width}x${height})`);
  }
  if (rgbaTopDown.length !== width * height * 4) {
    throw new Error(`Expected ${width * height * 4} RGBA bytes (got ${rgbaTopDown.length})`);
  }

  const mips = [{ w: width, h: height, data: rgbaTopDown }];
  while (mips[mips.length - 1].w > 1 || mips[mips.length - 1].h > 1) {
    const prev = mips[mips.length - 1];
    mips.push(downsample2x(prev.w, prev.h, prev.data));
  }

  const platform = 0;     // DEFAULT (PC OpenGL, matches DST Build 768999)
  const pixelFormat = 4;  // ARGB (uncompressed RGBA8888, [R, G, B, A] byte order)
  const textureType = 1;  // 2D
  const numMips = mips.length;
  const flags = 3;        // standard ktech/Build 768999 flags
  const rem = 0xfff;
  const spec = (
    (platform & 0xf) |
    ((pixelFormat & 0x1f) << 4) |
    ((textureType & 0xf) << 9) |
    ((numMips & 0x1f) << 13) |
    ((flags & 0x3) << 18) |
    ((rem & 0xfff) << 20)
  ) >>> 0;

  const headerSize = 8 + numMips * 10;
  const dataSize = mips.reduce((sum, m) => sum + m.w * m.h * 4, 0);
  const out = Buffer.allocUnsafe(headerSize + dataSize);

  out.write('KTEX', 0, 'ascii');
  out.writeUInt32LE(spec, 4);

  let hdrOff = 8;
  for (const m of mips) {
    out.writeUInt16LE(m.w, hdrOff);
    out.writeUInt16LE(m.h, hdrOff + 2);
    out.writeUInt16LE(m.w * 4, hdrOff + 4);
    out.writeUInt32LE(m.w * m.h * 4, hdrOff + 6);
    hdrOff += 10;
  }

  // Write mip pixel data bottom-up (OpenGL texture orientation, Y-flipped vs PNG).
  let dstOff = headerSize;
  for (const m of mips) {
    const rowBytes = m.w * 4;
    for (let y = m.h - 1; y >= 0; y--) {
      const srcRow = y * rowBytes;
      out.set(m.data.subarray(srcRow, srcRow + rowBytes), dstOff);
      dstOff += rowBytes;
    }
  }

  return out;
}

export function parseKtexHeader(buf) {
  if (!Buffer.isBuffer(buf)) buf = Buffer.from(buf);
  if (buf.length < 18 || buf.subarray(0, 4).toString('ascii') !== 'KTEX') {
    throw new Error('Invalid KTEX magic');
  }
  const spec = buf.readUInt32LE(4);
  const platform = spec & 0xf;
  const pixelFormat = (spec >> 4) & 0x1f;
  const textureType = (spec >> 9) & 0xf;
  const numMips = (spec >> 13) & 0x1f;
  const flags = (spec >> 18) & 0x3;
  const remainder = (spec >> 20) & 0xfff;
  const headerSize = 8 + numMips * 10;
  if (numMips < 1 || buf.length < headerSize) {
    throw new Error(`Invalid KTEX mip count (${numMips}) or truncated header`);
  }
  const mips = [];
  let totalData = 0;
  for (let i = 0; i < numMips; i++) {
    const off = 8 + i * 10;
    const m = {
      width: buf.readUInt16LE(off),
      height: buf.readUInt16LE(off + 2),
      pitch: buf.readUInt16LE(off + 4),
      size: buf.readUInt32LE(off + 6),
    };
    mips.push(m);
    totalData += m.size;
  }
  if (buf.length !== headerSize + totalData) {
    throw new Error(`KTEX byte size mismatch: expected ${headerSize + totalData}, got ${buf.length}`);
  }
  return { magic: 'KTEX', spec, platform, pixelFormat, textureType, numMips, flags, remainder, headerSize, mips };
}

export async function buildModIcon({
  rootDir = defaultRoot,
  srcPng = join(resolve(rootDir), 'assets', 'workshop', 'modicon_256.png'),
  srcXml = join(resolve(rootDir), 'assets', 'workshop', 'modicon.xml'),
  outTex = join(resolve(rootDir), 'mod', 'modicon.tex'),
  outXml = join(resolve(rootDir), 'mod', 'modicon.xml'),
} = {}) {
  const pngBuf = await readFile(srcPng);
  const { width, height, rgba } = decodePngRgba(pngBuf);
  if (width !== 256 || height !== 256) {
    throw new Error(`Expected 256x256 modicon PNG (got ${width}x${height}): ${srcPng}`);
  }
  const ktex = encodeKtexRgba(width, height, rgba);
  const parsed = parseKtexHeader(ktex);
  await writeFile(outTex, ktex);
  if (resolve(srcXml) !== resolve(outXml)) {
    await copyFile(srcXml, outXml);
  }
  return { outTex, outXml, bytes: ktex.length, ...parsed };
}

async function main() {
  const res = await buildModIcon();
  console.log(`Compiled KTEX mod icon: ${res.outTex} (${res.bytes} bytes, spec=0x${res.spec.toString(16)}, mips=${res.numMips})`);
  console.log(`Copied atlas XML:       ${res.outXml}`);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(err => {
    console.error(`Mod icon build failed: ${err.message}`);
    process.exitCode = 1;
  });
}
