/**
 * Tier-0 Pure JS/Canvas CV & Hardened Fresh-Input Guardrails (0 KB model download).
 * - Magic-byte sniffing (blocks SVG/XSS/renamed .txt/.html)
 * - 25 MB file cap & 64 MP pixel-area guard
 * - EXIF auto-orientation via createImageBitmap
 * - Laplacian sharpness, luminance, RGB saturation, dominant palette
 * - 64-bit dHash matching ml/common.py compute_dhash_hex()
 */

export interface Tier0Result {
  bitmap: ImageBitmap;
  originalBytes: number;
  optimizedBytes: number;
  origWidth: number;
  origHeight: number;
  sharpness: number;
  luminance: number;
  contrast: number;
  saturation: number;
  meanRgb: [number, number, number];
  paletteHex: [string, string, string];
  aspectRatio: number;
  dhashHex: string;
  qualityFlags: Array<{ level: 'ok' | 'warn' | 'bad'; label: string }>;
  processMs: number;
}

const MAX_FILE_BYTES = 25 * 1024 * 1024;
const MAX_PIXELS = 64_000_000;

export async function sniffImageMagic(file: Blob): Promise<{ ok: boolean; mime: string; reason?: string }> {
  if (file.size === 0) return { ok: false, mime: '', reason: 'File is empty (0 bytes).' };
  if (file.size > MAX_FILE_BYTES) {
    return { ok: false, mime: '', reason: `File is ${(file.size / 1e6).toFixed(1)} MB (limit: 25 MB).` };
  }
  const head = new Uint8Array(await file.slice(0, 16).arrayBuffer());
  const isJpeg = head[0] === 0xff && head[1] === 0xd8 && head[2] === 0xff;
  const isPng = head[0] === 0x89 && head[1] === 0x50 && head[2] === 0x4e && head[3] === 0x47;
  const isWebp =
    head[0] === 0x52 && head[1] === 0x49 && head[2] === 0x46 && head[3] === 0x46 &&
    head[8] === 0x57 && head[9] === 0x45 && head[10] === 0x42 && head[11] === 0x50;
  const isGif = head[0] === 0x47 && head[1] === 0x49 && head[2] === 0x46;

  // Explicitly block SVG / HTML / text masquerading as images
  const textSample = new TextDecoder().decode(head).toLowerCase();
  if (textSample.includes('<svg') || textSample.includes('<?xml') || textSample.includes('<html')) {
    return { ok: false, mime: 'svg/html', reason: 'SVG/HTML files are blocked for security. Upload JPEG, PNG, or WebP.' };
  }
  // Check HEIC/HEIF
  const brand = new TextDecoder().decode(head.slice(4, 12)).toLowerCase();
  if (brand.includes('ftypheic') || brand.includes('ftypheif') || brand.includes('ftypmif1')) {
    return { ok: true, mime: 'image/heic' };
  }

  if (isJpeg) return { ok: true, mime: 'image/jpeg' };
  if (isPng) return { ok: true, mime: 'image/png' };
  if (isWebp) return { ok: true, mime: 'image/webp' };
  if (isGif) return { ok: true, mime: 'image/gif' };
  return { ok: false, mime: 'unknown', reason: 'Not a valid JPEG, PNG, WebP, or GIF image (magic-byte check failed).' };
}

function rgbToHex(r: number, g: number, b: number): string {
  const c = (n: number) => Math.max(0, Math.min(255, Math.round(n))).toString(16).padStart(2, '0');
  return `#${c(r)}${c(g)}${c(b)}`;
}

export async function analyzeImageTier0(blob: Blob): Promise<Tier0Result> {
  const t0 = performance.now();
  const magic = await sniffImageMagic(blob);
  if (!magic.ok) throw new Error(magic.reason || 'Invalid image file.');

  // Decode full metadata first (safely)
  let rawBmp: ImageBitmap;
  try {
    rawBmp = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  } catch {
    if (magic.mime === 'image/heic') {
      throw new Error('This browser cannot decode HEIC natively. Convert to JPEG/PNG and drop again.');
    }
    throw new Error('Image bytes appear corrupted or truncated.');
  }

  const origWidth = rawBmp.width;
  const origHeight = rawBmp.height;
  if (origWidth * origHeight > MAX_PIXELS) {
    rawBmp.close();
    throw new Error(`Image too large (${origWidth}×${origHeight} px). Max 64 MP.`);
  }
  if (Math.min(origWidth, origHeight) < 64) {
    rawBmp.close();
    throw new Error(`Image too small (${origWidth}×${origHeight} px). Please upload at least 64×64 px.`);
  }

  // Downscale cleanly to 512px max for privacy & low RAM (<150 MB peak)
  const scale = Math.min(1, 512 / Math.max(origWidth, origHeight));
  const dw = Math.max(64, Math.round(origWidth * scale));
  const dh = Math.max(64, Math.round(origHeight * scale));
  const bitmap = await createImageBitmap(rawBmp, { resizeWidth: dw, resizeHeight: dh, resizeQuality: 'medium' });
  rawBmp.close();

  // Compute compressed local size estimate (never uploaded!)
  const estCanvas = document.createElement('canvas');
  estCanvas.width = dw;
  estCanvas.height = dh;
  const ectx = estCanvas.getContext('2d')!;
  ectx.drawImage(bitmap, 0, 0);
  const optBlob = await new Promise<Blob | null>((res) => estCanvas.toBlob(res, 'image/webp', 0.78));
  const optimizedBytes = optBlob ? optBlob.size : Math.round(dw * dh * 0.2);

  // 128x128 pixel stats (matches ml/train_kindred_onnx.py)
  const c128 = document.createElement('canvas');
  c128.width = 128;
  c128.height = 128;
  const ctx = c128.getContext('2d')!;
  ctx.drawImage(bitmap, 0, 0, 128, 128);
  const imgData = ctx.getImageData(0, 0, 128, 128).data;

  const gray = new Float32Array(128 * 128);
  let rSum = 0, gSum = 0, bSum = 0, satSum = 0;
  // Quantized color buckets for dominant palette
  const buckets = new Map<string, { n: number; r: number; g: number; b: number }>();

  for (let i = 0; i < 128 * 128; i++) {
    const r = imgData[i * 4] / 255;
    const g = imgData[i * 4 + 1] / 255;
    const b = imgData[i * 4 + 2] / 255;
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    rSum += r; gSum += g; bSum += b;
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    satSum += mx > 1e-4 ? (mx - mn) / mx : 0;

    if (i % 4 === 0) {
      const br = Math.floor(r * 5), bg = Math.floor(g * 5), bb = Math.floor(b * 5);
      const key = `${br},${bg},${bb}`;
      const cur = buckets.get(key) || { n: 0, r: 0, g: 0, b: 0 };
      cur.n++; cur.r += imgData[i * 4]; cur.g += imgData[i * 4 + 1]; cur.b += imgData[i * 4 + 2];
      buckets.set(key, cur);
    }
  }

  const N = 128 * 128;
  let lum = 0;
  for (let i = 0; i < N; i++) lum += gray[i];
  lum /= N;
  let varSum = 0;
  for (let i = 0; i < N; i++) varSum += (gray[i] - lum) ** 2;
  const contrast = Math.sqrt(varSum / N);

  // Discrete Laplacian variance (sharpness proxy)
  let lapSum = 0, lapSq = 0, lapN = 0;
  for (let y = 1; y < 127; y++) {
    for (let x = 1; x < 127; x++) {
      const idx = y * 128 + x;
      const v = -4 * gray[idx] + gray[idx - 128] + gray[idx + 128] + gray[idx - 1] + gray[idx + 1];
      lapSum += v;
      lapSq += v * v;
      lapN++;
    }
  }
  const lapMean = lapSum / lapN;
  const sharpness = lapSq / lapN - lapMean * lapMean;

  // Top 3 distinct palette hexes
  const sortedBuckets = Array.from(buckets.values()).sort((a, b) => b.n - a.n);
  const topColors = sortedBuckets.slice(0, 3).map((b) => rgbToHex(b.r / b.n, b.g / b.n, b.b / b.n));
  while (topColors.length < 3) topColors.push('#0d9488');

  // 9x8 dHash (64-bit hex matching ml/common.py)
  const c9 = document.createElement('canvas');
  c9.width = 9; c9.height = 8;
  const ctx9 = c9.getContext('2d')!;
  ctx9.drawImage(bitmap, 0, 0, 9, 8);
  const d9 = ctx9.getImageData(0, 0, 9, 8).data;
  const g9 = new Float32Array(72);
  for (let i = 0; i < 72; i++) {
    g9[i] = 0.299 * d9[i * 4] + 0.587 * d9[i * 4 + 1] + 0.114 * d9[i * 4 + 2];
  }
  let bits = 0n;
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      bits = (bits << 1n) | (g9[y * 9 + x + 1] > g9[y * 9 + x] ? 1n : 0n);
    }
  }
  const dhashHex = bits.toString(16).padStart(16, '0');

  const aspectRatio = Math.min(origWidth, origHeight) / Math.max(origWidth, origHeight);
  const qualityFlags: Tier0Result['qualityFlags'] = [];
  if (sharpness < 0.0022) qualityFlags.push({ level: 'warn', label: 'Soft focus / slight blur' });
  else qualityFlags.push({ level: 'ok', label: 'Sharp focus' });

  if (lum < 0.18) qualityFlags.push({ level: 'warn', label: 'Low light — brighter photo lifts clicks' });
  else if (lum > 0.87) qualityFlags.push({ level: 'warn', label: 'Overexposed / bright glare' });
  else qualityFlags.push({ level: 'ok', label: 'Balanced exposure' });

  if (contrast < 0.04) qualityFlags.push({ level: 'bad', label: 'Flat / solid image detected' });
  if (aspectRatio < 0.35) qualityFlags.push({ level: 'warn', label: 'Extreme banner aspect ratio' });
  if (Math.min(origWidth, origHeight) < 224) qualityFlags.push({ level: 'warn', label: 'Low-res (<224 px) estimate' });

  return {
    bitmap,
    originalBytes: blob.size,
    optimizedBytes,
    origWidth,
    origHeight,
    sharpness,
    luminance: lum,
    contrast,
    saturation: satSum / N,
    meanRgb: [rSum / N, gSum / N, bSum / N],
    paletteHex: [topColors[0], topColors[1], topColors[2]],
    aspectRatio,
    dhashHex,
    qualityFlags,
    processMs: performance.now() - t0,
  };
}

export function hammingHex64(a: string, b: string): number {
  let x = BigInt('0x' + a) ^ BigInt('0x' + b);
  let count = 0;
  while (x > 0n) {
    count += Number(x & 1n);
    x >>= 1n;
  }
  return count;
}
