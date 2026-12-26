/**
 * Zero-LLM Procedural Digital Advocate Card Generator (1080×1350 Shareable Poster).
 * Runs 100% locally via HTML5 Canvas — $0.00 image generation cost!
 */
import type { ShelterPet } from './ml/engines';

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function drawCover(ctx: CanvasRenderingContext2D, img: CanvasImageSource, iw: number, ih: number, x: number, y: number, w: number, h: number, r: number) {
  ctx.save();
  roundRect(ctx, x, y, w, h, r);
  ctx.clip();
  const s = Math.max(w / iw, h / ih);
  const sw = iw * s;
  const sh = ih * s;
  ctx.drawImage(img, x + (w - sw) / 2, y + (h - sh) / 2, sw, sh);
  ctx.restore();
}

function loadImg(src: string): Promise<HTMLImageElement | null> {
  return new Promise((resolve) => {
    const im = new Image();
    im.crossOrigin = 'anonymous';
    im.onload = () => resolve(im);
    im.onerror = () => resolve(null);
    im.src = src;
  });
}

export async function renderAdvocateCard(
  canvas: HTMLCanvasElement,
  userBitmap: ImageBitmap | null,
  twin: ShelterPet,
  palette: [string, string, string],
  matchPct: number,
  pledgeRM: number
): Promise<void> {
  const W = 720;
  const H = 900;
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext('2d')!;

  // Warm ivory editorial background + subtle procedural color wash from uploaded pet palette
  ctx.fillStyle = '#FAF7F2';
  ctx.fillRect(0, 0, W, H);

  const grad = ctx.createRadialGradient(W * 0.15, H * 0.12, 10, W * 0.15, H * 0.12, 420);
  grad.addColorStop(0, palette[0] + '33');
  grad.addColorStop(1, '#FAF7F200');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, H);

  const grad2 = ctx.createRadialGradient(W * 0.85, H * 0.88, 20, W * 0.85, H * 0.88, 380);
  grad2.addColorStop(0, '#0D948828');
  grad2.addColorStop(1, '#FAF7F200');
  ctx.fillStyle = grad2;
  ctx.fillRect(0, 0, W, H);

  // Outer card frame
  ctx.strokeStyle = '#D5E5E3';
  ctx.lineWidth = 3;
  roundRect(ctx, 24, 24, W - 48, H - 48, 28);
  ctx.stroke();

  // Header brand
  ctx.fillStyle = '#0D9488';
  ctx.font = '700 22px "Plus Jakarta Sans", system-ui, sans-serif';
  ctx.fillText('KAWANPAW  ·  KINDRED ADVOCATE CARD', 54, 78);

  ctx.fillStyle = '#102A2E';
  ctx.font = '700 44px Georgia, serif';
  ctx.fillText('Two paws, one runway.', 54, 134);

  // Side-by-side portraits
  const twinImg = await loadImg(`./pets/${twin.id}.webp`);
  if (userBitmap) {
    drawCover(ctx, userBitmap, userBitmap.width, userBitmap.height, 54, 168, 294, 300, 22);
  } else {
    ctx.fillStyle = '#E6F3F1';
    roundRect(ctx, 54, 168, 294, 300, 22);
    ctx.fill();
  }
  if (twinImg) {
    drawCover(ctx, twinImg, twinImg.naturalWidth, twinImg.naturalHeight, 372, 168, 294, 300, 22);
  } else {
    ctx.fillStyle = '#FDF0EB';
    roundRect(ctx, 372, 168, 294, 300, 22);
    ctx.fill();
  }

  // Center badge
  ctx.fillStyle = '#102A2E';
  roundRect(ctx, W / 2 - 64, 286, 128, 56, 28);
  ctx.fill();
  ctx.fillStyle = '#FAF7F2';
  ctx.textAlign = 'center';
  ctx.font = '700 20px "JetBrains Mono", monospace';
  ctx.fillText(`${Math.round(matchPct)}%`, W / 2, 317);
  ctx.font = '600 11px "Plus Jakarta Sans", sans-serif';
  ctx.fillStyle = '#99D5CF';
  ctx.fillText('KINDRED', W / 2, 333);
  ctx.textAlign = 'left';

  // Labels under portraits
  ctx.fillStyle = '#4B6569';
  ctx.font = '600 14px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('YOUR PET (PROCESSED LOCALLY)', 54, 495);
  ctx.fillText(`SHELTER FRIEND · ${twin.state.toUpperCase()}`, 372, 495);

  // Palette swatches
  palette.forEach((hex, idx) => {
    ctx.fillStyle = hex;
    ctx.beginPath();
    ctx.arc(64 + idx * 24, 520, 8, 0, Math.PI * 2);
    ctx.fill();
  });

  // Twin name & Care-Runway info panel
  ctx.fillStyle = '#FFFFFF';
  ctx.strokeStyle = '#E1DDD4';
  ctx.lineWidth = 2;
  roundRect(ctx, 54, 550, W - 108, 210, 20);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = '#102A2E';
  ctx.font = '700 32px Georgia, serif';
  ctx.fillText(twin.name, 80, 600);

  ctx.fillStyle = '#4B6569';
  ctx.font = '500 17px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(`${twin.breed} · ${twin.age_months} mo · ${twin.gender} · ${twin.cohort.replace(/_/g, ' ')}`, 80, 630);

  // Progress bar for Care-Runway
  const newFunded = twin.funded_rm + pledgeRM;
  const pct = Math.min(1, newFunded / Math.max(1, twin.care_runway_rm));
  ctx.fillStyle = '#F2EDE4';
  roundRect(ctx, 80, 658, W - 160, 20, 10);
  ctx.fill();
  ctx.fillStyle = '#0D9488';
  roundRect(ctx, 80, 658, Math.max(20, (W - 160) * pct), 20, 10);
  ctx.fill();

  ctx.fillStyle = '#0F766E';
  ctx.font = '700 19px "JetBrains Mono", monospace';
  ctx.fillText(`RM ${newFunded} / RM ${twin.care_runway_rm}`, 80, 712);

  ctx.fillStyle = '#4B6569';
  ctx.font = '500 15px "Plus Jakarta Sans", sans-serif';
  ctx.fillText(
    `90% Mondrian reserve: ${Math.round(twin.conformal_upper_days)} care days · +RM ${pledgeRM} pledge (simulated)`,
    80,
    738
  );

  // Footer verification stamp
  ctx.fillStyle = '#102A2E';
  ctx.font = '600 14px "JetBrains Mono", monospace';
  ctx.fillText('ZERO-LLM · ON-DEVICE ONNX · PETFINDER.MY AI FUR GOOD', 54, 816);
  ctx.fillStyle = '#D97757';
  ctx.font = '600 14px "Plus Jakarta Sans", sans-serif';
  ctx.fillText('Purely digital keepsake · Share to unlock verified sponsor matching', 54, 842);
}
