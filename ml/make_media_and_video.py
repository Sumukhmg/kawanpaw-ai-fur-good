"""Generate KawanPaw Media Gallery assets:
- writeup/media/cover_16x9.png (1920x1080 Kaggle Writeup cover image)
- writeup/media/screenshot_*.png (captured via headless Google Chrome from live deployed app)
- writeup/media/kawanpaw_demo.mp4 (1920x1080 H.264 + AAC narrated walkthrough, <3:00!)
- writeup/media/kawanpaw_demo.srt (exact YouTube closed captions)
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import textwrap
from typing import List, Tuple

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = pathlib.Path(__file__).resolve().parent.parent
MEDIA_DIR = ROOT / "writeup" / "media"
ART_DIR = ROOT / "ml" / "artifacts"
PETS_DIR = ROOT / "web" / "public" / "pets"
CAT_PATH = ROOT / "web" / "public" / "models" / "shelter_catalog.json"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FFMPEG = "/Users/sumukhmg/.local/bin/ffmpeg"
FFPROBE = "/Users/sumukhmg/.local/bin/ffprobe"
LIVE_URL = "https://kawanpaw-live.vercel.app"

MEDIA_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR = MEDIA_DIR / "_build"
WORK_DIR.mkdir(exist_ok=True)

W, H = 1920, 1080
BG = (250, 247, 242)      # #FAF7F2
INK = (16, 42, 46)        # #102A2E
MUTED = (75, 101, 105)    # #4B6569
TEAL = (13, 148, 136)     # #0D9488
TEAL_BG = (230, 243, 241) # #E6F3F1
CORAL = (217, 119, 87)    # #D97757
CORAL_BG = (253, 240, 235)
CARD = (255, 255, 255)
BORDER = (225, 221, 212)


def load_font(size: int, bold: bool = False, serif: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    candidates = []
    if serif:
        candidates = [
            "/System/Library/Fonts/Supplemental/Georgia Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Georgia.ttf",
            "/System/Library/Fonts/NewYork.ttf",
        ]
    elif mono:
        candidates = [
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/Monaco.ttf",
        ]
    else:
        candidates = [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    for p in candidates:
        if pathlib.Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def round_paste(canvas: Image.Image, img: Image.Image, box: Tuple[int, int, int, int], radius: int = 22) -> None:
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    fitted = ImageOps.fit(img.convert("RGB"), (bw, bh), Image.Resampling.LANCZOS)
    mask = Image.new("L", (bw, bh), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, bw, bh), radius=radius, fill=255)
    canvas.paste(fitted, (x0, y0), mask)


def fit_contain(canvas: Image.Image, img: Image.Image, box: Tuple[int, int, int, int], bg=(255, 255, 255), radius: int = 18) -> None:
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle(box, radius=radius, fill=bg, outline=BORDER, width=2)
    pad = 12
    im = img.convert("RGB")
    im.thumbnail((bw - pad * 2, bh - pad * 2), Image.Resampling.LANCZOS)
    px = x0 + (bw - im.width) // 2
    py = y0 + (bh - im.height) // 2
    canvas.paste(im, (px, py))


def draw_header_bar(d: ImageDraw.ImageDraw, badge: str, title: str, step: str = "") -> None:
    d.rounded_rectangle((68, 44, 68 + max(240, len(badge) * 14 + 34), 86), radius=21, fill=TEAL_BG, outline=(185, 221, 216), width=2)
    d.text((88, 53), badge.upper(), fill=(15, 118, 110), font=load_font(20, bold=True, mono=True))
    if step:
        d.text((W - 220, 52), step, fill=MUTED, font=load_font(24, bold=True, mono=True))
    d.text((68, 102), title, fill=INK, font=load_font(54, bold=True, serif=True))


def draw_subtitle(canvas: Image.Image, caption: str) -> Image.Image:
    out = canvas.copy()
    d = ImageDraw.Draw(out, "RGBA")
    f = load_font(27, bold=False)
    lines = textwrap.wrap(caption, width=88)
    line_h = 36
    box_h = 28 + len(lines) * line_h
    y0 = H - box_h - 32
    d.rounded_rectangle((120, y0, W - 120, y0 + box_h), radius=18, fill=(16, 42, 46, 228))
    for i, ln in enumerate(lines):
        tw = d.textlength(ln, font=f)
        d.text(((W - tw) / 2, y0 + 14 + i * line_h), ln, fill=(250, 247, 242, 255), font=f)
    return out


def capture_live_screenshots() -> dict[str, pathlib.Path]:
    tabs = [
        ("kindred", f"{LIVE_URL}/"),
        ("carerunway", f"{LIVE_URL}/?tab=carerunway"),
        ("fairmatch", f"{LIVE_URL}/?tab=fairmatch"),
        ("trustshield", f"{LIVE_URL}/?tab=trustshield"),
        ("cost", f"{LIVE_URL}/?tab=cost"),
    ]
    out_paths = {}
    for name, url in tabs:
        dest = MEDIA_DIR / f"screenshot_{name}.png"
        print(f"Capturing live screenshot: {name} -> {dest.name}")
        cmd = [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--window-size=1440,900",
            "--virtual-time-budget=7000",
            f"--screenshot={dest}",
            url,
        ]
        subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)
        if dest.exists() and dest.stat().st_size > 10_000:
            out_paths[name] = dest
            print(f"  OK ({dest.stat().st_size:,} bytes)")
        else:
            print(f"  WARN: screenshot failed for {name}")
    return out_paths


def make_cover() -> pathlib.Path:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    # Decorative soft shapes
    d.ellipse((1180, -180, 2100, 740), fill=TEAL_BG)
    d.ellipse((-220, 680, 640, 1400), fill=CORAL_BG)

    # Top eyebrow
    d.rounded_rectangle((84, 96, 610, 146), radius=25, fill=TEAL_BG, outline=(185, 221, 216), width=2)
    d.text((112, 108), "PETFINDER.MY · AI FUR GOOD HACKATHON", fill=(15, 118, 110), font=load_font(22, bold=True, mono=True))

    # Big Brand Title
    d.text((84, 190), "KawanPaw", fill=INK, font=load_font(124, bold=True, serif=True))
    d.text((84, 344), "Zero-Cost Browser AI Turning", fill=INK, font=load_font(46, bold=True, serif=True))
    d.text((84, 404), "Pet Moments into Verified Care-Runways", fill=TEAL, font=load_font(44, bold=True, serif=True))

    sub = (
        "4 peer-validated ML models running 100% locally in your browser.\n"
        "Zero server GPU calls. Zero live scraping. Open-source MIT."
    )
    d.text((84, 512), sub, fill=MUTED, font=load_font(30))

    # 4 KPI cards
    kpis = [
        ("$0.00 / 1k MAU", "Browser Inference", TEAL),
        ("13.1 KB Total", "All 3 Tabular Models", INK),
        ("0.729 / 0.009", "Long-Stay AUC / ECE", CORAL),
        ("0.56% FPR", "Shelter Bot Safety", TEAL),
    ]
    kx = 84
    for val, lbl, col in kpis:
        d.rounded_rectangle((kx, 650, kx + 245, 780), radius=20, fill=CARD, outline=BORDER, width=2)
        d.text((kx + 18, 682), val, fill=col, font=load_font(23, bold=True, mono=True))
        d.text((kx + 20, 728), lbl, fill=MUTED, font=load_font(21))
        kx += 265

    # Footer pills
    d.text((84, 860), "MobileNetV3 ONNX  ·  Mondrian Conformal  ·  Karlan & List RCT  ·  BH-FDR Shield", fill=INK, font=load_font(24, bold=True))
    d.text((84, 916), "Live Demo: kawanpaw-live.vercel.app   |   EN / Bahasa Malaysia   |   MIT", fill=MUTED, font=load_font(22, mono=True))

    # Right 2x2 real PetFinder starter pet collage
    cat = json.loads(CAT_PATH.read_text()) if CAT_PATH.exists() else []
    picks = [p for p in cat if (PETS_DIR / f"{p['id']}.webp").exists()][:4]
    coords = [
        (1200, 140, 1520, 480),
        (1548, 180, 1848, 500),
        (1176, 512, 1496, 840),
        (1524, 532, 1848, 864),
    ]
    for pet, box in zip(picks, coords):
        d.rounded_rectangle((box[0] - 8, box[1] - 8, box[2] + 8, box[3] + 8), radius=30, fill=CARD, outline=BORDER, width=2)
        pim = Image.open(PETS_DIR / f"{pet['id']}.webp")
        round_paste(im, pim, box, radius=24)

    out = MEDIA_DIR / "cover_16x9.png"
    im.save(out, "PNG", optimize=True)
    print(f"Saved cover: {out} ({out.stat().st_size:,} bytes)")
    return out


def make_scene_slide(
    badge: str,
    title: str,
    step: str,
    left_img: pathlib.Path | None,
    right_img: pathlib.Path | None,
    bullets: List[str] | None = None,
    single_full: bool = False,
) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    draw_header_bar(d, badge, title, step)

    if single_full and left_img and left_img.exists():
        fit_contain(im, Image.open(left_img), (68, 188, W - 68, 922), bg=CARD, radius=22)
    elif left_img and right_img and left_img.exists() and right_img.exists():
        fit_contain(im, Image.open(left_img), (68, 194, 985, 916), bg=CARD, radius=20)
        fit_contain(im, Image.open(right_img), (1015, 194, W - 68, 916), bg=CARD, radius=20)
    elif left_img and left_img.exists() and bullets:
        fit_contain(im, Image.open(left_img), (68, 194, 1210, 916), bg=CARD, radius=20)
        d.rounded_rectangle((1240, 194, W - 68, 916), radius=22, fill=CARD, outline=BORDER, width=2)
        by = 240
        for b in bullets:
            wrapped = textwrap.wrap(b, width=30)
            d.ellipse((1272, by + 10, 1286, by + 24), fill=TEAL)
            for j, ln in enumerate(wrapped):
                d.text((1302, by + j * 36), ln, fill=INK, font=load_font(26, bold=(j == 0 and len(wrapped) == 1)))
            by += len(wrapped) * 36 + 34
    elif bullets:
        # Clean typography end / summary slide
        d.rounded_rectangle((84, 210, W - 84, 890), radius=26, fill=CARD, outline=BORDER, width=2)
        by = 278
        for b in bullets:
            d.rounded_rectangle((132, by + 6, 152, by + 26), radius=6, fill=TEAL if by % 2 == 0 else CORAL)
            d.text((178, by), b, fill=INK, font=load_font(34, bold=True))
            by += 92
    return im


def audio_duration_sec(path: pathlib.Path) -> float:
    r = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(r.stdout.strip())


def fmt_srt_ts(sec: float) -> str:
    ms = int(round(sec * 1000))
    hh = ms // 3_600_000; ms %= 3_600_000
    mm = ms // 60_000; ms %= 60_000
    ss = ms // 1000; ms %= 1000
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def build_video(shots: dict[str, pathlib.Path], cover_path: pathlib.Path) -> pathlib.Path:
    # 9 ultra-tight scenes totaling ~2:35 - 2:50 (safely under YouTube's 3:00 gate!)
    scenes: List[Tuple[str, Image.Image, str]] = [
        (
            "01_intro",
            Image.open(cover_path),
            "A lonely Donate Now button rarely sparks giving, and paid AI APIs burn more than micro-gifts raise. "
            "Meet KawanPaw: a zero-cost, browser-first fundraising engine for PetFinder.my running four validated ML models locally.",
        ),
        (
            "02_kindred_live",
            make_scene_slide(
                "Live App · 1. Kindred Studio",
                "Fresh Pet Photo to Zero-LLM Advocate Card",
                "01 / 08",
                shots.get("kindred"),
                None,
                bullets=[
                    "Drop any fresh dog or cat photo — 0 bytes uploaded",
                    "Tier-0 Canvas checks magic bytes, sharpness & dHash",
                    "MobileNetV3-Small ONNX matches real shelter friends",
                    "DuitNow QR (~1.2%) avoids 25% FPX fee trap on RM5",
                ],
            ),
            "In Kindred Studio, drop any fresh pet photo. Canvas checks security, sharpness, and dHash right on device with zero bytes uploaded. "
            "MobileNetV3 ONNX runs locally in WebAssembly, matches a real shelter friend, and renders a shareable digital Advocate Card at zero generation cost.",
        ),
        (
            "03_kindred_quant",
            make_scene_slide(
                "Validation · Honest Quantization Audit",
                "CSLS De-Hubbing & Automated FP32 Fidelity Gate",
                "02 / 08",
                ART_DIR / "fig6_kindred_csls_quant.png",
                None,
                bullets=[
                    "Dynamic INT8 (0.040) & QDQ INT8 (0.076) failed gate",
                    "Shipped verified FP32 (9.71 MB, 3.0 ms CPU)",
                    "95.2% pet-gate recall on 208 real Pawpularity photos",
                    "CSLS cut hubness skew 1.85 -> 0.90 (-51.6%)",
                ],
            ),
            "Instead of shipping broken quantization, our fidelity gate caught that dynamic and static INT8 collapsed MobileNetV3 cosine similarity to under 0.08. "
            "So we ship verified FP32 at 3 milliseconds with 95 percent pet-gate recall. CSLS de-hubbing cuts match skewness in half and boosts catalog coverage to 92.5 percent.",
        ),
        (
            "04_carerunway_live",
            make_scene_slide(
                "Live App · 2. CareRunway",
                "3.2 KB Actuarial Survival & Mondrian Reserves",
                "03 / 08",
                shots.get("carerunway"),
                None,
                bullets=[
                    "Respects real [91, 100] day censoring gap",
                    "RescuerID-disjoint 5-fold CV (5,592 groups)",
                    "Long-Stay AUC 0.7294 · ECE 0.0092 (3.2 KB JSON)",
                    "Python <-> JS parity verified to 7.4e-8",
                ],
            ),
            "Behind every card sits CareRunway, a 3.2 kilobyte discrete-time survival model respecting PetFinder's real 91-to-100-day censoring gap. "
            "Trained with RescuerID-disjoint five-fold validation, it hits 0.73 AUC and 0.009 calibration error, with exact Python to JavaScript parity.",
        ),
        (
            "05_conformal_plot",
            make_scene_slide(
                "Validation · Fair Uncertainty",
                "Mondrian Split-Conformal Coverage by Cohort",
                "04 / 08",
                ART_DIR / "fig1_mondrian_conformal.png",
                ART_DIR / "fig2_survival_calibration.png",
            ),
            "Global conformal buffers let abundant puppies mask vulnerable animals. "
            "Mondrian split-conformal calibration stratified by species, age, and injury lifts Cat Baby Healthy coverage from 85.8 to 90.0 percent and tightens reliability across all cohorts.",
        ),
        (
            "06_fairmatch_rct",
            make_scene_slide(
                "Real RCT · 3. FairMatch",
                "Karlan & List (2007, AER, N=50,083) Causal Proof",
                "05 / 08",
                ART_DIR / "fig3_karlan_list_causal.png",
                shots.get("fairmatch"),
            ),
            "FairMatch replicates Karlan and List's 50,083-donor field experiment, exposing that blanket 2x and 3x match ratios add zero significant lift over 1x. "
            "Targeting the top 20 percent via a two-part hurdle model boosts ROI by 79 percent, and a live equity slider keeps long-stay dogs visible via a two-line HTML embed.",
        ),
        (
            "07_trustshield",
            make_scene_slide(
                "Anti-Fraud · 4. TrustShield",
                "Unseen Stealth Bots Blocked · Real Shelters Safe",
                "06 / 08",
                ART_DIR / "fig5_trustshield_pr_curve.png",
                shots.get("trustshield"),
            ),
            "Corporate sponsors will not fund bot-drained pools. TrustShield audits real PetFinder duplicates and guards against unseen slow-drip stealth bots using Benjamini-Hochberg FDR control. "
            "It reaches 0.662 PR-AUC versus 0.031 naive, cutting legitimate shelter false flags from 7.8 percent down to 0.56 percent.",
        ),
        (
            "08_cost_live",
            make_scene_slide(
                "Budget Deployment · 5. Cost & Proof",
                "$0/mo at 10k MAU · $5/mo Cap at 100k MAU",
                "07 / 08",
                shots.get("cost"),
                None,
                bullets=[
                    "Tier-1 shell + all 3 tabular models = ~28 KB gzip",
                    "Cloudflare Pages: $0/mo (1k-10k), $5/mo (100k)",
                    "Naive GPU/LLM API: $55 to $3,025 every month",
                    "Full WASM runtime & simulation hooks disclosed",
                ],
            ),
            "All three tabular models total 13 kilobytes, and we openly disclose our pinned WebAssembly runtime. "
            "Static hosting stays at zero dollars per month through 10,000 monthly users and five dollars capped at 100,000 users, versus up to 3,025 dollars for server GPU APIs.",
        ),
        (
            "09_outro",
            make_scene_slide(
                "Open Source · Ready to Deploy",
                "KawanPaw — Live, Reproducible & Zero Scraping",
                "08 / 08",
                None,
                None,
                bullets=[
                    "Live Demo:   kawanpaw-live.vercel.app",
                    "GitHub (MIT): github.com/Sumukhmg/kawanpaw-ai-fur-good",
                    "Kaggle Notebook: sumukhmg35/kawanpaw-zero-cost-browser-ai-fundraising",
                    "Payment QR & sponsor pools clearly simulated for demo safety",
                    "EN / Bahasa Malaysia  ·  Offline PWA  ·  2-Line Embed Widget",
                ],
            ),
            "KawanPaw is live, open-source under MIT, completely offline-capable after first cache, with zero live scraping of PetFinder.my. "
            "Try your own pet photo at kawanpaw-live.vercel.app. Thank you for watching.",
        ),
    ]

    seg_files: List[pathlib.Path] = []
    srt_entries: List[str] = []
    t_cursor = 0.0

    for i, (name, base_img, narration) in enumerate(scenes, start=1):
        img_out = WORK_DIR / f"{name}.png"
        aiff_out = WORK_DIR / f"{name}.aiff"
        mp4_out = WORK_DIR / f"{name}.mp4"

        sub_img = draw_subtitle(base_img, narration)
        sub_img.save(img_out, "PNG")

        # Clean studio-paced narration with macOS Daniel voice
        subprocess.run(["say", "-v", "Daniel", "-r", "188", "-o", str(aiff_out), narration], check=True)
        dur = audio_duration_sec(aiff_out) + 0.32

        # Encode crisp 1080p segment with gentle fade in/out
        fade_out_st = max(0.2, dur - 0.35)
        vf = f"scale=1920:1080,format=yuv420p,fade=t=in:st=0:d=0.25,fade=t=out:st={fade_out_st:.2f}:d=0.30"
        af = "apad=pad_dur=0.32,volume=1.0"
        subprocess.run(
            [
                FFMPEG, "-y",
                "-loop", "1", "-i", str(img_out),
                "-i", str(aiff_out),
                "-t", f"{dur:.3f}",
                "-vf", vf,
                "-af", af,
                "-c:v", "libx264", "-preset", "medium", "-crf", "22", "-r", "30",
                "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2",
                "-shortest",
                str(mp4_out),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        seg_files.append(mp4_out)
        srt_entries.append(f"{i}\n{fmt_srt_ts(t_cursor)} --> {fmt_srt_ts(t_cursor + dur)}\n{narration}\n")
        print(f"  Scene {name}: {dur:.2f}s (total {t_cursor + dur:.2f}s)")
        t_cursor += dur

    concat_txt = WORK_DIR / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.resolve()}'" for p in seg_files) + "\n")

    final_mp4 = MEDIA_DIR / "kawanpaw_demo.mp4"
    subprocess.run(
        [
            FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            str(final_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    final_srt = MEDIA_DIR / "kawanpaw_demo.srt"
    final_srt.write_text("\n".join(srt_entries))

    total_dur = audio_duration_sec(final_mp4)
    print(f"\n[DONE] Video: {final_mp4} | Duration: {total_dur:.1f}s ({total_dur/60:.2f} min) | Size: {final_mp4.stat().st_size / 1e6:.2f} MB")
    print(f"[DONE] Captions: {final_srt}")
    assert total_dur < 179.0, f"Video exceeded 3:00 limit ({total_dur:.1f}s)!"
    return final_mp4


def main() -> None:
    shots = capture_live_screenshots()
    cover = make_cover()
    build_video(shots, cover)


if __name__ == "__main__":
    main()
