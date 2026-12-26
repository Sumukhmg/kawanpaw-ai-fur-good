"""Clone the user's own voice locally using F5-TTS (zero cloud upload!) and rebuild:
  - writeup/media/kawanpaw_demo.mp4 (1920x1080 H.264 + AAC, strictly < 3:00)
  - writeup/media/kawanpaw_demo.srt (exact synced closed captions)

Usage:
  .venv-tts/bin/python ml/rebuild_video_cloned_voice.py --ref my_voice.m4a [--ref-text "exact words spoken"]
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
from typing import List, Tuple

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
import make_media_and_video as mv  # noqa: E402

FFMPEG = "/Users/sumukhmg/.local/bin/ffmpeg"
FFPROBE = "/Users/sumukhmg/.local/bin/ffprobe"
MEDIA_DIR = ROOT / "writeup" / "media"
WORK_DIR = MEDIA_DIR / "_clone_build"
WORK_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR = ROOT / "ml" / "artifacts"

# Tuple: (scene_id, spoken_tts_text, subtitle_display_text)
SCENES_SPEC: List[Tuple[str, str, str]] = [
    (
        "01_intro",
        "A lonely Donate Now button rarely sparks giving. Meet Kawan Paw, a zero cost browser AI fundraising engine for Pet Finder dot M Y, running four validated machine learning models locally.",
        "A lonely Donate Now button rarely sparks giving. Meet KawanPaw: a zero-cost browser AI fundraising engine for PetFinder.my running four validated ML models locally.",
    ),
    (
        "02_kindred_live",
        "In Kindred Studio, drop any fresh pet photo. Canvas checks security and sharpness with zero bytes uploaded. Mobile Net V3 runs locally, matches a real shelter friend, and creates a free digital Advocate Card.",
        "In Kindred Studio, drop any fresh pet photo. Canvas checks security and sharpness with zero bytes uploaded. MobileNetV3 runs locally, matches a real shelter friend, and creates a free digital Advocate Card.",
    ),
    (
        "03_kindred_quant",
        "Our fidelity gate caught that dynamic and static int eight broke Mobile Net V3. So we ship verified F P thirty-two at three milliseconds, with ninety-five percent pet recall. C S L S de-hubbing cuts skewness in half.",
        "Our fidelity gate caught that dynamic and static INT8 broke MobileNetV3. So we ship verified FP32 at 3 ms with 95.2% pet-gate recall. CSLS de-hubbing cuts skewness in half.",
    ),
    (
        "04_carerunway_live",
        "Care Runway is a three kilobyte survival model respecting Pet Finder's ninety-one to one hundred day censoring gap. On Rescuer I D disjoint validation, it hits zero point seven three A U C and zero point zero zero nine error.",
        "CareRunway is a 3.2 KB survival model respecting PetFinder's [91, 100] day censoring gap. On RescuerID-disjoint CV, it hits 0.7294 AUC and 0.0092 ECE with exact Python-JS parity.",
    ),
    (
        "05_conformal_plot",
        "Global buffers let puppies mask vulnerable animals. Mondrian conformal calibration lifts Cat Baby Healthy coverage from eighty-five point eight to ninety percent across all cohorts.",
        "Global conformal buffers let puppies mask vulnerable animals. Mondrian calibration lifts Cat Baby Healthy coverage from 85.8% to 90.0% across cohorts.",
    ),
    (
        "06_fairmatch_rct",
        "Fair Match replicates Karlan and List's fifty thousand donor field trial, showing two X and three X matches add zero lift over one X. Targeting the top twenty percent boosts R O I by seventy-nine percent.",
        "FairMatch replicates Karlan & List's 50,083-donor RCT, showing 2x and 3x matches add zero extra lift over 1x. Targeting the top 20% boosts ROI by 79%, with a live equity slider.",
    ),
    (
        "07_trustshield",
        "Sponsors will not fund bot farms. Trust Shield blocks unseen stealth bots using F D R control, hitting zero point six six P R A U C while cutting shelter false flags to zero point five six percent.",
        "Sponsors won't fund bot farms. TrustShield blocks unseen stealth bots with BH-FDR control: 0.662 PR-AUC vs 0.031 naive, cutting shelter false flags from 7.8% down to 0.56%.",
    ),
    (
        "08_cost_live",
        "All three tabular models total thirteen kilobytes, with our Web Assembly runtime openly disclosed. Hosting costs zero dollars through ten thousand monthly users, and five dollars at one hundred thousand.",
        "All three tabular models total 13.1 KB, with our WASM runtime openly disclosed. Hosting is $0/mo through 10k MAU and $5/mo at 100k MAU vs up to $3,025 on GPU APIs.",
    ),
    (
        "09_outro",
        "Kawan Paw is live, open source under M I T, works offline after caching, and never scrapes Pet Finder dot M Y. Try it at kawan paw dash live dot vercel dot app. Thank you for watching.",
        "KawanPaw is live, open-source under MIT, works offline after caching, with zero live scraping of PetFinder.my. Try it at kawanpaw-live.vercel.app. Thank you for watching.",
    ),
]


def prep_reference_wav(raw_path: pathlib.Path, start_sec: float = 0.0, dur_sec: float = 11.5) -> pathlib.Path:
    """Convert any audio format -> clean 24 kHz mono WAV, <=12s (sweet spot for F5-TTS!)."""
    out = WORK_DIR / "ref_24k.wav"
    cmd = [FFMPEG, "-y"]
    if start_sec > 0:
        cmd += ["-ss", f"{start_sec:.2f}"]
    cmd += [
        "-i", str(raw_path),
        "-t", f"{dur_sec:.2f}",
        "-af", "highpass=f=80,loudnorm=I=-18:TP=-1.5:LRA=11",
        "-ac", "1", "-ar", "24000",
        str(out),
    ]
    subprocess.run(
        cmd,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(f"[OK] Prepared reference voice WAV: {out} ({mv.audio_duration_sec(out):.1f}s)")
    return out


def build_scene_images() -> dict[str, Image.Image]:
    shots = {n: MEDIA_DIR / f"screenshot_{n}.png" for n in ["kindred", "carerunway", "fairmatch", "trustshield", "cost"]}
    cover = Image.open(MEDIA_DIR / "cover_16x9.png")
    return {
        "01_intro": cover,
        "02_kindred_live": mv.make_scene_slide(
            "Live App · 1. Kindred Studio",
            "Fresh Pet Photo to Zero-LLM Advocate Card",
            "01 / 08",
            shots["kindred"],
            None,
            bullets=[
                "Drop any fresh dog or cat photo — 0 bytes uploaded",
                "Tier-0 Canvas checks magic bytes, sharpness & dHash",
                "MobileNetV3-Small ONNX matches real shelter friends",
                "DuitNow QR (~1.2%) avoids 25% FPX fee trap on RM5",
            ],
        ),
        "03_kindred_quant": mv.make_scene_slide(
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
        "04_carerunway_live": mv.make_scene_slide(
            "Live App · 2. CareRunway",
            "3.2 KB Actuarial Survival & Mondrian Reserves",
            "03 / 08",
            shots["carerunway"],
            None,
            bullets=[
                "Respects real [91, 100] day censoring gap",
                "RescuerID-disjoint 5-fold CV (5,592 groups)",
                "Long-Stay AUC 0.7294 · ECE 0.0092 (3.2 KB JSON)",
                "Python <-> JS parity verified to 7.4e-8",
            ],
        ),
        "05_conformal_plot": mv.make_scene_slide(
            "Validation · Fair Uncertainty",
            "Mondrian Split-Conformal Coverage by Cohort",
            "04 / 08",
            ART_DIR / "fig1_mondrian_conformal.png",
            ART_DIR / "fig2_survival_calibration.png",
        ),
        "06_fairmatch_rct": mv.make_scene_slide(
            "Real RCT · 3. FairMatch",
            "Karlan & List (2007, AER, N=50,083) Causal Proof",
            "05 / 08",
            ART_DIR / "fig3_karlan_list_causal.png",
            shots["fairmatch"],
        ),
        "07_trustshield": mv.make_scene_slide(
            "Anti-Fraud · 4. TrustShield",
            "Unseen Stealth Bots Blocked · Real Shelters Safe",
            "06 / 08",
            ART_DIR / "fig5_trustshield_pr_curve.png",
            shots["trustshield"],
        ),
        "08_cost_live": mv.make_scene_slide(
            "Budget Deployment · 5. Cost & Proof",
            "$0/mo at 10k MAU · $5/mo Cap at 100k MAU",
            "07 / 08",
            shots["cost"],
            None,
            bullets=[
                "Tier-1 shell + all 3 tabular models = ~28 KB gzip",
                "Cloudflare Pages: $0/mo (1k-10k), $5/mo (100k)",
                "Naive GPU/LLM API: $55 to $3,025 every month",
                "Full WASM runtime & simulation hooks disclosed",
            ],
        ),
        "09_outro": mv.make_scene_slide(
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
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="Path to 10-30s clip of your own voice")
    ap.add_argument("--ref-text", default="", help="Exact transcript of your clip (auto-transcribed if blank)")
    ap.add_argument("--start-sec", type=float, default=0.0, help="Start offset inside reference audio")
    ap.add_argument("--dur-sec", type=float, default=11.5, help="Duration of reference clip (<=12s recommended)")
    ap.add_argument("--speed", type=float, default=1.08, help="Speech speed factor (default 1.08 to stay <3:00)")
    args = ap.parse_args()

    ref_raw = pathlib.Path(args.ref).expanduser().resolve()
    if not ref_raw.exists():
        raise FileNotFoundError(f"Voice sample not found: {ref_raw}")

    ref_wav = prep_reference_wav(ref_raw, start_sec=args.start_sec, dur_sec=args.dur_sec)
    print("Loading F5-TTS locally (weights cached on disk)...")
    import soundfile as sf
    import torch
    import torchaudio

    # Bypass torchcodec dylib requirement on macOS by routing torchaudio.load/save through soundfile
    def _sf_load(path, *a, **kw):
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T), sr

    def _sf_save(path, tensor, sr, *a, **kw):
        arr = tensor.detach().cpu().numpy()
        if arr.ndim == 2:
            arr = arr.T
        sf.write(str(path), arr, sr)

    torchaudio.load = _sf_load
    torchaudio.save = _sf_save
    from f5_tts.api import F5TTS

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")
    tts = F5TTS(device=device)

    scene_imgs = build_scene_images()
    wav_paths: List[pathlib.Path] = []
    total_audio = 0.0

    for name, spoken_text, sub_text in SCENES_SPEC:
        out_wav = WORK_DIR / f"{name}.wav"
        print(f"Synthesizing {name}...", flush=True)
        tts.infer(
            ref_file=str(ref_wav),
            ref_text=args.ref_text,
            gen_text=spoken_text,
            file_wave=str(out_wav),
            nfe_step=16,
            speed=args.speed,
            remove_silence=True,
        )
        d = mv.audio_duration_sec(out_wav)
        total_audio += d
        wav_paths.append(out_wav)
        print(f"  -> {d:.2f}s (audio total {total_audio:.2f}s)", flush=True)

    # Auto-tempo safety if total slightly exceeds 174s so YouTube always displays <= 2:57!
    pad_each = 0.28
    est_total = total_audio + pad_each * len(SCENES_SPEC)
    tempo = 1.0
    if est_total > 175.0:
        tempo = min(1.30, est_total / 170.0)
        print(f"[AUTO-PACE] Total {est_total:.1f}s > 175s -> applying crisp {tempo:.3f}x atempo (pitch-preserved)")

    seg_files: List[pathlib.Path] = []
    srt_entries: List[str] = []
    t_cursor = 0.0

    for i, ((name, _spoken, sub_text), wav_p) in enumerate(zip(SCENES_SPEC, wav_paths), start=1):
        img_out = WORK_DIR / f"{name}.png"
        mv.draw_subtitle(scene_imgs[name], sub_text).save(img_out, "PNG")

        raw_d = mv.audio_duration_sec(wav_p) / tempo
        dur = raw_d + pad_each
        mp4_out = WORK_DIR / f"{name}.mp4"
        fade_out_st = max(0.2, dur - 0.30)
        vf = f"scale=1920:1080,format=yuv420p,fade=t=in:st=0:d=0.22,fade=t=out:st={fade_out_st:.2f}:d=0.26"
        af_parts = [f"atempo={tempo:.4f}"] if tempo != 1.0 else []
        af_parts += ["loudnorm=I=-16:TP=-1.5:LRA=11", f"apad=pad_dur={pad_each:.2f}"]
        af = ",".join(af_parts)

        subprocess.run(
            [
                FFMPEG, "-y",
                "-loop", "1", "-i", str(img_out),
                "-i", str(wav_p),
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
        srt_entries.append(f"{i}\n{mv.fmt_srt_ts(t_cursor)} --> {mv.fmt_srt_ts(t_cursor + dur)}\n{sub_text}\n")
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

    total_dur = mv.audio_duration_sec(final_mp4)
    print(f"\n[DONE] Cloned-voice video: {final_mp4} | {total_dur:.1f}s ({total_dur/60:.2f} min) | {final_mp4.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
