"""Download curated real PetFinder starter images strictly from petfinder-ai-fur-good.

Fetches ONLY:
1) Primary images (`{PetID}-1.jpg`) for the 40 curated pets in web/public/models/shelter_catalog.json
   -> converts to tiny 224x224 WebP thumbnails (~6-10 KB each) for static CDN hosting.
2) 400 diverse Pawpularity photos (with real 12 visual flags + Pawpularity score)
   -> used for real Vision + CV ablation & FP32-vs-INT8 ONNX quantization validation!
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from PIL import Image, ImageOps

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CAT_PATH = ROOT / "web" / "public" / "models" / "shelter_catalog.json"
THUMBS_DIR = ROOT / "web" / "public" / "pets"
PAW_IMG_DIR = DATA_DIR / "paw_sample"
CUR_RAW_DIR = DATA_DIR / "curated_raw"
for d in (THUMBS_DIR, PAW_IMG_DIR, CUR_RAW_DIR):
    d.mkdir(parents=True, exist_ok=True)

KAGGLE_BIN = str(ROOT / ".venv" / "bin" / "kaggle")
ENV = os.environ.copy()
tok_path = pathlib.Path.home() / ".kaggle" / "access_token"
if tok_path.exists():
    ENV["KAGGLE_API_TOKEN"] = tok_path.read_text().strip()


def dl_one(remote_path: str, out_dir: pathlib.Path, out_name: str) -> bool:
    dest = out_dir / out_name
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    r = subprocess.run(
        [KAGGLE_BIN, "competitions", "download", "-c", "petfinder-ai-fur-good", "-f", remote_path, "-p", str(out_dir)],
        env=ENV,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        return False
    # Kaggle CLI preserves the full relative remote path under out_dir
    nested = out_dir / remote_path
    if nested.exists() and nested != dest:
        nested.rename(dest)
    base = out_dir / pathlib.Path(remote_path).name
    if base.exists() and base != dest:
        base.rename(dest)
    return dest.exists() and dest.stat().st_size > 1000


def main() -> None:
    if CAT_PATH.exists():
        catalog = json.loads(CAT_PATH.read_text())
        print(f"Downloading primary photos for {len(catalog)} curated shelter pets ...")
        ok = 0
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {
                ex.submit(dl_one, f"petfinder-adoption-prediction/train_images/{row['id']}-1.jpg", CUR_RAW_DIR, f"{row['id']}.jpg"): row
                for row in catalog
            }
            for fut in as_completed(futs):
                row = futs[fut]
                if fut.result():
                    raw_p = CUR_RAW_DIR / f"{row['id']}.jpg"
                    try:
                        im = ImageOps.exif_transpose(Image.open(raw_p)).convert("RGB")
                        im.thumbnail((320, 320), Image.Resampling.LANCZOS)
                        im.save(THUMBS_DIR / f"{row['id']}.webp", format="WEBP", quality=78, method=6)
                        ok += 1
                    except Exception as e:
                        print("  thumb err", row["id"], e)
        print(f"[OK] Curated WebP thumbnails ready: {ok}/{len(catalog)}")

    # Download 240 balanced Pawpularity images for real vision-flag + ONNX quantization validation
    paw_csv = DATA_DIR / "petfinder" / "petfinder-pawpularity-score" / "train.csv"
    if paw_csv.exists():
        paw = pd.read_csv(paw_csv)
        # Stratified sample across Pawpularity quartiles
        paw["_q"] = pd.qcut(paw["Pawpularity"], 4, labels=False)
        sample = paw.groupby("_q", group_keys=False).apply(lambda g: g.sample(n=60, random_state=42), include_groups=False)
        sample.to_csv(DATA_DIR / "paw_sample_meta.csv", index=False)
        print(f"Downloading {len(sample)} Pawpularity images for vision + ONNX validation ...")
        ok_p = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [
                ex.submit(dl_one, f"petfinder-pawpularity-score/train/{pid}.jpg", PAW_IMG_DIR, f"{pid}.jpg")
                for pid in sample["Id"].astype(str).tolist()
            ]
            for fut in as_completed(futs):
                if fut.result():
                    ok_p += 1
        print(f"[OK] Pawpularity sample downloaded: {ok_p}/{len(sample)}")


if __name__ == "__main__":
    main()
