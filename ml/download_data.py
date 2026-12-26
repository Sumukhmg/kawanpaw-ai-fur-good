"""Download real competition starter data and Karlan & List (2007) RCT data.

Strictly complies with PetFinder.my AI Fur Good rules:
- Zero scraping or querying of live PetFinder.my website/app.
- Uses only official Kaggle competition files and public academic RCT replication data.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=False, text=True, capture_output=True)


def download_karlan_list() -> None:
    """Fetch Karlan & List (2007, AER) charitable giving RCT from Stanford GSB ExperimentData."""
    dest = DATA_DIR / "karlan_list_2007.csv"
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"[OK] Already present: {dest} ({dest.stat().st_size:,} bytes)")
        return

    candidates = [
        "https://raw.githubusercontent.com/gsbDBI/ExperimentData/master/Charitable/processed/charitable_data.csv",
        "https://raw.githubusercontent.com/gsbDBI/ExperimentData/master/Charitable/raw/AER%20merged.csv",
        "https://raw.githubusercontent.com/gsbDBI/ExperimentData/master/Charitable/processed/data.csv",
    ]
    # Also inspect GitHub API tree for Charitable folder so we get the exact path
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/gsbDBI/ExperimentData/git/trees/master?recursive=1",
            headers={"User-Agent": "kawanpaw-research"},
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            tree = json.loads(r.read().decode())
        char_paths = [
            item["path"]
            for item in tree.get("tree", [])
            if "charit" in item.get("path", "").lower() and item.get("type") == "blob"
        ]
        print("[GitHub] Charitable files:", char_paths)
        for p in char_paths:
            if p.lower().endswith((".csv", ".dta")):
                url = f"https://raw.githubusercontent.com/gsbDBI/ExperimentData/master/{p.replace(' ', '%20')}"
                candidates.insert(0, url)
    except Exception as e:
        print(f"[WARN] GitHub tree check failed: {e}")

    for url in candidates:
        try:
            print(f"[TRY] {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "kawanpaw-research"})
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
            if len(raw) > 500_000:
                ext = ".dta" if url.lower().endswith(".dta") else ".csv"
                out = DATA_DIR / f"karlan_list_2007{ext}"
                out.write_bytes(raw)
                print(f"[OK] Saved {out} ({len(raw):,} bytes)")
                return
        except Exception as e:
            print(f"  [MISS] {e}")
    print("[WARN] Could not auto-download Karlan & List (2007) yet.")


def check_kaggle_data() -> None:
    """List top-level files and download tabular starter files via Kaggle CLI."""
    kaggle_bin = ROOT / ".venv" / "bin" / "kaggle"
    env = os.environ.copy()
    tok_path = pathlib.Path.home() / ".kaggle" / "access_token"
    if tok_path.exists():
        env["KAGGLE_API_TOKEN"] = tok_path.read_text().strip()

    print("\n=== Checking petfinder-ai-fur-good via Kaggle CLI ===")
    res = subprocess.run(
        [str(kaggle_bin), "competitions", "files", "petfinder-ai-fur-good", "--page-size", "20"],
        env=env,
        text=True,
        capture_output=True,
    )
    print(res.stdout[:2000])
    if res.stderr:
        print("STDERR:", res.stderr[:500])

    # Attempt downloading full starter archive ONLY if small, else inspect
    pf_dir = DATA_DIR / "petfinder"
    pf_dir.mkdir(exist_ok=True)
    # Try known individual files using kaggle CLI
    for f in [
        "petfinder-adoption-prediction/train/train.csv",
        "petfinder-adoption-prediction/test/test.csv",
        "petfinder-adoption-prediction/breed_labels.csv",
        "petfinder-adoption-prediction/color_labels.csv",
        "petfinder-adoption-prediction/state_labels.csv",
        "petfinder-pawpularity-score/train.csv",
    ]:
        r = subprocess.run(
            [str(kaggle_bin), "competitions", "download", "-c", "petfinder-ai-fur-good", "-f", f, "-p", str(pf_dir)],
            env=env,
            text=True,
            capture_output=True,
        )
        print(f"  file={f} rc={r.returncode} out={r.stdout.strip()} err={r.stderr.strip()}")


if __name__ == "__main__":
    download_karlan_list()
    check_kaggle_data()
