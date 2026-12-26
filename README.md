# 🐾 KawanPaw — Zero-Cost Browser AI Fundraising for PetFinder.my

**PetFinder.my - AI Fur Good (Kaggle Research Hackathon, 2026–2027)**  
**License:** MIT (code) · CC BY 4.0 (docs & writeup) · **Zero live scraping of PetFinder.my**

KawanPaw is a **standalone PWA + 2-line drop-in `<script>` widget** that turns any pet photo or rescue listing into a verified, milestone-backed **Care-Runway** campaign — running **four coupled, rigorously validated ML models 100% locally in the browser** at **`$0.00` inference cost per 1,000 MAU**.

## Architecture

```mermaid
flowchart LR
  U["Fresh Pet Photo / Listing"] --> T0["Tier-0 Canvas CV\nMagic Bytes · EXIF · Sharpness · dHash"]
  T0 --> K["Kindred ONNX\nMobileNetV3-Small FP32 (3 ms)\nSpecies Gate + CSLS Match"]
  T0 --> CR["CareRunway (3.2 KB JS)\nCensored Survival + Mondrian 90%"]
  K --> CARD["Zero-LLM Advocate Card\n+ Simulated DuitNow QR (~1.2% MDR)"]
  CR --> FM["FairMatch (6.9 KB JS)\nKarlan & List RCT + Equity Bandit"]
  CARD --> TS["TrustShield (3.0 KB JS)\nBH-FDR Anti-Sybil Sponsor Gate"]
  FM --> TS
  TS --> S["Verified Shelter Care-Runway\n+ Corporate Match Pool"]
```

## Verified Benchmark Summary (All Reproducible in `ml/` & `notebook/`)

| Module | Data Source | Key Metric | Browser Artifact |
|---|---|---|---|
| **CareRunway** | `petfinder-adoption-prediction` (`14,993` rows, `5,592` RescuerID-disjoint groups) | Long-Stay AUC **`0.7294`** · IBS **`0.15012`** · ECE **`0.0092`** · Worst-group conformal `84.5% → 86.6%` | `3.2 KB` JSON (Python↔JS parity `<1e-7`) |
| **FairMatch** | Karlan & List (2007, *AER*, `N=50,083`) + 3-world semi-synthetic OPE | Top-20% 1:1 ROI **`0.287×` vs `0.160×`** random · World C DR **RM 5,681 vs 3,995** (+42%), underserved `24.6% → 71.1%` | `6.9 KB` JSON |
| **TrustShield** | Real PetFinder forensics (`800` dups: `787` benign / `13` cross-rescuer) + unseen adaptive attacks `C+D` | PR-AUC **`0.662`** vs `0.031` naive · Shelter FPR **`0.56%`** vs `7.78%` naive | `3.0 KB` JSON |
| **Kindred** | `petfinder-pawpularity-score` (`n=208` real photos) + `40` curated shelter pets | Pet-gate recall **`95.2%`** (`τ=0.20`) · CSLS hubness skew `1.855 → 0.897` (**−51.6%**), coverage **`82.5% → 92.5%`** | `9.71 MB` FP32 ONNX* (`3.0 ms`) |

*\*Honest quantization audit: both dynamic INT8 (`2.59 MB`) and static QDQ INT8 (`2.64 MB`) collapsed `MobileNetV3-Small` cosine fidelity (`0.040`/`0.076`) and pet-gate recall (`0%`), so our automated gate shipped verified FP32.*

## Quickstart (Local)

```bash
# 1. Verify exact Python <-> JS numerical parity & build production static site
cd web
npm install
npm run parity
npm run build
npx vite preview --port 4173

# 2. Reproduce all ML experiments & artifacts (Python 3.12 + uv)
cd ..
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python kaggle numpy pandas scipy scikit-learn lightgbm torch torchvision onnx onnxruntime pillow matplotlib seaborn
.venv/bin/python ml/download_data.py
.venv/bin/python ml/train_carerunway.py
.venv/bin/python ml/train_fairmatch.py
.venv/bin/python ml/train_trustshield.py
.venv/bin/python ml/download_images.py
.venv/bin/python ml/train_kindred_onnx.py
.venv/bin/python ml/build_notebook.py
```

## 2-Line Drop-In PetFinder.my Widget

```html
<div data-kawanpaw-widget data-pet-id="demo-104" data-shelter="SPCA Selangor"></div>
<script src="https://kawanpaw-live.vercel.app/embed.v1.js" async></script>
```
