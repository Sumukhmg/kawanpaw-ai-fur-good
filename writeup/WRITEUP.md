# KawanPaw: Zero-Cost Browser AI Turning Pet Moments into Verified Care-Runways

**Team:** Solo (`sumukhmg35`) · **License:** MIT (code) · CC BY 4.0 (docs)  
**Compliance:** Purely digital · **Zero live scraping** of PetFinder.my · No physical merch/logistics

---

## The Problem
Overworked shelters and independent rescuers lose donors to two failures: **a lonely "Donate Now" button fails to spark giving**, and **scam mistrust** (recycled photos, fake bills, bot-drained match pools) keeps corporate sponsors away. Worse, paid LLM/vision APIs cost more to run than micro-donations raise.

**KawanPaw** (*kawan* = friend in Malay) is a standalone PWA **and** 2-line drop-in `<script>` widget for PetFinder.my that runs **four coupled, validated ML models 100% locally in the browser** at **`$0.00` inference cost per 1,000 MAU**.

---

## Who Pays & How Money Reaches Shelters (Simulation Disclosure)
KawanPaw monetizes **both sides** without guilt banners or physical goods:
1. **Pet Owners (B2C Digital Keepsakes, RM10–RM25 / \$2–\$5):** Upload a fresh pet photo → instant local match to a real PetFinder.my shelter kindred spirit → downloadable zero-LLM procedural **Advocate Card (PNG)**. We route Malaysians through **DuitNow QR (~1.2% MDR)** rather than fixed-fee rails (e.g., Billplz FPX RM1.25 flat wipes out **25%** of an RM5 tip; Stripe MY `3%+RM1` wipes out **23%**).
2. **Corporate Sponsors & CSR Pools (B2B Verified Matching):** Brands already fund 1:1–3:1 matching drives and pet-care CPA leads. KawanPaw maximizes **donor dollars raised per sponsor ringgit** while quarantining bot/Sybil claims before payout.
3. **Money Flow & Disclosures:** **Simulated hooks** in this live demo: DuitNow QR payment receipt, RM2.00 corporate match multiplier, and live bot-attack stream. In production, funds flow via registered-NGO payment webhooks (note: under Malaysian **LHDN Section 44(6)**, tax-exempt receipts require donor name, NRIC/passport & address and apply only to registered NGOs, not solo rescuers) with a hard cap per donor/day and `T+7` fraud holdback.

---

## The Four ML Modules & Honest Validation

### 1. CareRunway — Censored Survival & Mondrian Conformal Reserves (`3.2 KB` JSON)
Trained on **`petfinder-adoption-prediction/train.csv`** (`14,993` listings, `5,595` unique `RescuerID`s) — *not* a cliché `0.41 QWK` classifier.
- **Leakage & Censoring Hygiene:** Audited `Description` and scrubbed **`1,649` rows (11.0%)** containing post-outcome tokens (`adopted`, `reserved`, `rehomed`, `deceased`, `closed`). Grouped CV uses **`StratifiedGroupKFold(n_splits=5)` by `Union-Find(RescuerID ∪ exact-description cluster)`** (`5,592` components) so high-volume shelters (top 1% = `25.37%` of listings!) never leak. Four discrete-time hazards explicitly respect PetFinder's **`[91, 100]` day censoring gap**.
- **5-Fold Grouped CV Results:**
  - `M0 Kaplan-Meier`: IBS `0.16428`, Long-Stay AUC `0.4997`
  - **`M1 Browser Student (L2-Logistic, 3.2 KB)`**: IBS **`0.15012`**, Long-Stay AUC **`0.7294`**, Brier `0.17475`, **ECE `0.0092`**
  - `M2 LightGBM Cold-Start`: IBS `0.14655`, Long-Stay AUC `0.7501`, ECE `0.0090`
  - `M3 LightGBM Full (+RescuerVol + TF-IDF SVD)`: IBS `0.15315`, AUC `0.7356`, **ECE `0.1181`** — *adding shelter volume worsened calibration 13× on unseen rescuers!*
- **Leave-One-State-Out OOD:** Selangor `0.718`, KL `0.736`, Penang `0.718`, Johor `0.669`, Perak `0.605` (transparently flagging smaller-state shift).
- **Mondrian Split-Conformal (90% target):** Stratified by `Type × AgeBin × HealthBin`, lifting `Cat_Baby_Healthy` coverage **`85.8% → 90.0%`** and worst-group coverage **`84.5% → 86.6%`** while eliminating over-buffering on adult cohorts. Tail sensitivity ($T_{\max}$ = `120 / 180 / 365`d) yields median goals of `RM 711 / RM 791 / RM 1,010`.
- **Exact Python↔JS Parity:** Verified across 25 real pets (`max |Δ hazard| = 7.42×10⁻⁸`, `max |Δ exp_days| = 7.59×10⁻⁶`).

### 2. FairMatch — Real RCT Causal Uplift & Fairness Bandit (`6.9 KB` JSON)
- **Real RCT Data (Karlan & List 2007, *AER*, `N=50,083`):** Replicates the landmark natural field experiment: Control `1.79%` → Match `2.20%` (`+0.42 pp`, 95% CI `[+0.15, +0.67]`), dollars/invite `$0.813 → $0.967` (`+$0.154`). **Crucial honest result:** `2:1` vs `1:1` (`+$0.089`, `z=0.72`) and `3:1` vs `1:1` (`+$0.001`, `z=0.01`) add **no significant lift** — blanket 3:1 wastes sponsor money! Switching from raw-amount Ridge (`Qini = -0.1044`) to a **two-part hurdle ranker** achieved **`Qini = +0.0647`**, giving Top-20% targeted 1:1 matches **`+$76.5/1k` (ROI `0.287×`) vs `+$30.9/1k` (`0.160×`) random (+79% ROI)**.
- **External Validity Limit:** 2005 US direct-mail prior donors ≠ 2027 Malaysian digital donors; live adaptation uses a **Primal-Dual Fairness-Constrained Contextual Bandit** evaluated on a clearly labeled **semi-synthetic benchmark** (3 shifted behavioral worlds, non-circular reward, DM/IPS/SNIPS/**DR OPE**). On *World C (Sponsor Match Day)*, FairMatch raises **RM 5,681/1k sessions vs RM 3,995 Greedy-Cute (+42%)** while boosting underserved senior/injured/long-stay exposure **`24.6% → 71.1%`**.

### 3. TrustShield — Real Duplicate Forensics & BH-FDR Bot Gate (`3.0 KB` JSON)
- **Real PetFinder Forensics (`14,993` rows):** Found `800` exact-duplicate descriptions (`265` clusters): **`787` benign same-rescuer re-listings**, **`13` cross-`RescuerID` clones (`6` clusters)**, and **`3,428` benign littermate listings (`Quantity > 1`)**.
- **Adaptive Attack Holdout (2.5% fraud, heavily overlapping):** Trained on Burst Sybil + Duplicate Farm (`A+B`); tested on **unseen slow-drip stealth & collusive rings (`C+D`)** with shared NATs & shelter templates.
  - Naive rule: `PR-AUC 0.031`, Recall `9.2%`, **shelter false-flag `7.78%`**
  - Isolation Forest: `PR-AUC 0.403`, `ROC-AUC 0.936`, Recall@1%FPR `36.4%`
  - **TrustShield LR + BH-FDR@10%:** **`PR-AUC 0.662` (21× naive!)**, **`ROC-AUC 0.972`**, **`Recall@1%FPR 60.8%`**, precision **`87.4%`**, **shelter littermate FPR `0.56%` (14× safer!)**

### 4. Kindred — Honest ONNX Audit & CSLS De-Hubbing (`9.71 MB` FP32 Verified)
- **Quantization Fidelity Gate (crucial catch!):** Dynamic INT8 (`2.59 MB`) and Static QDQ INT8 (`2.64 MB`, 64-img calibrated) **collapsed** `MobileNetV3-Small` cosine similarity (`0.040` / `0.076`) and pet-gate recall (`0%`) due to `HardSwish` + Squeeze-Excite sensitivity. Rather than ship broken quantization, we deploy **verified FP32 (`9.71 MB`, `3.0 ms` local inference)** achieving **`95.2%` pet-gate recall** (`τ=0.20`) on `208` real `petfinder-pawpularity-score` photos while cleanly rejecting non-pets.
- **CSLS De-Hubbing (`208` queries → `40` real gallery pets):** Slashed hubness skewness **`1.855 → 0.897` (−51.6%)**, cut single-pet monopoly `27 → 17`, and lifted catalog coverage **`82.5% → 92.5%`**.
- **Honest Negative Result:** At `n=208` Pawpularity images, visual embeddings overfit regression (`RMSE 19.12` vs mean `18.43`), so we **do not** deploy a Pawpularity predictor.

---

## Monthly Unit Economics & Operating Cost (Per 1,000 MAU)

*Architecture: Static CDN (Cloudflare Pages) + Tier-1 pure JS (`28 KB` gzip shell + `13.1 KB` models) + lazy Service-Worker-cached Tier-2 ONNX (`9.71 MB`) + pinned `ort-wasm` (`14 MB` raw / `~3.8 MB` gz, **disclosed openly**). Optional Cloudflare Worker/D1/Turnstile micro-ledger stays `$0` through 10k MAU, `$5/mo` cap at 100k MAU.*

| Scale | KawanPaw Infra & Inference | Naive GPU/LLM API | Est. Net Raised (Base: 2% B2C @ RM15 + RM0.55/MAU sponsor*) | Infra % of Gross |
|---|---:|---:|---:|---:|
| **1,000 MAU** | **$0.00/mo** (RM 0) | ~$55/mo (RM 248) | **RM 846** (\$188) | **0.00%** |
| **10,000 MAU** | **$0.00/mo** (RM 0) | ~$325/mo (RM 1,463) | **RM 8,464** (\$1,881) | **0.00%** |
| **100,000 MAU** | **$5.00/mo** (RM 22.50) | ~$3,025/mo (RM 13,613) | **RM 84,618** (\$18,804) | **0.03%** |

*FX planning rate: USD 1 = RM 4.50; DuitNow QR ~1.2% MDR deducted. Sensitivity (1k MAU): Bear 0.5% B2C → net RM 624; Bull 4.0% B2C → net RM 1,143.*

---

## Key Limitations & Next Steps
1. **Online pilot needed:** Real Malaysian e-wallet donation logs don't exist publicly; first PetFinder.my pilot should run an `ε`-greedy A/B on simulated vs live DuitNow webhooks to validate transfer from Karlan & List (2007).
2. **FP32 vision payload:** Future work should apply quantization-aware training (QAT) or swap in `EfficientNet-Lite` to achieve a verified `<3 MB` INT8 graph.
3. **Production anti-abuse:** Pair the client-side `TrustShield` pre-screen with Cloudflare Turnstile + server-side D1 idempotency keys & NGO KYC verification.

**Links:** Live Demo: https://kawanpaw-live.vercel.app · GitHub Repo (MIT): https://github.com/Sumukhmg/kawanpaw-ai-fur-good · Public Kaggle Notebook: https://www.kaggle.com/code/sumukhmg35/kawanpaw-zero-cost-browser-ai-fundraising · YouTube Walkthrough (≤3 min): *`<UPLOAD writeup/media/kawanpaw_demo.mp4 AND PASTE URL>`*
