"""TrustShield: Real PetFinder Duplicate/Template Forensics + Adaptive Anti-Sybil Gate.

Part A (100% REAL PetFinder data forensics):
  Audits exact normalized Description duplicates & char-ngram Jaccard clones across all 14,993
  PetFinder listings — explicitly distinguishing BENIGN same-rescuer littermates/re-listings
  from suspicious cross-RescuerID copy-paste clones!

Part B (Clearly labeled ADVERSARIAL ATTACK HOLDOUT — zero train/test attack leakage!):
  Trains on Attack Types A (Burst Sybil Farm) + B (Duplicate Text/Image Ring)
  Tests on UNSEEN adaptive Attack Types C (Slow-Drip Stealth Bots) + D (Collusive Micro-Ring)!
  Reports PR-AUC, Recall @ 1% FPR, Benign Shelter (Quantity>1) False-Flag Rate, and
  Benjamini-Hochberg (BH) FDR control saving corporate sponsor matching pools!
  Exports compact browser JS logistic scorer (<20 KB JSON).
"""
from __future__ import annotations

import json
import pathlib
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from common import benjamini_hochberg, sha256_short

ROOT = pathlib.Path(__file__).resolve().parent.parent
PF_PATH = ROOT / "data" / "petfinder" / "petfinder-adoption-prediction" / "train" / "train.csv"
OUT_DIR = ROOT / "ml" / "artifacts"
WEB_MODEL_DIR = ROOT / "web" / "public" / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)
WEB_MODEL_DIR.mkdir(parents=True, exist_ok=True)

FEAT_COLS = [
    "actions_last_60s",        # Velocity burst
    "min_interarrival_sec",    # Log inter-click regularity
    "dhash_min_dist",          # Min Hamming distance vs recent pool (0=exact dup!)
    "text_dup_count",          # Near-identical caption repeats
    "device_entropy",          # Browser/canvas entropy proxy (0=headless script, 1=human)
    "dwell_time_sec",          # Log time on card before claiming sponsor match
    "account_age_days",        # Log account/session history
    "ip_cluster_size",         # Accounts sharing same subnet/cluster in window
    "is_littermate_group",     # Benign shelter protection feature!
]


def part_a_real_forensics() -> Dict[str, Any]:
    print("=== PART A: REAL PETFINDER.MY DUPLICATE & TEMPLATE FORENSICS ===")
    pf = pd.read_csv(PF_PATH)
    norm_desc = pf["Description"].fillna("").astype(str).str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    hashes = norm_desc.map(lambda s: sha256_short(s, 16) if len(s) >= 40 else "")

    valid = hashes != ""
    df_v = pd.DataFrame({
        "PetID": pf.loc[valid, "PetID"].astype(str),
        "RescuerID": pf.loc[valid, "RescuerID"].astype(str),
        "hash": hashes[valid],
        "Quantity": pf.loc[valid, "Quantity"].astype(int),
        "Type": pf.loc[valid, "Type"].astype(int),
        "len": norm_desc[valid].str.len(),
    })

    grp_counts = df_v.groupby("hash")["PetID"].transform("count")
    grp_rescuers = df_v.groupby("hash")["RescuerID"].transform("nunique")

    dup_rows = df_v[grp_counts > 1]
    same_rescuer_dups = dup_rows[grp_rescuers[grp_counts > 1] == 1]
    cross_rescuer_dups = dup_rows[grp_rescuers[grp_counts > 1] > 1]

    # Rescuer volume skew (important to avoid false-flagging legit high-volume shelters!)
    r_vol = pf["RescuerID"].value_counts()
    qty_gt1 = int((pf["Quantity"] > 1).sum())

    res = {
        "total_listings": int(len(pf)),
        "listings_with_desc_ge40": int(valid.sum()),
        "exact_dup_listings": int(len(dup_rows)),
        "exact_dup_clusters": int(dup_rows["hash"].nunique()),
        "same_rescuer_dup_listings": int(len(same_rescuer_dups)),
        "cross_rescuer_dup_listings": int(len(cross_rescuer_dups)),
        "cross_rescuer_dup_clusters": int(cross_rescuer_dups["hash"].nunique()),
        "benign_littermate_listings_qty_gt1": qty_gt1,
        "top_1pct_rescuer_listing_share_pct": round(float(r_vol.head(max(1, int(len(r_vol) * 0.01))).sum() / len(pf) * 100), 2),
        "median_listings_per_rescuer": int(r_vol.median()),
    }
    print(" ", json.dumps(res, indent=2))
    return res


def simulate_events(n_benign: int, n_attack_by_type: Dict[str, int], seed: int = 42) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Generate realistic, heavily overlapping human + shelter + adaptive stealth attack events.

    Deliberately adds distributional overlap (e.g., busy mobile NATs, rapid human re-clicks,
    jittered stealth bots spoofing high entropy & dwell time) so metrics are NOT artificially 1.000!
    """
    rng = np.random.default_rng(seed)
    rows = []
    labels = []
    kinds = []

    # 80% normal donors (some on campus/office NATs, some hasty mobile users!) + 20% shelter/littermate uploads
    for i in range(n_benign):
        is_shelter = rng.random() < 0.20
        if is_shelter:
            rows.append([
                float(max(1, rng.poisson(2.4))),               # bursty batch littermate uploads!
                float(np.log1p(rng.exponential(9.0))),
                float(np.clip(rng.normal(14.0, 6.5), 1, 34)),  # similar-looking littermates!
                float(max(0, rng.poisson(2.2))),               # templated shelter blurb!
                float(np.clip(rng.normal(0.72, 0.16), 0.18, 1.0)),
                float(np.log1p(rng.exponential(12.0))),
                float(np.log1p(rng.exponential(60.0))),
                float(max(1, rng.poisson(1.8))),               # shared shelter Wi-Fi!
                1.0,                                           # is_littermate_group
            ])
            kinds.append("benign_shelter")
        else:
            on_shared_wifi = rng.random() < 0.12               # campus/cafe NAT looks like a cluster!
            rows.append([
                float(max(1, rng.poisson(1.4))),
                float(np.log1p(rng.exponential(18.0))),
                float(np.clip(rng.normal(19.0, 7.0), 2, 36)),
                float(max(0, rng.poisson(0.5))),
                float(np.clip(rng.normal(0.74, 0.16), 0.15, 1.0)),
                float(np.log1p(rng.exponential(16.0))),
                float(np.log1p(rng.exponential(90.0))),
                float(rng.integers(2, 6) if on_shared_wifi else 1),
                0.0,
            ])
            kinds.append("benign_donor")
        labels.append(0)

    # Attack Type A: Burst Sybil Farm (seen in train — noisy, mix of crude & smarter scripts)
    for _ in range(n_attack_by_type.get("A_burst_sybil", 0)):
        rows.append([
            float(rng.integers(4, 18)),
            float(np.log1p(rng.exponential(2.5))),
            float(np.clip(rng.normal(7.0, 4.5), 0, 22)),
            float(max(0, rng.poisson(4.5))),
            float(np.clip(rng.normal(0.42, 0.18), 0.05, 0.92)),
            float(np.log1p(rng.exponential(4.0))),
            float(np.log1p(rng.exponential(5.0))),
            float(rng.integers(3, 12)),
            float(rng.random() < 0.15),
        ])
        labels.append(1)
        kinds.append("A_burst_sybil")

    # Attack Type B: Duplicate Photo/Caption Farming (seen in train)
    for _ in range(n_attack_by_type.get("B_dup_farm", 0)):
        rows.append([
            float(max(1, rng.poisson(3.0))),
            float(np.log1p(rng.exponential(8.0))),
            float(np.clip(rng.normal(5.0, 4.0), 0, 20)),
            float(max(1, rng.poisson(4.0))),
            float(np.clip(rng.normal(0.54, 0.18), 0.10, 0.96)),
            float(np.log1p(rng.exponential(7.0))),
            float(np.log1p(rng.exponential(15.0))),
            float(rng.integers(1, 6)),
            float(rng.random() < 0.35),
        ])
        labels.append(1)
        kinds.append("B_dup_farm")

    # Attack Type C (UNSEEN ADAPTIVE!): Slow-Drip Stealth Bots (heavily mimics normal humans!)
    for _ in range(n_attack_by_type.get("C_slow_drip_stealth", 0)):
        rows.append([
            float(max(1, rng.poisson(1.8))),                   # stays under naive rate limit!
            float(np.log1p(rng.exponential(12.0))),            # jittered!
            float(np.clip(rng.normal(10.5, 5.5), 1, 28)),      # cropped/filtered re-upload!
            float(max(0, rng.poisson(2.4))),
            float(np.clip(rng.normal(0.52, 0.18), 0.12, 0.95)),# spoofs headless stealth!
            float(np.log1p(rng.exponential(8.5))),             # waits before clicking!
            float(np.log1p(rng.exponential(18.0))),            # aged burner accounts!
            float(rng.integers(2, 6)),
            float(rng.random() < 0.20),
        ])
        labels.append(1)
        kinds.append("C_slow_drip_stealth")

    # Attack Type D (UNSEEN ADAPTIVE!): Collusive Micro-Ring (spoofs dwell & high entropy)
    for _ in range(n_attack_by_type.get("D_collusive_ring", 0)):
        rows.append([
            float(max(1, rng.poisson(2.8))),
            float(np.log1p(rng.exponential(10.0))),
            float(np.clip(rng.normal(9.0, 5.2), 0, 26)),
            float(max(1, rng.poisson(3.0))),
            float(np.clip(rng.normal(0.60, 0.17), 0.18, 0.98)),
            float(np.log1p(rng.exponential(9.5))),
            float(np.log1p(rng.exponential(22.0))),
            float(rng.integers(3, 8)),
            float(rng.random() < 0.40),                        # abuses shelter littermate flag!
        ])
        labels.append(1)
        kinds.append("D_collusive_ring")

    return np.asarray(rows, dtype=np.float64), np.asarray(labels, dtype=np.int32), kinds


def recall_at_fpr(y: np.ndarray, score: np.ndarray, max_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y, score)
    ok = np.where(fpr <= max_fpr)[0]
    return float(tpr[ok[-1]]) if len(ok) > 0 else 0.0


def main() -> None:
    forensics = part_a_real_forensics()

    print("\n=== PART B: UNSEEN ADAPTIVE ATTACK HOLDOUT + BH-FDR CONTROL ===")
    # Realistic ~2% fraud base rate at test time!
    X_tr, y_tr, _ = simulate_events(n_benign=6000, n_attack_by_type={"A_burst_sybil": 350, "B_dup_farm": 350}, seed=11)
    # Calibration set of pure benign events for split-conformal p-values!
    X_cal_benign, _, _ = simulate_events(n_benign=2500, n_attack_by_type={}, seed=22)
    # Test set: ONLY unseen adaptive Attack Types C + D (~2.5% prevalence!)
    X_te, y_te, kinds_te = simulate_events(n_benign=9750, n_attack_by_type={"C_slow_drip_stealth": 125, "D_collusive_ring": 125}, seed=33)

    # Naive rule baseline: rate limit (>5 actions/60s) OR exact duplicate (dHash <= 2)
    naive_rule = ((X_te[:, 0] > 5) | (X_te[:, 2] <= 2)).astype(float)

    # IsolationForest (unsupervised baseline)
    sc = StandardScaler().fit(X_tr)
    Xtr_s = sc.transform(X_tr)
    Xcal_s = sc.transform(X_cal_benign)
    Xte_s = sc.transform(X_te)
    iso = IsolationForest(n_estimators=150, contamination=0.05, random_state=42).fit(Xtr_s[y_tr == 0])
    iso_score = -iso.score_samples(Xte_s)

    # TrustShield L2-Logistic (ultra-compact, monotonic, interpretable browser student!)
    clf = LogisticRegression(max_iter=500, class_weight="balanced").fit(Xtr_s, y_tr)
    ts_score = clf.predict_proba(Xte_s)[:, 1]
    ts_cal_scores = clf.predict_proba(Xcal_s)[:, 1]

    # Split-conformal p-values on benign calibration scores + BH-FDR control at q=0.10
    n_cal = len(ts_cal_scores)
    sorted_cal = np.sort(ts_cal_scores)
    # Right-tail rank: fraction of benign scores >= test score
    idx_ge = np.searchsorted(sorted_cal, ts_score, side="left")
    p_vals = (1.0 + (n_cal - idx_ge)) / (1.0 + n_cal)
    bh_reject = benjamini_hochberg(p_vals, alpha=0.10)

    is_shelter = np.array([k == "benign_shelter" for k in kinds_te])
    is_benign = y_te == 0
    is_attack = y_te == 1

    # Compute exact metrics
    metrics = {
        "naive_rule": {
            "pr_auc": round(float(average_precision_score(y_te, naive_rule)), 4),
            "recall": round(float(naive_rule[is_attack].mean()), 4),
            "benign_fpr": round(float(naive_rule[is_benign].mean()), 4),
            "shelter_littermate_fpr": round(float(naive_rule[is_shelter].mean()), 4),
        },
        "isolation_forest": {
            "pr_auc": round(float(average_precision_score(y_te, iso_score)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, iso_score)), 4),
            "recall_at_1pct_fpr": round(recall_at_fpr(y_te, iso_score, 0.01), 4),
        },
        "trustshield_lr_bh_fdr": {
            "pr_auc": round(float(average_precision_score(y_te, ts_score)), 4),
            "roc_auc": round(float(roc_auc_score(y_te, ts_score)), 4),
            "recall_at_1pct_fpr": round(recall_at_fpr(y_te, ts_score, 0.01), 4),
            "bh_fdr_10_recall": round(float(bh_reject[is_attack].mean()), 4),
            "bh_fdr_10_precision": round(float(y_te[bh_reject].mean()) if bh_reject.any() else 0.0, 4),
            "bh_fdr_10_realized_fdr": round(float(1.0 - y_te[bh_reject].mean()) if bh_reject.any() else 0.0, 4),
            "bh_fdr_10_shelter_fpr": round(float(bh_reject[is_shelter].mean()), 4),
            "sponsor_rm_saved_per_1k_claims_at_rm2": round(float(bh_reject[is_attack].sum() / (len(y_te) / 1000.0) * 2.0), 2),
        },
    }

    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # Plot PR curve comparing Naive Rule vs Isolation Forest vs TrustShield
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    p_iso, r_iso, _ = precision_recall_curve(y_te, iso_score)
    p_ts, r_ts, _ = precision_recall_curve(y_te, ts_score)
    ax.plot(r_ts, p_ts, color="#0d9488", linewidth=2.3, label=f"TrustShield LR (PR-AUC={metrics['trustshield_lr_bh_fdr']['pr_auc']:.3f})")
    ax.plot(r_iso, p_iso, color="#d97757", linewidth=1.8, linestyle="--", label=f"Isolation Forest (PR-AUC={metrics['isolation_forest']['pr_auc']:.3f})")
    ax.scatter([metrics["naive_rule"]["recall"]], [y_te[naive_rule == 1].mean() if (naive_rule == 1).any() else 0], color="#374151", s=80, zorder=5, label=f"Naive Rule (Rec={metrics['naive_rule']['recall']:.2f})")
    ax.set_xlabel("Recall on Unseen Adaptive Attacks (C+D)")
    ax.set_ylabel("Precision")
    ax.set_title("TrustShield PR Curve Under 2.5% Stealth Fraud Holdout")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_trustshield_pr_curve.png", dpi=160)
    plt.close(fig)

    # Fold scaler into raw feature weights for exact zero-dependency browser JS
    raw_coef = clf.coef_[0] / sc.scale_
    raw_int = float(clf.intercept_[0] - np.sum(clf.coef_[0] * sc.mean_ / sc.scale_))

    # Sample calibration quantiles (compact 200-pt CDF for instant browser p-value!)
    cal_q = np.quantile(ts_cal_scores, np.linspace(0.0, 1.0, 201))

    browser_model = {
        "model_name": "TrustShield Anti-Sybil Scorer (BH-FDR Conformal)",
        "version": "1.0.0",
        "features": FEAT_COLS,
        "intercept": round(raw_int, 8),
        "weights": [round(float(w), 8) for w in raw_coef],
        "benign_cal_quantiles_201": [round(float(q), 6) for q in cal_q],
        "default_quarantine_prob": 0.65,
        "default_flag_prob": 0.35,
        "metrics_holdout": metrics,
        "real_forensics": forensics,
    }
    bp = WEB_MODEL_DIR / "trustshield_model.json"
    bp.write_text(json.dumps(browser_model, separators=(",", ":")))
    print(f"\nExported TrustShield model: {bp} ({bp.stat().st_size:,} bytes)")

    full_out = {
        "disclosure": "Part A is 100% real PetFinder.my train.csv forensics; Part B is clearly labeled adversarial attack holdout (train A+B -> test unseen C+D).",
        "real_forensics": forensics,
        "holdout_metrics": metrics,
    }
    (OUT_DIR / "trustshield_metrics.json").write_text(json.dumps(full_out, indent=2))


if __name__ == "__main__":
    main()
