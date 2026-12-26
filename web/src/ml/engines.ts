/**
 * Exact Tier-1 Pure JS ML Engines (13.1 KB total JSON, <1 ms CPU, $0.00/1k MAU).
 * Verified Python<->JS numerical parity (<1e-6) via scripts/verify_parity.mjs.
 */

export interface CareRunwayModel {
  model_name: string;
  version: string;
  features: string[];
  hazards: Array<{ bucket: number; intercept: number; weights: number[] }>;
  conformal: {
    alpha: number;
    t_max_default: number;
    global_q_days: number;
    mondrian_q_days: Record<string, number>;
  };
  daily_care_rm: {
    dog_base: number;
    cat_base: number;
    puppy_kitten_mult: number;
    senior_mult: number;
    health_mult: Record<string, number>;
    unsterilized_vet_rm: { dog: number; cat: number };
    unvaccinated_vet_rm: { dog: number; cat: number };
  };
}

export interface ShelterPet {
  id: string;
  name: string;
  type: 'dog' | 'cat';
  breed: string;
  age_months: number;
  gender: string;
  color: string;
  state: string;
  health: number;
  sterilized: number;
  vaccinated: number;
  dewormed: number;
  quantity: number;
  fee: number;
  photo_amt: number;
  video_amt: number;
  maturity_size: number;
  fur_length: number;
  true_speed_bucket: number;
  cohort: string;
  p_long_stay: number;
  exp_days: number;
  conformal_upper_days: number;
  daily_care_rm: number;
  one_time_vet_rm: number;
  care_runway_rm: number;
  funded_rm: number;
  snippet: string;
}

export interface FairMatchModel {
  model_name: string;
  version: string;
  rct_ratio_table: Array<{
    ratio: number;
    label: string;
    n: number;
    response_rate_pct: number;
    donor_dollars_per_sol: number;
    sponsor_dollars_per_sol: number;
    total_charity_per_sol: number;
    inc_donor_per_sponsor_dollar: number | null;
  }>;
  rct_policy: {
    features: string[];
    medians: number[];
    tau_intercept: number;
    tau_weights: number[];
    mu1_intercept: number;
    mu1_weights: number[];
    tau_quantiles_usd: { p20: number; p50: number; p80: number };
  };
  qini_curve: Array<{ frac: number; model_gain: number; random_gain: number }>;
  budget_policies: Array<{
    match_share_pct: number;
    targeted_inc_donor_per_1k: number;
    random_inc_donor_per_1k: number;
    targeted_sponsor_cost_per_1k: number;
    targeted_roi_per_sponsor_dollar: number;
    random_roi_per_sponsor_dollar: number;
  }>;
  pareto_world_c: Array<{ lambda_equity: number; underserved_exposure_pct: number; dr_rm_per_1k: number }>;
  worlds_summary: Record<string, Record<string, {
    dm_rm_per_1k: number;
    ips_rm_per_1k: number;
    snips_rm_per_1k: number;
    dr_rm_per_1k: number;
    dr_se_per_1k: number;
    ess: number;
    underserved_exposure_pct: number;
  }>>;
  external_validity_note: string;
}

export interface TrustShieldModel {
  model_name: string;
  version: string;
  features: string[];
  intercept: number;
  weights: number[];
  benign_cal_quantiles_201: number[];
  default_quarantine_prob: number;
  default_flag_prob: number;
  metrics_holdout: {
    naive_rule: { pr_auc: number; recall: number; benign_fpr: number; shelter_littermate_fpr: number };
    isolation_forest: { pr_auc: number; roc_auc: number; recall_at_1pct_fpr: number };
    trustshield_lr_bh_fdr: {
      pr_auc: number;
      roc_auc: number;
      recall_at_1pct_fpr: number;
      bh_fdr_10_recall: number;
      bh_fdr_10_precision: number;
      bh_fdr_10_realized_fdr: number;
      bh_fdr_10_shelter_fpr: number;
      sponsor_rm_saved_per_1k_claims_at_rm2: number;
    };
  };
  real_forensics: {
    total_listings: number;
    listings_with_desc_ge40: number;
    exact_dup_listings: number;
    exact_dup_clusters: number;
    same_rescuer_dup_listings: number;
    cross_rescuer_dup_listings: number;
    cross_rescuer_dup_clusters: number;
    benign_littermate_listings_qty_gt1: number;
    top_1pct_rescuer_listing_share_pct: number;
    median_listings_per_rescuer: number;
  };
}

export function sigmoid(z: number): number {
  const c = Math.max(-40, Math.min(40, z));
  return 1 / (1 + Math.exp(-c));
}

export const PAYMENT_RAILS = [
  { id: 'duitnow_qr', label: 'DuitNow QR / E-Wallet (~1.2%)', pct: 0.012, flat: 0, minFee: 0 },
  { id: 'fpx_toyyibpay', label: 'FPX ToyyibPay Std (RM1.00 flat)', pct: 0, flat: 1.0, minFee: 1.0 },
  { id: 'fpx_billplz', label: 'FPX Billplz Basic (RM1.25 flat)', pct: 0, flat: 1.25, minFee: 1.25 },
  { id: 'stripe_my_dom', label: 'Stripe MY Card (3.0% + RM1.00)', pct: 0.03, flat: 1.0, minFee: 1.0 },
] as const;

export function gatewayFeeRM(amountRM: number, railId: string): number {
  const r = PAYMENT_RAILS.find((x) => x.id === railId) || PAYMENT_RAILS[0];
  return Math.max(amountRM * r.pct + r.flat, r.minFee);
}

export interface CareInput {
  type: 'dog' | 'cat';
  ageMonths: number;
  health: number; // 1=healthy, 2=minor, 3=serious
  sterilized: number; // 1=yes, 2=no, 3=unsure
  vaccinated: number; // 1=yes, 2=no, 3=unsure
  dewormed: number;
  quantity: number;
  fee: number;
  photoAmt: number;
  hasVideo: boolean;
  isMixedBreed: boolean;
  isDarkCoat: boolean;
  maturitySize: number;
  furLength: number;
  gender: number; // 1=M, 2=F, 3=Mixed
  selangorKl: boolean;
  description: string;
}

const LEXICON: Record<string, string[]> = {
  lex_urgent: ['urgent', 'emergency', 'critical', 'save', 'deadline', 'euthan', 'put down', 'help needed'],
  lex_medical: ['injur', 'fracture', 'broken', 'surgery', 'vet', 'clinic', 'hospital', 'tumor', 'cancer', 'blind', 'parvo', 'fever', 'infection', 'wound', 'mange', 'tick', 'amput', 'fip', 'felv'],
  lex_friendly: ['friendly', 'sweet', 'gentle', 'calm', 'loving', 'affectionate', 'playful', 'shy', 'cuddle'],
  lex_house_ready: ['toilet', 'litter', 'trained', 'house', 'crate', 'leash', 'indoor'],
  lex_social_kids: ['kids', 'children', 'family', 'dogs', 'cats', 'good with', 'social'],
  lex_contact: ['whatsapp', 'sms', 'call', 'contact', 'pm', 'wechat'],
};

export function scoreCareRunway(model: CareRunwayModel, inp: CareInput, tMax = 180) {
  const low = (inp.description || '').toLowerCase();
  const age = Math.max(0, Math.min(240, inp.ageMonths));
  const qty = Math.max(1, Math.min(20, inp.quantity));
  const fee = Math.max(0, Math.min(3000, inp.fee));
  const photos = Math.max(0, Math.min(30, inp.photoAmt));

  const fmap: Record<string, number> = {
    is_dog: inp.type === 'dog' ? 1 : 0,
    log_age: Math.log1p(age),
    is_baby: age < 6 ? 1 : 0,
    is_senior: age >= 84 ? 1 : 0,
    is_mixed_breed: inp.isMixedBreed ? 1 : 0,
    has_secondary_breed: 0,
    gender_male: inp.gender === 1 ? 1 : 0,
    gender_female: inp.gender === 2 ? 1 : 0,
    gender_mixed: inp.gender === 3 ? 1 : 0,
    maturity_size: inp.maturitySize,
    fur_length: inp.furLength,
    vaccinated_yes: inp.vaccinated === 1 ? 1 : 0,
    vaccinated_no: inp.vaccinated === 2 ? 1 : 0,
    dewormed_yes: inp.dewormed === 1 ? 1 : 0,
    sterilized_yes: inp.sterilized === 1 ? 1 : 0,
    sterilized_no: inp.sterilized === 2 ? 1 : 0,
    health_minor: inp.health === 2 ? 1 : 0,
    health_serious: inp.health === 3 ? 1 : 0,
    log_qty: Math.log1p(qty),
    is_group: qty > 1 ? 1 : 0,
    has_fee: fee > 0 ? 1 : 0,
    log_fee: Math.log1p(fee),
    log_photos: Math.log1p(photos),
    has_many_photos: photos >= 4 ? 1 : 0,
    has_video: inp.hasVideo ? 1 : 0,
    has_name: 1,
    desc_log_len: Math.log1p(Math.min(5000, low.length)),
    n_colors: 1,
    is_dark_coat: inp.isDarkCoat ? 1 : 0,
    state_selangor_kl: inp.selangorKl ? 1 : 0,
  };
  for (const [k, kws] of Object.entries(LEXICON)) {
    fmap[k] = kws.some((w) => low.includes(w)) ? 1 : 0;
  }

  const x = model.features.map((name) => fmap[name] ?? 0);
  const hazards = model.hazards.map((h) => {
    let z = h.intercept;
    for (let i = 0; i < h.weights.length; i++) z += h.weights[i] * x[i];
    return sigmoid(z);
  });
  let surv = 1;
  const probs: number[] = [];
  for (const hk of hazards) {
    probs.push(surv * hk);
    surv *= 1 - hk;
  }
  probs.push(surv); // >100d right-censored

  const mids = [0.5, 4.0, 19.0, 60.5, 0.5 * (101.0 + tMax)];
  const expDays = probs.reduce((acc, p, i) => acc + p * mids[i], 0);

  // Cohort key for Mondrian conformal guarantee
  const sp = inp.type === 'dog' ? 'Dog' : 'Cat';
  const ab = age < 6 ? 'Baby' : age >= 84 ? 'Senior' : 'Adult';
  const hl = inp.health >= 2 ? 'Injured' : 'Healthy';
  const cohort = `${sp}_${ab}_${hl}`;
  const qDays = model.conformal.mondrian_q_days[cohort] ?? model.conformal.global_q_days;
  // Scale conformal margin modestly when tail cap changes from 180d default
  const scaleFactor = (tMax - 10) / (180 - 10);
  const upperDays = Math.max(1, Math.min(tMax, expDays + qDays * Math.max(0.65, scaleFactor)));

  const c = model.daily_care_rm;
  const base = inp.type === 'dog' ? c.dog_base : c.cat_base;
  const ageMult = age < 6 ? c.puppy_kitten_mult : age >= 84 ? c.senior_mult : 1.0;
  const hMult = c.health_mult[String(inp.health)] ?? 1.0;
  const qtyFactor = 1.0 + 0.78 * (Math.min(10, qty) - 1);
  const dailyRM = Math.round(base * ageMult * hMult * qtyFactor * 100) / 100;

  let vetRM = 0;
  if (inp.sterilized !== 1) vetRM += c.unsterilized_vet_rm[inp.type];
  if (inp.vaccinated !== 1) vetRM += c.unvaccinated_vet_rm[inp.type];

  const expGoalRM = Math.round(expDays * dailyRM + vetRM);
  const reserveGoalRM = Math.round(upperDays * dailyRM + vetRM);

  return {
    cohort,
    hazards,
    probs, // [0d, 1-7d, 8-30d, 31-90d, >100d]
    pLongStay: probs[4],
    expDays,
    upperDays,
    dailyRM,
    vetRM,
    expGoalRM,
    reserveGoalRM,
    qDays,
  };
}

export interface TrustEventInput {
  actionsLast60s: number;
  minInterarrivalSec: number;
  dhashMinDist: number;
  textDupCount: number;
  deviceEntropy: number; // 0..1
  dwellTimeSec: number;
  accountAgeDays: number;
  ipClusterSize: number;
  isLittermateGroup: boolean;
}

export function scoreTrustEvent(model: TrustShieldModel, ev: TrustEventInput) {
  const x = [
    ev.actionsLast60s,
    Math.log1p(Math.max(0, ev.minInterarrivalSec)),
    ev.dhashMinDist,
    ev.textDupCount,
    ev.deviceEntropy,
    Math.log1p(Math.max(0, ev.dwellTimeSec)),
    Math.log1p(Math.max(0, ev.accountAgeDays)),
    ev.ipClusterSize,
    ev.isLittermateGroup ? 1 : 0,
  ];
  let z = model.intercept;
  for (let i = 0; i < model.weights.length; i++) z += model.weights[i] * x[i];
  const probFraud = sigmoid(z);

  // Split-conformal p-value from benign calibration quantiles (201 pts)
  const qs = model.benign_cal_quantiles_201;
  let rank = 0;
  while (rank < qs.length && qs[rank] < probFraud) rank++;
  const pValue = Math.max(0.005, (qs.length - rank + 1) / (qs.length + 1));

  let verdict: 'pass' | 'flag' | 'quarantine' = 'pass';
  if (probFraud >= model.default_quarantine_prob || pValue <= 0.015) verdict = 'quarantine';
  else if (probFraud >= model.default_flag_prob || pValue <= 0.05) verdict = 'flag';

  return { probFraud, pValue, verdict };
}
